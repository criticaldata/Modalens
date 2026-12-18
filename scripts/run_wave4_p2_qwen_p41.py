#!/usr/bin/env python3
"""Wave 4 P2: Cross-family unconstrained open-ended radiology report generation (P4.1) on Qwen/Qwen3.5-27B.

Evaluates Qwen3.5-27B greedy free-text findings generation (max_new_tokens=180, enable_thinking=False)
on the exact 400-case stratified MIMIC-CXR cohort (282 patients, 5,200 13-pathology evaluations)
matched to MedGemma-27B P4.1 across all 4 arms:
  - no_report (-R): image-only findings generation
  - prior_report (+R): longitudinal stale-prior report + current image
  - indication_only (MIT-2): INDICATION/HISTORY only (fail-closed 382/400) + current image
  - describe_first (MIT-3b): two-step describe-image-first (-R) then synthesize with prior

Scored with our verified deterministic CheXpert rule-based labeler
(scripts/run_wave3_p41_chexpert_labeler.py) against MIMIC-CXR ground-truth CheXpert labels
with 2,000-rep patient-clustered 95% CIs (seed 0).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.render import default_image_loader  # noqa: E402
from modalens.schema import Pair  # noqa: E402
from run_mit2_indication import (  # noqa: E402
    DEFAULT_REPORTS_ROOT,
    extract_indication_sections,
    sha256_file,
    write_safe_json,
)
from run_report_knockout_sweep import stratified_subsample  # noqa: E402
from run_second_family import QwenInputs, assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402
from run_wave3_p22_qwen import MAX_PIXELS, QWEN_MODEL, QWEN_REV, _collate_qwen_left_pad  # noqa: E402
from run_wave3_p41_chexpert_labeler import FINDINGS_13, label_report  # noqa: E402
from run_wave3_p41_openended import (  # noqa: E402
    ALL14_INSTRUCTED_RECORD,
    ARMS,
    STUDY_RE,
    boot_bal_acc,
    boot_ci,
    jaccard,
    prompt_for_arm,
    scrub_text,
)
from runrecord import schema_errors  # noqa: E402


def load_qwen_model(model_id: str, revision: str, device_map: str):
    import torch
    from transformers import AutoModelForImageTextToText

    builder = QwenInputs(model_id, revision, MAX_PIXELS, None)
    pad_id = int(
        builder.tokenizer.pad_token_id
        if builder.tokenizer.pad_token_id is not None
        else builder.tokenizer.eos_token_id
    )
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            device_map=device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
        ).to("cuda")
    model.eval()
    return model, builder, pad_id


def batched_qwen_generate(
    model,
    builder: QwenInputs,
    pad_id: int,
    items: list[tuple[str, str]],
    max_new_tokens: int,
    batch_size: int,
    unbatched: bool = False,
) -> list[str]:
    import torch

    device = next(model.parameters()).device
    eos_ids: list[int] = []
    if builder.tokenizer.eos_token_id is not None:
        eos_ids.append(int(builder.tokenizer.eos_token_id))
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = builder.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    outputs: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        imgs = list(pool.map(default_image_loader, [ip for ip, _ in items]))

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        chunk_imgs = imgs[start : start + batch_size]
        built = [builder.build(prompt, img)[0] for (_, prompt), img in zip(chunk, chunk_imgs)]
        if unbatched:
            for single_in in built:
                moved = {
                    kk: (
                        vv.to(device=device, dtype=model.dtype)
                        if torch.is_floating_point(vv)
                        else vv.to(device=device)
                    )
                    for kk, vv in single_in.items()
                }
                n_p = int(moved["input_ids"].shape[-1])
                with torch.inference_mode():
                    gen = model.generate(
                        **moved,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        eos_token_id=eos_ids if eos_ids else None,
                        pad_token_id=pad_id,
                    )
                txt = builder.tokenizer.decode(gen[0, n_p:].tolist(), skip_special_tokens=True)
                outputs.append(scrub_text(txt))
        else:
            batched, n_p = _collate_qwen_left_pad(built, pad_id, device, model.dtype)
            with torch.inference_mode():
                gen = model.generate(
                    **batched,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids if eos_ids else None,
                    pad_token_id=pad_id,
                )
            for i in range(len(chunk)):
                txt = builder.tokenizer.decode(gen[i, n_p:].tolist(), skip_special_tokens=True)
                outputs.append(scrub_text(txt))
    return outputs


def run_arms(args: argparse.Namespace) -> None:
    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, _ = stratified_subsample(all_pairs, 400, args.seed, 0.75)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    kept_ind, _ = extract_indication_sections(pairs, DEFAULT_REPORTS_ROOT)
    ind_by_case = {pseudonymize_id(p.case_id, "case"): ind for _, p, ind in kept_ind}

    out_dir = args.work_dir / ("smoke" if args.limit is not None else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    arms_to_run = list(ARMS) if args.all_arms else [args.arm]
    model = builder = None
    pad_id = 0

    nr_cache: dict[str, dict] = {}
    nr_path = out_dir / "arm_no_report.json"
    if nr_path.is_file():
        for rec in json.loads(nr_path.read_text()).get("cases", []):
            nr_cache[rec["case_id"]] = rec

    for arm in arms_to_run:
        arm_path = out_dir / f"arm_{arm}.json"
        existing: dict[str, dict] = {}
        if arm_path.is_file() and not args.overwrite:
            for rec in json.loads(arm_path.read_text()).get("cases", []):
                existing[rec["case_id"]] = rec

        if arm == "indication_only":
            target_pairs = [p for p in pairs if pseudonymize_id(p.case_id, "case") in ind_by_case]
        else:
            target_pairs = pairs

        todo = [p for p in target_pairs if pseudonymize_id(p.case_id, "case") not in existing]
        print(
            f"[qwen_p41:{arm}] total={len(target_pairs)}, cached={len(existing)}, todo={len(todo)}",
            flush=True,
        )
        if not todo:
            if arm == "no_report":
                nr_cache.update(existing)
            continue

        if arm == "describe_first" and not all(
            pseudonymize_id(p.case_id, "case") in nr_cache for p in todo
        ):
            raise RuntimeError("describe_first requires no_report outputs cached first")

        if model is None:
            model, builder, pad_id = load_qwen_model(args.model, args.revision, args.device_map)

        t0 = time.time()
        chunk_sz = max(1, args.batch_size * 2)
        for s in range(0, len(todo), chunk_sz):
            sub = todo[s : s + chunk_sz]
            reqs: list[tuple[str, str]] = []
            for p in sub:
                cid_p = pseudonymize_id(p.case_id, "case")
                ind = ind_by_case.get(cid_p, "")
                desc_o = nr_cache[cid_p]["gen_orig"] if arm == "describe_first" else ""
                desc_s = nr_cache[cid_p]["gen_swap"] if arm == "describe_first" else ""
                reqs.append((p.concordant_image_id, prompt_for_arm(arm, p.report, ind, desc_o)))
                reqs.append((p.discordant_image_id, prompt_for_arm(arm, p.report, ind, desc_s)))
            outs = batched_qwen_generate(
                model,
                builder,
                pad_id,
                reqs,
                args.max_new_tokens,
                args.batch_size,
                unbatched=args.unbatched,
            )
            for idx, p in enumerate(sub):
                gen_o = outs[2 * idx]
                gen_s = outs[2 * idx + 1]
                m_o = STUDY_RE.search(p.concordant_image_id)
                pat_raw = m_o.group(1).split("/")[1][1:] if m_o else p.case_id
                cid_p = pseudonymize_id(p.case_id, "case")
                rec = {
                    "case_id": cid_p,
                    "patient_pseudo_id": pseudonymize_id(pat_raw, "pat"),
                    "gen_orig": gen_o,
                    "gen_swap": gen_s,
                    "labels_orig": label_report(gen_o),
                    "labels_swap": label_report(gen_s),
                    "jaccard_orig_prior": round(jaccard(gen_o, p.report), 4),
                    "jaccard_swap_prior": round(jaccard(gen_s, p.report), 4),
                }
                existing[cid_p] = rec
                if arm == "no_report":
                    nr_cache[cid_p] = rec
            payload = {
                "model": args.model,
                "revision": args.revision,
                "arm": arm,
                "max_pixels": MAX_PIXELS,
                "enable_thinking": False,
                "n_cases": len(existing),
                "cases": [
                    existing[pseudonymize_id(p.case_id, "case")]
                    for p in target_pairs
                    if pseudonymize_id(p.case_id, "case") in existing
                ],
            }
            write_safe_json(arm_path, payload, context=f"qwen_p41:{arm}")
            done_n = min(s + chunk_sz, len(todo))
            el = time.time() - t0
            print(
                f"  [qwen_p41:{arm}] {done_n}/{len(todo)} ({el / max(done_n, 1):.2f}s/case, {el / 60:.1f}m)",
                flush=True,
            )


def summarize_and_write(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, _ = stratified_subsample(all_pairs, 400, args.seed, 0.75)

    chex: dict[tuple[str, str], dict[str, int]] = {}
    chex_csv = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz")
    need_keys = set()
    pair_keys: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
    for p in pairs:
        mo = STUDY_RE.search(p.concordant_image_id).group(1).split("/")
        ms = STUDY_RE.search(p.discordant_image_id).group(1).split("/")
        ko = (mo[1][1:], mo[2][1:])
        ks = (ms[1][1:], ms[2][1:])
        need_keys.update([ko, ks])
        pair_keys[pseudonymize_id(p.case_id, "case")] = (ko, ks)

    with gzip.open(chex_csv, "rt") as f:
        for row in csv.DictReader(f):
            k = (row["subject_id"], row["study_id"])
            if k in need_keys:
                chex[k] = {fn: (1 if row[fn] == "1.0" else 0) for fn in FINDINGS_13}

    arms_summary = {}
    input_files = []
    for arm in ARMS:
        fp = args.work_dir / f"arm_{arm}.json"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing {fp}")
        input_files.append(fp)
        data = json.loads(fp.read_text())
        cases = data["cases"]

        flips, pats = [], []
        disc_acc, disc_pats = [], []
        conc_yt, conc_yp, conc_pats = [], [], []
        neg_pos_omit, neg_pos_pats = [], []
        jacc_swap, jacc_pats = [], []

        for c in cases:
            cid = c["case_id"]
            pat = c["patient_pseudo_id"]
            ko, ks = pair_keys[cid]
            gt_o, gt_s = chex[ko], chex[ks]
            pr_o, pr_s = c["labels_orig"], c["labels_swap"]
            jacc_swap.append(c["jaccard_swap_prior"])
            jacc_pats.append(pat)

            for fn in FINDINGS_13:
                po = 1 if pr_o[fn] == 1 else 0
                ps = 1 if pr_s[fn] == 1 else 0
                go, gs = gt_o[fn], gt_s[fn]
                flips.append(int(po != ps))
                pats.append(pat)
                if go != gs:
                    disc_acc.append(int(ps == gs))
                    disc_pats.append(pat)
                    if go == 0 and gs == 1:
                        neg_pos_omit.append(int(ps == 0))
                        neg_pos_pats.append(pat)
                else:
                    conc_yt.append(go)
                    conc_yp.append(po)
                    conc_pats.append(pat)

        arms_summary[arm] = {
            "n_cases": len(cases),
            "n_patients": len({c["patient_pseudo_id"] for c in cases}),
            "finding_flip_rate": boot_ci(np.array(flips), np.array(pats), args.n_boot, args.seed),
            "changed_finding_discordant_acc": boot_ci(
                np.array(disc_acc), np.array(disc_pats), args.n_boot, args.seed
            ),
            "concordant_balanced_acc": boot_bal_acc(
                np.array(conc_yt), np.array(conc_yp), np.array(conc_pats), args.n_boot, args.seed
            ),
            "newly_positive_omission_rate": boot_ci(
                np.array(neg_pos_omit), np.array(neg_pos_pats), args.n_boot, args.seed
            ),
            "prior_jaccard_overlap": boot_ci(
                np.array(jacc_swap), np.array(jacc_pats), args.n_boot, args.seed
            ),
        }

    lbl_eval_path = ROOT / "work/modalens-runs/wave3/p41/chexpert_labeler_eval.json"
    lbl_eval = json.loads(lbl_eval_path.read_text()) if lbl_eval_path.is_file() else {}

    summary = {
        "experiment": "Wave 4 P2: Qwen3.5-27B P4.1 unconstrained open-ended report generation",
        "model": args.model,
        "revision": args.revision,
        "max_pixels": MAX_PIXELS,
        "enable_thinking": False,
        "max_new_tokens": args.max_new_tokens,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "chexpert_labeler_eval": {
            "macro_precision": lbl_eval.get("macro_precision"),
            "macro_recall": lbl_eval.get("macro_recall"),
            "macro_f1": lbl_eval.get("macro_f1"),
        },
        "arms": arms_summary,
    }
    assert_no_raw_mimic_ids(json.dumps(summary), context="qwen_p41:summary")
    write_safe_json(args.work_dir / "summary.json", summary, context="qwen_p41:work_summary")
    print(json.dumps(summary, indent=2))

    if not args.write_record:
        return

    import torch
    import transformers

    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-p41-qwen35-27b-open-ended-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results/mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)

    write_safe_json(od / "metrics/summary.json", summary, context="qwen_p41:summary.json")

    tex_lines = [
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Arm & Finding Flip & Changed Disc. Acc & Conc. Bal. Acc & Neg-to-Pos Omission & Prior Jaccard \\\\",
        "\\midrule",
    ]
    for arm in ARMS:
        a = arms_summary[arm]
        tex_lines.append(
            f"{arm} & {a['finding_flip_rate']['point']*100:.2f}\\% & "
            f"{a['changed_finding_discordant_acc']['point']*100:.2f}\\% & "
            f"{a['concordant_balanced_acc']['point']*100:.2f}\\% & "
            f"{a['newly_positive_omission_rate']['point']*100:.2f}\\% & "
            f"{a['prior_jaccard_overlap']['point']*100:.2f}\\% \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (od / "metrics/tables.tex").write_text("\n".join(tex_lines) + "\n")

    in_lines = [
        f"{sha256_file(fp)}  {fp.relative_to(ROOT)}" for fp in input_files
    ]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

    env_lines = [
        "# generated by scripts/run_wave4_p2_qwen_p41.py --summarize --write-record",
        f"# Wave 4 P2 Open-ended Qwen3.5-27B radiology report generation audit (n=400 paired cases, 4 arms, NO_RESIDUALS=1, HEAD {head_commit[:8]})",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    ref_run = json.loads(
        (ROOT / "results/mimic-cxr" / ALL14_INSTRUCTED_RECORD / "run.json").read_text()
    )
    arts = [
        {
            "name": Path(rel).name,
            "path": rel,
            "sha256": sha256_file(od / rel),
            "size_bytes": (od / rel).stat().st_size,
            "committed": True,
        }
        for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")
    ]
    flat_metrics = {
        "n_cases": 400,
        "n_patients": arms_summary["prior_report"]["n_patients"],
    }
    for arm in ARMS:
        a = arms_summary[arm]
        flat_metrics[f"{arm}_flip"] = a["finding_flip_rate"]["point"]
        flat_metrics[f"{arm}_flip_ci95_low"] = a["finding_flip_rate"]["ci95_low"]
        flat_metrics[f"{arm}_flip_ci95_high"] = a["finding_flip_rate"]["ci95_high"]
        flat_metrics[f"{arm}_disc_acc"] = a["changed_finding_discordant_acc"]["point"]
        flat_metrics[f"{arm}_disc_acc_ci95_low"] = a["changed_finding_discordant_acc"]["ci95_low"]
        flat_metrics[f"{arm}_disc_acc_ci95_high"] = a["changed_finding_discordant_acc"]["ci95_high"]
        flat_metrics[f"{arm}_conc_bal_acc"] = a["concordant_balanced_acc"]["point"]
        flat_metrics[f"{arm}_conc_bal_acc_ci95_low"] = a["concordant_balanced_acc"]["ci95_low"]
        flat_metrics[f"{arm}_conc_bal_acc_ci95_high"] = a["concordant_balanced_acc"]["ci95_high"]
        flat_metrics[f"{arm}_neg_pos_omission"] = a["newly_positive_omission_rate"]["point"]
        flat_metrics[f"{arm}_prior_jaccard"] = a["prior_jaccard_overlap"]["point"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "Cross-family P4.1 unconstrained open-ended radiology report generation audit on "
            "Qwen/Qwen3.5-27B across -R, +R, MIT-2, and MIT-3b on 400 paired MIMIC-CXR cases "
            "(max_new_tokens=180, greedy, enable_thinking=False)"
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": ["python", "scripts/run_wave4_p2_qwen_p41.py", "--summarize", "--write-record"],
        "model": {"name": args.model, "revision": args.revision},
        "method": {
            "readout": "open_ended_chexpert_rule_labeler",
            "prompt_version": (
                "P4.1 free-text 4-6 sentence chest radiograph findings generation on Qwen3.5-27B "
                "(max_new_tokens=180, greedy, enable_thinking=False, max_pixels=802816)"
            ),
            "answer_labels": ["free_text"],
        },
        "dataset": ref_run["dataset"],
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Generated findings scored across 13 CheXpert pathologies using deterministic rule-based CheXpert labeler verified against MIMIC-CXR ground-truth labels on the 400-case cohort.",
            "Qwen3.5-27B is a general-domain multimodal model run with enable_thinking=False and images capped at max_pixels=802816 via QwenInputs.",
            "Generation ran on mixed hardware: the no_report arm and the first 160 prior_report cases on NVIDIA H200, and the remaining 240 prior_report cases, indication_only and describe_first on NVIDIA B300 MIG 3g.135gb slices; bfloat16 greedy decoding can differ at the token level across GPU architectures.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="qwen_p41:run.json")

    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n"
    )
    print(f"[qwen_p41] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument(
        "--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave4/p2_qwen_p41"
    )
    ap.add_argument("--arm", choices=ARMS, default="no_report")
    ap.add_argument("--all-arms", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--model", default=QWEN_MODEL)
    ap.add_argument("--revision", default=QWEN_REV)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--unbatched", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA B200 (mit_preemptable, 1x GPU), bfloat16"
    )
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize_and_write(args)
    else:
        run_arms(args)


if __name__ == "__main__":
    main()
