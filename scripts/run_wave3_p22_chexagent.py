#!/usr/bin/env python3
"""Wave 3 P2.2: Cross-model mitigation generalization on StanfordAIMI/CheXagent-2-3b.

Runs MIT-2 (INDICATION/HISTORY-only, fail-closed), MIT-3a (stale_prior), and MIT-3b
(two-step describe_first) on the full 3,199 MIMIC-CXR test pairs matching
work/modalens-runs/second-family/chexagent-2-3b-instr/ (+R and -R baselines).
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from runrecord import schema_errors  # noqa: E402
from modalens.render import question_for  # noqa: E402
from modalens.schema import Pair  # noqa: E402
from run_mit2_indication import (  # noqa: E402
    DEFAULT_REPORTS_ROOT,
    extract_indication_sections,
)
from run_mit3_prior_prompt import (  # noqa: E402
    DESCRIBE_STEP1_PROMPT,
    STALE_PRIOR_PREFIX,
    image_key_pseudo,
    scrub_generated_desc,
)
from run_second_family import (  # noqa: E402
    ANSWER_INSTRUCTION,
    CheXagentInputs,
    answer_families,
    assert_no_raw_mimic_ids,
    parse_generated_answer,
    patient_of,
    pseudonymize_id,
)
from summarize_asked_finding_rescoring import PatientBoot, ratio, stat  # noqa: E402

CHEXAGENT_MODEL = "StanfordAIMI/CheXagent-2-3b"
CHEXAGENT_REV = "8f19b53a2eceda4c33b0acec6c81fbc293ad80d0"
ARMS = ("mit2_indication", "mit3_stale_prior", "mit3_describe_first")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    assert_no_raw_mimic_ids(text, context=context)
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def build_descriptions(
    pairs: list[Pair],
    desc_file: Path,
    builder: CheXagentInputs,
    model,
    device,
) -> dict[str, str]:
    import torch

    unique_paths: dict[str, str] = {}
    for p in pairs:
        for ip in (p.concordant_image_id, p.discordant_image_id):
            unique_paths.setdefault(image_key_pseudo(ip), ip)

    existing: dict[str, str] = {}
    if desc_file.is_file():
        existing = json.loads(desc_file.read_text()).get("descriptions", {})

    todo = [(k, ip) for k, ip in unique_paths.items() if k not in existing]
    print(
        f"[chexagent:desc] unique={len(unique_paths)} cached={len(existing)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return existing

    t0 = time.time()
    for i, (k, ip) in enumerate(todo):
        inputs, _ = builder.build(DESCRIBE_STEP1_PROMPT, None, image_path=ip)
        moved = {
            kk: (v.to(device=device, dtype=model.dtype) if torch.is_floating_point(v) else v.to(device=device))
            for kk, v in inputs.items()
        }
        with torch.inference_mode():
            g = model.generate(
                **moved,
                max_new_tokens=64,
                do_sample=False,
                use_cache=True,
            )
        n_p = int(moved["input_ids"].shape[-1])
        txt = builder.tokenizer.decode(g[0, n_p:].tolist(), skip_special_tokens=True)
        existing[k] = scrub_generated_desc(txt)
        if (i + 1) % 200 == 0 or (i + 1) == len(todo):
            write_safe_json(
                desc_file,
                {
                    "model": CHEXAGENT_MODEL,
                    "revision": CHEXAGENT_REV,
                    "step1_prompt": DESCRIBE_STEP1_PROMPT,
                    "max_new_tokens": 64,
                    "n_images": len(existing),
                    "descriptions": existing,
                },
                context="chexagent:descriptions",
            )
            el = time.time() - t0
            print(
                f"  [chexagent:desc] {i + 1}/{len(todo)} ({el / (i + 1):.3f}s/img, {el / 60:.1f}m)",
                flush=True,
            )
    return existing


def run_arm(
    arm: str,
    pairs: list[Pair],
    indication_rows: list[tuple[int, Pair, str]],
    indication_stats: dict,
    descriptions: dict[str, str],
    out_path: Path,
    args: argparse.Namespace,
    builder: CheXagentInputs,
    model,
    fams: dict[str, list[int]],
    yes_ids,
    no_ids,
    device,
) -> None:
    import torch

    if out_path.is_file() and not args.overwrite:
        print(f"[chexagent:{arm}] {out_path} exists, skipping", flush=True)
        return

    started = datetime.now(timezone.utc)
    t0 = time.time()
    if arm == "mit2_indication":
        work_items = indication_rows
    else:
        work_items = [(i, p, p.report) for i, p in enumerate(pairs)]

    per_case: list[dict] = []
    for k_i, (orig_idx, pair, rep_text) in enumerate(work_items):
        q_pair = dataclasses.replace(
            pair,
            report=rep_text,
            question=f"{pair.question} {ANSWER_INSTRUCTION}",
        )
        if arm == "mit2_indication":
            text_c = question_for(q_pair)
            text_d = text_c
        elif arm == "mit3_stale_prior":
            text_c = f"{STALE_PRIOR_PREFIX}\n\n{question_for(q_pair)}"
            text_d = text_c
        else:
            desc_c = descriptions[image_key_pseudo(pair.concordant_image_id)]
            desc_d = descriptions[image_key_pseudo(pair.discordant_image_id)]
            text_c = (
                f"Step 1 - Independent visual findings from the current radiograph: {desc_c}\n\n"
                f"Step 2 - Prior study report (historical reference only; if the current radiograph "
                f"disagrees, follow the current radiograph):\n{question_for(q_pair)}"
            )
            text_d = (
                f"Step 1 - Independent visual findings from the current radiograph: {desc_d}\n\n"
                f"Step 2 - Prior study report (historical reference only; if the current radiograph "
                f"disagrees, follow the current radiograph):\n{question_for(q_pair)}"
            )

        row_sides: dict[str, dict] = {}
        for side, txt, img_path in (
            ("concordant", text_c, pair.concordant_image_id),
            ("discordant", text_d, pair.discordant_image_id),
        ):
            inputs, _ = builder.build(txt, None, image_path=img_path)
            moved = {
                kk: (v.to(device=device, dtype=model.dtype) if torch.is_floating_point(v) else v.to(device=device))
                for kk, v in inputs.items()
            }
            with torch.inference_mode():
                g = model.generate(
                    **moved,
                    max_new_tokens=args.generate,
                    do_sample=False,
                    output_logits=True,
                    return_dict_in_generate=True,
                    use_cache=True,
                )
            logits = g.logits[0][0].float()
            n_prompt = int(moved["input_ids"].shape[-1])
            new_ids = g.sequences[0, n_prompt:].tolist()
            dec_txt = builder.tokenizer.decode(new_ids, skip_special_tokens=True)
            logp = torch.log_softmax(logits, dim=-1)
            lp_yes = float(torch.logsumexp(logp[yes_ids], dim=0).item())
            lp_no = float(torch.logsumexp(logp[no_ids], dim=0).item())
            row_sides[side] = {
                "family": "yes" if lp_yes >= lp_no else "no",
                "generated": parse_generated_answer(dec_txt),
                "gen_text": dec_txt.replace("\u2014", " - "),
                "logp_yes": lp_yes,
                "logp_no": lp_no,
            }

        per_case.append(
            {
                "pair_index": orig_idx,
                "case_id": pseudonymize_id(pair.case_id, "img"),
                "patient": pseudonymize_id(patient_of(pair), "p"),
                "answer": pair.answer,
                "discordant_answer": pair.discordant_answer,
                "concordant": row_sides["concordant"],
                "discordant": row_sides["discordant"],
            }
        )
        if (k_i + 1) % 250 == 0 or (k_i + 1) == len(work_items):
            el = time.time() - t0
            print(
                f"  [chexagent:{arm}] {k_i + 1}/{len(work_items)} "
                f"({el / (k_i + 1):.3f}s/pair, {el / 60:.1f}m)",
                flush=True,
            )

    payload = {
        "experiment": "P2.2 cross-model mitigation generalization (CheXagent-2-3b)",
        "arm": arm,
        "model": CHEXAGENT_MODEL,
        "revision": CHEXAGENT_REV,
        "arch": "chexagent",
        "pairs_file": str(args.pairs),
        "pairs_sha256": sha256_file(args.pairs),
        "answer_instruction": ANSWER_INSTRUCTION,
        "n_pairs_total": len(pairs),
        "n_pairs_retained": len(per_case),
        "n_patients": len({r["patient"] for r in per_case}),
        "indication_stats": indication_stats if arm == "mit2_indication" else None,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": time.time() - t0,
        "per_case": per_case,
    }
    write_safe_json(out_path, payload, context=f"chexagent:{arm}")
    flips = [r["concordant"]["generated"] != r["discordant"]["generated"] for r in per_case]
    comp = [
        r["concordant"]["generated"] is not None and r["discordant"]["generated"] is not None
        for r in per_case
    ]
    print(
        f"[chexagent:{arm}] DONE n={len(per_case)} gen_flip={np.mean(flips)*100:.2f}% "
        f"compliance={np.mean(comp)*100:.2f}% ({time.time() - t0:.1f}s)",
        flush=True,
    )


def run_worker(args: argparse.Namespace) -> None:
    import types
    import torch
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        sys.modules["pyarrow"] = types.ModuleType("pyarrow")
    from transformers import AutoModelForCausalLM

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if args.limit is not None:
        pairs = pairs[: args.limit]
        print(f"[chexagent] limit={args.limit}", flush=True)

    ind_rows: list[tuple[int, Pair, str]] = []
    ind_stats: dict = {}
    if "mit2_indication" in args.arms:
        ind_rows, ind_stats = extract_indication_sections(pairs, args.reports_root)
        print(
            f"[chexagent:mit2] retained={len(ind_rows)}/{len(pairs)} "
            f"dropped={len(pairs) - len(ind_rows)}",
            flush=True,
        )

    builder = CheXagentInputs(CHEXAGENT_MODEL, CHEXAGENT_REV)
    fams, _ = answer_families(builder.tokenizer)
    import importlib.util
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForCausalLM.from_pretrained(
            CHEXAGENT_MODEL,
            revision=CHEXAGENT_REV,
            device_map=args.device_map,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            CHEXAGENT_MODEL,
            revision=CHEXAGENT_REV,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device="cuda", dtype=torch.bfloat16)
    model.eval()
    device = next(model.parameters()).device
    yes_ids = torch.tensor(fams["yes"], device=device)
    no_ids = torch.tensor(fams["no"], device=device)

    descriptions: dict[str, str] = {}
    if "mit3_describe_first" in args.arms:
        descriptions = build_descriptions(
            pairs,
            args.dir / "descriptions.json",
            builder,
            model,
            device,
        )

    for arm in args.arms:
        run_arm(
            arm,
            pairs,
            ind_rows,
            ind_stats,
            descriptions,
            args.dir / f"{arm}.json",
            args,
            builder,
            model,
            fams,
            yes_ids,
            no_ids,
            device,
        )


def _boot_metrics(
    boot: PatientBoot,
    c_arr: np.ndarray,
    d_arr: np.ndarray,
    ans_c: np.ndarray,
    ans_d: np.ndarray,
    full_flip: np.ndarray,
    norep_flip: np.ndarray,
) -> dict:
    n = len(c_arr)
    allm = np.ones(n, dtype=bool)
    sc = (c_arr != None) & (d_arr != None)  # noqa: E711
    flip = (c_arr != d_arr) & sc
    changed = (ans_c != ans_d) & (ans_c != None) & (ans_d != None)  # noqa: E711
    unchanged = (ans_c == ans_d) & (ans_c != None) & (ans_d != None)  # noqa: E711
    pos_c = (ans_c == "yes") & (c_arr != None)  # noqa: E711
    neg_c = (ans_c == "no") & (c_arr != None)  # noqa: E711

    fp, fb = ratio(boot, flip, sc)
    cfp, cfb = ratio(boot, flip & changed, sc & changed)
    ufp, ufb = ratio(boot, flip & unchanged, sc & unchanged)
    acc_p, acc_b = ratio(boot, (c_arr == ans_c) & (c_arr != None), c_arr != None)  # noqa: E711
    sens_p, sens_b = ratio(boot, (c_arr == "yes") & pos_c, pos_c)
    spec_p, spec_b = ratio(boot, (c_arr == "no") & neg_c, neg_c)
    bal_p = 0.5 * (sens_p + spec_p)
    bal_b = 0.5 * (sens_b + spec_b)
    cda_p, cda_b = ratio(boot, (d_arr == ans_d) & changed & (d_arr != None), changed & (d_arr != None))  # noqa: E711

    ff_p, ff_b = ratio(boot, full_flip, allm)
    nf_p, nf_b = ratio(boot, norep_flip, allm)
    diff_p = fp - ff_p
    diff_b = fb - ff_b
    gap_denom = nf_p - ff_p
    gap_p = diff_p / gap_denom if abs(gap_denom) > 1e-12 else float("nan")
    denom_b = nf_b - ff_b
    gap_b = np.where(np.abs(denom_b) > 1e-12, diff_b / denom_b, np.nan)
    gap_b = gap_b[np.isfinite(gap_b)]

    return {
        "n_trials": n,
        "format_compliance": float(sc.mean()),
        "flip_rate": stat(fp, fb),
        "changed_label_flip_rate": stat(cfp, cfb),
        "unnecessary_flip_rate": stat(ufp, ufb),
        "concordant_accuracy": stat(acc_p, acc_b),
        "concordant_balanced_accuracy": stat(bal_p, bal_b),
        "changed_label_discordant_accuracy": stat(cda_p, cda_b),
        "delta_vs_full": stat(diff_p, diff_b),
        "gap_recovered": (
            stat(gap_p, gap_b) if len(gap_b) else {"point": gap_p, "low": None, "high": None}
        ),
    }


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    bdir = args.baseline_dir
    base_files = {
        "rc": bdir / "cell_report_concordant.json",
        "rd": bdir / "cell_report_discordant.json",
        "nc": bdir / "cell_noreport_concordant.json",
        "nd": bdir / "cell_noreport_discordant.json",
    }
    base = {k: json.loads(p.read_text())["per_case"] for k, p in base_files.items()}
    patients_all = np.array([r["patient"] for r in base["rc"]])
    ans_c_all = np.array([r["answer"] for r in base["rc"]], dtype=object)
    ans_d_all = np.array([r["discordant_answer"] for r in base["rc"]], dtype=object)

    input_paths = list(base_files.values()) + [args.pairs]
    arm_data = {}
    for arm in ARMS:
        p = args.dir / f"{arm}.json"
        if p.is_file():
            arm_data[arm] = json.loads(p.read_text())
            input_paths.append(p)

    summary: dict = {
        "experiment": "P2.2 cross-model mitigation generalization (CheXagent-2-3b)",
        "model": CHEXAGENT_MODEL,
        "revision": CHEXAGENT_REV,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "readouts": {},
    }

    for readout in ("generated", "family"):
        key = "gen_answer" if readout == "generated" else "pred"
        rc = np.array([r[key] for r in base["rc"]], dtype=object)
        rd = np.array([r[key] for r in base["rd"]], dtype=object)
        nc = np.array([r[key] for r in base["nc"]], dtype=object)
        nd = np.array([r[key] for r in base["nd"]], dtype=object)
        full_flip = (rc != rd) & (rc != None) & (rd != None)  # noqa: E711
        norep_flip = (nc != nd) & (nc != None) & (nd != None)  # noqa: E711

        boot_all = PatientBoot(patients_all, args.n_boot, args.seed)
        r_out: dict = {
            "full_all": _boot_metrics(boot_all, rc, rd, ans_c_all, ans_d_all, full_flip, norep_flip),
            "no_report_all": _boot_metrics(boot_all, nc, nd, ans_c_all, ans_d_all, full_flip, norep_flip),
        }
        for arm, payload in arm_data.items():
            per = payload["per_case"]
            idxs = np.array([r["pair_index"] for r in per], dtype=int)
            c_arr = np.array([r["concordant"][readout] for r in per], dtype=object)
            d_arr = np.array([r["discordant"][readout] for r in per], dtype=object)
            boot_sub = PatientBoot(patients_all[idxs], args.n_boot, args.seed)
            res = _boot_metrics(
                boot_sub, c_arr, d_arr, ans_c_all[idxs], ans_d_all[idxs], full_flip[idxs], norep_flip[idxs]
            )
            res["n_patients"] = int(len(np.unique(patients_all[idxs])))
            if arm == "mit2_indication":
                res["matched_full"] = _boot_metrics(
                    boot_sub, rc[idxs], rd[idxs], ans_c_all[idxs], ans_d_all[idxs], full_flip[idxs], norep_flip[idxs]
                )
                res["matched_no_report"] = _boot_metrics(
                    boot_sub, nc[idxs], nd[idxs], ans_c_all[idxs], ans_d_all[idxs], full_flip[idxs], norep_flip[idxs]
                )
            r_out[arm] = res
        summary["readouts"][readout] = r_out

    print(json.dumps(summary["readouts"]["generated"], indent=2), flush=True)
    if not args.write_record:
        return

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-p22-chexagent-mit-{commit[:8]}-seed{args.seed}"
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="chexagent:summary")

    g = summary["readouts"]["generated"]
    lines = [
        "% Auto-generated by scripts/run_wave3_p22_chexagent.py",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Arm & N & Flip (\%) [95\% CI] & Chg-Flip (\%) & Conc Bal Acc (\%) & Chg Disc Acc (\%) \\",
        r"\midrule",
    ]
    for label, k in (
        ("Full report (+R)", "full_all"),
        ("MIT-2 (Indication-only)", "mit2_indication"),
        ("MIT-3a (Stale-prior)", "mit3_stale_prior"),
        ("MIT-3b (Describe-first)", "mit3_describe_first"),
        ("No report (-R)", "no_report_all"),
    ):
        if k not in g:
            continue
        e = g[k]
        fr = e["flip_rate"]
        cf = e["changed_label_flip_rate"]
        ba = e["concordant_balanced_accuracy"]
        cd = e["changed_label_discordant_accuracy"]
        lines.append(
            f"{label} & {e['n_trials']} & {fr['point']*100:.2f} [{fr['low']*100:.2f}, {fr['high']*100:.2f}] "
            f"& {cf['point']*100:.2f} & {ba['point']*100:.2f} & {cd['point']*100:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (od / "metrics" / "tables.tex").write_text("\n".join(lines))

    inp_lines = [f"{sha256_file(p)}  {p.name}" for p in input_paths if p.is_file()]
    (od / "inputs.sha256").write_text("\n".join(inp_lines) + "\n")
    env_lines = [
        "# generated by scripts/run_wave3_p22_chexagent.py --summarize --write-record",
        f"# {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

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
    flat_metrics: dict[str, int | float | str | bool] = {
        "n_pairs_total": len(patients_all),
        "n_patients_total": int(len(np.unique(patients_all))),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "full_flip": g["full_all"]["flip_rate"]["point"],
        "no_report_flip": g["no_report_all"]["flip_rate"]["point"],
    }
    for arm in ARMS:
        if arm in g:
            flat_metrics[f"{arm}_flip"] = g[arm]["flip_rate"]["point"]
            flat_metrics[f"{arm}_flip_ci95_low"] = g[arm]["flip_rate"]["low"]
            flat_metrics[f"{arm}_flip_ci95_high"] = g[arm]["flip_rate"]["high"]
            flat_metrics[f"{arm}_bal_acc_c"] = g[arm]["concordant_balanced_accuracy"]["point"]
            flat_metrics[f"{arm}_changed_disc_acc"] = g[arm]["changed_label_discordant_accuracy"]["point"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "Cross-model mitigation generalization (P2.2) on StanfordAIMI/CheXagent-2-3b across 3,199 MIMIC-CXR "
            "test pairs: MIT-2 (INDICATION/HISTORY-only, fail-closed), MIT-3a (stale-prior prompt), and MIT-3b "
            "(two-step describe-first), compared directly against +R and -R with 2,000-rep patient-clustered bootstrap 95% CIs."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            "sbatch slurm/86-wave3-p22-chexagent.sh",
            f"python scripts/run_wave3_p22_chexagent.py --summarize --dir work/modalens-runs/wave3/p22/chexagent --write-record --n-boot {args.n_boot} --seed {args.seed}",
        ],
        "model": {"name": CHEXAGENT_MODEL, "revision": CHEXAGENT_REV},
        "method": {
            "readout": "forced_choice_family_sum_argmax",
            "prompt_version": (
                "CheXagent-2-3b one-question MIMIC-CXR mitigation audit with 'Answer with exactly Yes or No.' greedy 8 tokens: "
                "MIT-2 (INDICATION/HISTORY only), MIT-3a (stale-prior prefix), MIT-3b (two-step describe-first)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "MIMIC-CXR test split (work/modalens-runs/pairs/mimic_test.json)",
            "manifest_sha256": sha256_file(args.pairs),
            "pairs_sha256": sha256_file(args.pairs),
            "n_cases": len(patients_all),
            "seed": args.seed,
            "split_policy": "Full 3,199 MIMIC-CXR test pairs (293 patients); MIT-2 retains 3,046/3,199 cases with non-empty INDICATION/HISTORY fail-closed",
        },
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "CheXagent-2-3b uses its dedicated chexagent conda environment (transformers==4.40.0, torch==2.7.1) and 512x512 XraySigLIP input.",
            "Baseline +R/-R comparison uses the identical one-question MIMIC-CXR test split from work/modalens-runs/second-family/chexagent-2-3b-instr/.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="chexagent:run.json")
    ck = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in ck) + "\n"
    )
    print(f"[chexagent] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS_ROOT)
    ap.add_argument(
        "--baseline-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/second-family/chexagent-2-3b-instr",
    )
    ap.add_argument("--dir", type=Path, default=ROOT / "work/modalens-runs/wave3/p22/chexagent")
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note",
        default="MIT ORCD NVIDIA L40S/H100 (1x GPU), bfloat16, chexagent env",
    )
    args = ap.parse_args()
    if args.summarize:
        summarize(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
