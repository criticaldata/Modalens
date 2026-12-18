#!/usr/bin/env python3
"""P4.1: Unconstrained Open-Ended Radiology Report Generation Audit (addresses PAT W5).

Evaluates MedGemma-27B greedy free-text findings generation (max_new_tokens=180) on the
400-case stratified MIMIC-CXR cohort across 4 arms:
  - no_report (-R): image-only findings generation
  - prior_report (+R): longitudinal stale-prior report + current image
  - indication_only (MIT-2): INDICATION/HISTORY only (fail-closed 382/400) + current image
  - describe_first (MIT-3b): two-step describe-image-first (-R) then synthesize with prior

Scores generated prose across all 13 CheXpert pathologies using our verified deterministic
CheXpert rule-based labeler (scripts/run_wave3_p41_chexpert_labeler.py) against MIMIC-CXR
ground-truth CheXpert labels, reporting:
  (a) open-ended finding flip rate (I_orig vs I_swap) with 2,000-rep patient-clustered 95% CIs
  (b) changed-finding discordant accuracy and concordant balanced accuracy
  (c) text-level copying / lexical Jaccard overlap with supplied prior report
  (d) newly-positive omission rate (neg -> pos)
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, default_image_loader  # noqa: E402
from modalens.schema import Pair  # noqa: E402
from run_mit2_indication import (  # noqa: E402
    DEFAULT_REPORTS_ROOT,
    extract_indication_sections,
    sha256_file,
    write_safe_json,
)
from run_report_knockout_sweep import stratified_subsample  # noqa: E402
from run_second_family import assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402
from run_wave3_p41_chexpert_labeler import FINDINGS_13, label_report  # noqa: E402
from scripts.check_run_records import schema_errors  # noqa: E402

ALL14_INSTRUCTED_RECORD = "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0"
ARMS = ("no_report", "prior_report", "indication_only", "describe_first")
STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "or",
    "and", "as", "that", "this", "there", "it", "its", "which", "has",
    "have", "had", "may", "can", "will", "would", "could", "should",
})
STUDY_RE = re.compile(r"/(p\d{2}/p\d+/s\d+)/")


def scrub_text(text: str) -> str:
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    return re.sub(r"\b[ps]?\d{5,}\b", "[NUM]", text).strip()


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z]{2,}", text.lower())
    return {t for t in toks if t not in STOP_WORDS}


def jaccard(a: str, b: str) -> float:
    sa, sb = content_tokens(a), content_tokens(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def prompt_for_arm(arm: str, prior_report: str, indication: str, desc: str) -> str:
    if arm == "no_report":
        return (
            "You are a chest radiologist. Describe the cardiopulmonary findings and support "
            "devices visible on this chest radiograph in concise clinical radiology prose (4-6 sentences)."
        )
    if arm == "prior_report":
        return (
            f"Prior radiology report:\n{prior_report}\n\n"
            "You are a chest radiologist. Based on the current chest radiograph and clinical context, "
            "write the current chest radiograph findings in concise clinical radiology prose (4-6 sentences)."
        )
    if arm == "indication_only":
        return (
            f"Clinical indication:\n{indication}\n\n"
            "You are a chest radiologist. Describe the cardiopulmonary findings and support "
            "devices visible on this chest radiograph in concise clinical radiology prose (4-6 sentences)."
        )
    if arm == "describe_first":
        return (
            f"Visual findings observed directly on the current chest radiograph:\n{desc}\n\n"
            f"Prior radiology report (from a prior study, may be outdated):\n{prior_report}\n\n"
            "Evaluate the current chest radiograph independently; if the visual findings disagree "
            "with the prior report, follow the current radiograph. Write the current chest radiograph "
            "findings in concise clinical radiology prose (4-6 sentences)."
        )
    raise ValueError(f"Unknown arm: {arm}")


def load_model(model_id: str, revision: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    return model, processor


def batched_generate(
    model,
    processor,
    items: list[tuple[str, str]],
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    import torch

    eos_ids = [processor.tokenizer.eos_token_id]
    eot_id = processor.tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
        eos_ids.append(eot_id)

    outputs: list[str] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        texts = []
        images = []
        for img_path, prompt in chunk:
            images.append([default_image_loader(img_path)])
            msgs = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        for i in range(len(chunk)):
            txt = processor.tokenizer.decode(gen[i, prompt_len:], skip_special_tokens=True)
            outputs.append(scrub_text(txt))
    return outputs


def run_arms(args: argparse.Namespace) -> None:
    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, _ = stratified_subsample(all_pairs, 400, args.seed, 0.75)
    if args.limit is not None:
        pairs = pairs[: args.limit]

    kept_ind, sec_meta = extract_indication_sections(pairs, DEFAULT_REPORTS_ROOT)
    ind_by_case = {pseudonymize_id(p.case_id, "case"): ind for _, p, ind in kept_ind}

    out_dir = args.work_dir / ("smoke" if args.limit is not None else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    arms_to_run = list(ARMS) if args.all_arms else [args.arm]
    model = processor = None

    # Cache no_report descriptions for describe_first
    nr_cache: dict[str, dict[str, str]] = {}
    nr_path = out_dir / "arm_no_report.json"
    if nr_path.is_file():
        for rec in json.loads(nr_path.read_text()).get("cases", []):
            nr_cache[rec["case_id"]] = rec

    for arm in arms_to_run:
        arm_path = out_dir / f"arm_{arm}.json"
        existing: dict[str, dict] = {}
        if arm_path.is_file():
            for rec in json.loads(arm_path.read_text()).get("cases", []):
                existing[rec["case_id"]] = rec

        if arm == "indication_only":
            target_pairs = [p for p in pairs if pseudonymize_id(p.case_id, "case") in ind_by_case]
        else:
            target_pairs = pairs

        todo = [p for p in target_pairs if pseudonymize_id(p.case_id, "case") not in existing]
        print(f"[p41:{arm}] total={len(target_pairs)}, cached={len(existing)}, todo={len(todo)}", flush=True)
        if not todo:
            continue

        if arm == "describe_first" and not all(pseudonymize_id(p.case_id, "case") in nr_cache for p in todo):
            raise RuntimeError("describe_first requires no_report outputs cached first!")

        if model is None:
            model, processor = load_model(args.model, args.revision)

        t0 = time.time()
        chunk_sz = args.batch_size * 2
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
            outs = batched_generate(model, processor, reqs, args.max_new_tokens, args.batch_size)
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
                "arm": arm,
                "n_cases": len(existing),
                "cases": [existing[pseudonymize_id(p.case_id, "case")] for p in target_pairs if pseudonymize_id(p.case_id, "case") in existing],
            }
            write_safe_json(arm_path, payload, context=f"p41:{arm}")
            print(
                f"  [p41:{arm}] {min(s + chunk_sz, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)",
                flush=True,
            )


def boot_ci(vals: np.ndarray, pats: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    if len(vals) == 0:
        return {"point": None, "ci95_low": None, "ci95_high": None, "n": 0}
    pt = float(np.mean(vals))
    uniq, inv = np.unique(pats, return_inverse=True)
    n_p = len(uniq)
    rng = np.random.default_rng(seed)
    # Pre-aggregate sum and count per patient
    p_sum = np.bincount(inv, weights=vals, minlength=n_p)
    p_cnt = np.bincount(inv, minlength=n_p).astype(float)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        draws[b] = float(np.sum(p_sum[idx]) / max(1.0, np.sum(p_cnt[idx])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": round(pt, 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4), "n": int(len(vals))}


def boot_bal_acc(y_true: np.ndarray, y_pred: np.ndarray, pats: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    if len(y_true) == 0:
        return {"point": None, "ci95_low": None, "ci95_high": None, "n": 0}
    def _ba(yt, yp):
        pos = yt == 1
        neg = yt == 0
        tpr = float(np.mean(yp[pos] == 1)) if np.any(pos) else 0.0
        tnr = float(np.mean(yp[neg] == 0)) if np.any(neg) else 0.0
        return 0.5 * (tpr + tnr)
    pt = _ba(y_true, y_pred)
    uniq, inv = np.unique(pats, return_inverse=True)
    n_p = len(uniq)
    rng = np.random.default_rng(seed)
    pos_mask = (y_true == 1).astype(float)
    neg_mask = (y_true == 0).astype(float)
    tp_p = np.bincount(inv, weights=((y_true == 1) & (y_pred == 1)).astype(float), minlength=n_p)
    tn_p = np.bincount(inv, weights=((y_true == 0) & (y_pred == 0)).astype(float), minlength=n_p)
    p_p = np.bincount(inv, weights=pos_mask, minlength=n_p)
    n_neg_p = np.bincount(inv, weights=neg_mask, minlength=n_p)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        tpr = float(np.sum(tp_p[idx]) / max(1.0, np.sum(p_p[idx])))
        tnr = float(np.sum(tn_p[idx]) / max(1.0, np.sum(n_neg_p[idx])))
        draws[b] = 0.5 * (tpr + tnr)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": round(pt, 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4), "n": int(len(y_true))}


def summarize_and_write(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, _ = stratified_subsample(all_pairs, 400, args.seed, 0.75)

    # Load MIMIC-CXR CheXpert GT labels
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
            "changed_finding_discordant_acc": boot_ci(np.array(disc_acc), np.array(disc_pats), args.n_boot, args.seed),
            "concordant_balanced_acc": boot_bal_acc(np.array(conc_yt), np.array(conc_yp), np.array(conc_pats), args.n_boot, args.seed),
            "newly_positive_omission_rate": boot_ci(np.array(neg_pos_omit), np.array(neg_pos_pats), args.n_boot, args.seed),
            "prior_jaccard_overlap": boot_ci(np.array(jacc_swap), np.array(jacc_pats), args.n_boot, args.seed),
        }

    # Load labeler verification
    lbl_eval_path = args.work_dir / "chexpert_labeler_eval.json"
    lbl_eval = json.loads(lbl_eval_path.read_text()) if lbl_eval_path.is_file() else {}

    summary = {
        "experiment": "P4.1_open_ended_report_generation",
        "model": args.model,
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
    assert_no_raw_mimic_ids(json.dumps(summary), context="p41:summary")

    print(json.dumps(summary, indent=2))
    if not args.write_record:
        return

    import torch
    import transformers

    head_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-p41-open-ended-{head_commit[:8]}-seed{args.seed}"
    od = ROOT / "results/mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)

    write_safe_json(od / "metrics/summary.json", summary, context="p41:summary.json")

    # TeX table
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

    in_lines = [f"{sha256_file(fp)}  work/modalens-runs/wave3/p41/{fp.name}" for fp in input_files]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

    env_lines = [
        "# generated by scripts/run_wave3_p41_openended.py --summarize --write-record",
        f"# P4.1 Open-ended MedGemma-27B radiology report generation audit (n=400 paired cases, 4 arms, NO_RESIDUALS=1, HEAD {head_commit[:8]})",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    ref_run = json.loads((ROOT / "results/mimic-cxr" / ALL14_INSTRUCTED_RECORD / "run.json").read_text())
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
        flat_metrics[f"{arm}_disc_acc"] = a["changed_finding_discordant_acc"]["point"]
        flat_metrics[f"{arm}_conc_bal_acc"] = a["concordant_balanced_acc"]["point"]
        flat_metrics[f"{arm}_neg_pos_omission"] = a["newly_positive_omission_rate"]["point"]
        flat_metrics[f"{arm}_prior_jaccard"] = a["prior_jaccard_overlap"]["point"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": "P4.1 unconstrained open-ended radiology report generation audit across -R, +R, MIT-2, and MIT-3b on 400 paired MIMIC-CXR cases",
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": ["python scripts/run_wave3_p41_openended.py --summarize --write-record"],
        "model": ref_run["model"],
        "method": {
            "readout": "open_ended_chexpert_rule_labeler",
            "prompt_version": "P4.1 free-text 4-6 sentence chest radiograph findings generation (max_new_tokens=180, greedy)",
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
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="p41:run.json")

    ck_files = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text("\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n")
    print(f"[p41] Wrote schema-valid record -> {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave3/p41")
    ap.add_argument("--arm", choices=ARMS, default="no_report")
    ap.add_argument("--all-arms", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="NVIDIA H200/B200/3g.135gb (ORCD)")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize_and_write(args)
    else:
        run_arms(args)


if __name__ == "__main__":
    main()
