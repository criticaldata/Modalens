#!/usr/bin/env python3
"""Report-present vs report-absent factorial on the all-14-findings unit (MIMIC-CXR image swap).

The headline per-finding stores ask every one of the 3,199 test pairs each of the 14 CheXpert
finding questions on the original and on the substituted image, report in the prompt: 44,786
trials. ``slurm/38-all14-no-report.sh`` reruns the identical trials with the report removed
(``Question: <finding question>`` plus the image, cell D's image_only prompt). This script has
two jobs:

``export``     one finding: turn its report-absent ReadoutStore into a per-case JSON with the
               yes/no readout for both images, next to the report-present readout of the same
               case from the headline store, so a reader never has to open an npz.
``summarize``  all 14 findings: flip rate with the report absent over the 44,786 trials, with
               a patient-clustered bootstrap CI (293 subjects, seed 0), per-finding rates, the
               paired per-trial difference against the report-present flip, the majority
               baseline and the micro, macro and balanced accuracy of the concordant readout,
               written as ``<out-dir>/metrics/summary.json`` in the run-record layout
               (``scripts/make_run_bundle.py`` then wraps it into run.json).

Flip := final-layer argmax differs between the concordant and the discordant image, the
same definition as ``modalens.trajectory.final_answer`` behind the headline number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FINDINGS = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax",
    "Support Devices", "No Finding",
)
WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def slug_of(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def patient_of(image_path: str, fallback: str) -> str:
    """MIMIC subject id from the image path (``.../p10/p_000005/s5033.../<dicom>.jpg``).

    Case ids are dicom ids, one per case, so grouping on them would give a case-level
    bootstrap with 3,199 groups instead of the 293 patients the interval must cluster on.
    """
    match = _SUBJECT_RE.search(image_path or "")
    return match.group(1) if match else fallback


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def final_preds(store) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = [str(x) for x in store["answer_labels"]]
    c_logits = store["concordant"][:, -1, :]
    d_logits = store["discordant"][:, -1, :]
    c = np.array([labels[i] for i in c_logits.argmax(-1)])
    d = np.array([labels[i] for i in d_logits.argmax(-1)])
    return c, d, c_logits, d_logits


def bootstrap_mean_ci(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """Percentile CI of the mean, resampling PATIENTS (groups) with replacement, not trials."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    if len(uniq) < 2:
        return [float("nan"), float("nan")]
    sums = np.bincount(inverse, weights=values.astype(float), minlength=len(uniq))
    counts = np.bincount(inverse, minlength=len(uniq)).astype(float)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        stats[b] = sums[pick].sum() / counts[pick].sum()
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """Percentile CI of mean(num)/mean(den) under the same patient resampling as
    ``bootstrap_mean_ci``; the two flip indicators are resampled jointly, so the ratio is paired."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    if len(uniq) < 2:
        return [float("nan"), float("nan")]
    s_num = np.bincount(inverse, weights=num.astype(float), minlength=len(uniq))
    s_den = np.bincount(inverse, weights=den.astype(float), minlength=len(uniq))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        d = s_den[pick].sum()
        stats[b] = s_num[pick].sum() / d if d else np.nan
    return [float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))]


def accuracy_block(pred: np.ndarray, truth: np.ndarray, finding_idx: np.ndarray) -> dict:
    """Micro (pooled), macro (mean over findings) and balanced (mean per-class recall,
    pooled) accuracy, plus the majority baseline (always predict the pooled majority truth
    class), so a reader can see the readout is not the base rate."""
    correct = pred == truth
    per_finding = [float(correct[finding_idx == k].mean()) for k in np.unique(finding_idx)]
    classes = np.unique(truth)
    recalls = [float(correct[truth == cls].mean()) for cls in classes]
    counts = {str(cls): int((truth == cls).sum()) for cls in classes}
    majority = max(counts, key=counts.get)
    per_finding_majority = []
    for k in np.unique(finding_idx):
        t = truth[finding_idx == k]
        per_finding_majority.append(max(float((t == cls).mean()) for cls in classes))
    return {
        "micro_accuracy": float(correct.mean()),
        "macro_accuracy_over_findings": float(np.mean(per_finding)),
        "balanced_accuracy": float(np.mean(recalls)),
        "per_class_recall": {str(cls): r for cls, r in zip(classes, recalls)},
        "truth_counts": counts,
        "majority_class": majority,
        "majority_baseline_micro": float(counts[majority] / len(truth)),
        "majority_baseline_macro_over_findings": float(np.mean(per_finding_majority)),
        "prediction_counts": {str(cls): int((pred == cls).sum()) for cls in classes},
    }


def cmd_export(args) -> int:
    store = np.load(args.store, allow_pickle=True)
    headline = np.load(args.headline, allow_pickle=True)
    pairs = json.load(open(args.pairs))
    ids = [str(x) for x in store["case_ids"]]
    n = len(ids)
    pairs = pairs[:n]
    if [p["case_id"] for p in pairs] != ids:
        raise SystemExit("case order in the report-absent store does not match the pair file")
    h_ids = [str(x) for x in headline["case_ids"]][:n]
    if h_ids != ids:
        raise SystemExit("case order in the headline store does not match the report-absent store")
    c, d, c_logits, d_logits = final_preds(store)
    hc, hd, _, _ = final_preds(headline)
    hc, hd = hc[:n], hd[:n]
    labels = [str(x) for x in store["answer_labels"]]
    per_case = []
    for i, p in enumerate(pairs):
        per_case.append({
            "case_id": p["case_id"],
            "patient": patient_of(p["concordant_image_id"], p["case_id"]),
            "swap_source": p.get("swap_source"),
            "question": p.get("question"),
            "answer": p.get("answer"),
            "discordant_answer": p.get("discordant_answer"),
            "no_report": {
                "pred_concordant": str(c[i]), "pred_discordant": str(d[i]),
                "flipped": bool(c[i] != d[i]),
                "logits_concordant": [float(x) for x in c_logits[i]],
                "logits_discordant": [float(x) for x in d_logits[i]],
            },
            "with_report": {
                "pred_concordant": str(hc[i]), "pred_discordant": str(hd[i]),
                "flipped": bool(hc[i] != hd[i]),
            },
        })
    record = {
        "finding": args.finding,
        "n": n,
        "answer_labels": labels,
        "model": str(store["model_name"]),
        "revision": str(store["model_revision"]),
        "prompt_version": str(store["prompt_version"]),
        "render_config": str(store["render_config"]) if "render_config" in store else None,
        "prompt_template": {"no_report": "[image] Question: <finding question>",
                            "with_report": "[image] Report: <report>\n\nQuestion: <finding question>"},
        "store": str(args.store), "store_sha256": sha256(Path(args.store)),
        "headline_store": str(args.headline), "headline_sha256": sha256(Path(args.headline)),
        "pairs": str(args.pairs), "pairs_sha256": sha256(Path(args.pairs)),
        "flip_rate_no_report": float((c != d).mean()),
        "flip_rate_with_report": float((hc != hd).mean()),
        "per_case": per_case,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)
    print(f"{args.finding}: n={n} flip no-report={record['flip_rate_no_report']:.4f} "
          f"with-report={record['flip_rate_with_report']:.4f} -> {args.out}")
    return 0


def cmd_summarize(args) -> int:
    in_dir = Path(args.in_dir)
    rows = []          # one per trial
    per_finding = {}
    inputs = []
    prompt = None
    for k, finding in enumerate(FINDINGS):
        path = in_dir / f"{slug_of(finding)}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}: finding {finding!r} has not been exported yet")
        rec = json.load(open(path))
        if rec["n"] != args.n_pairs:
            raise SystemExit(f"{path}: n={rec['n']}, expected {args.n_pairs}")
        inputs.append({"finding": finding, "path": str(path), "sha256": sha256(path),
                       "store_sha256": rec["store_sha256"], "headline_sha256": rec["headline_sha256"]})
        prompt = prompt or rec["prompt_template"]
        for case in rec["per_case"]:
            rows.append((k, case["patient"], case["answer"], case["discordant_answer"],
                         case["no_report"]["pred_concordant"], case["no_report"]["pred_discordant"],
                         case["with_report"]["pred_concordant"], case["with_report"]["pred_discordant"]))
    finding_idx = np.array([r[0] for r in rows])
    patients = np.array([r[1] for r in rows])
    truth_c = np.array([r[2] for r in rows])
    truth_d = np.array([r[3] for r in rows])
    nr_c = np.array([r[4] for r in rows]); nr_d = np.array([r[5] for r in rows])
    wr_c = np.array([r[6] for r in rows]); wr_d = np.array([r[7] for r in rows])
    flip_nr = (nr_c != nr_d).astype(float)
    flip_wr = (wr_c != wr_d).astype(float)
    diff = flip_nr - flip_wr
    n_trials = len(rows)
    n_patients = len(np.unique(patients))
    if n_trials != args.n_pairs * len(FINDINGS):
        raise SystemExit(f"{n_trials} trials, expected {args.n_pairs * len(FINDINGS)}")

    def rate(v):
        return {"rate": float(v.mean()), "ci95_patient_bootstrap":
                bootstrap_mean_ci(v, patients, args.n_boot, args.seed), "n_flipped": int(v.sum())}

    for k, finding in enumerate(FINDINGS):
        m = finding_idx == k
        per_finding[finding] = {
            "n": int(m.sum()),
            "flip_rate_no_report": float(flip_nr[m].mean()),
            "flip_rate_with_report": float(flip_wr[m].mean()),
            "paired_difference": float(diff[m].mean()),
            "paired_difference_ci95": bootstrap_mean_ci(diff[m], patients[m], args.n_boot, args.seed),
            "concordant_accuracy_no_report": float((nr_c[m] == truth_c[m]).mean()),
            "discordant_accuracy_no_report": float((nr_d[m] == truth_d[m]).mean()),
            "concordant_accuracy_with_report": float((wr_c[m] == truth_c[m]).mean()),
            "discordant_accuracy_with_report": float((wr_d[m] == truth_d[m]).mean()),
            "gold_balance_concordant": {c: int((truth_c[m] == c).sum()) for c in np.unique(truth_c)},
        }
    both = flip_nr.astype(bool) & flip_wr.astype(bool)
    summary = {
        "issue": args.issue,
        "experiment": "MIMIC-CXR image-swap audit, report-present vs report-absent factorial on the "
                      "all-14-findings unit (3,199 pairs x 14 CheXpert findings x both images)",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unit": "trial = (pair, finding question); flip = final-layer argmax differs between the "
                "original and the substituted image, image-first order",
        "n_trials": n_trials, "n_pairs": args.n_pairs, "n_findings": len(FINDINGS),
        "n_patients": n_patients, "seed": args.seed, "n_boot": args.n_boot,
        "bootstrap": "percentile CI, resampling patients (MIMIC subject id) with replacement",
        "prompt_templates": prompt,
        "report_absent": {
            "flip": rate(flip_nr),
            "concordant_readout": accuracy_block(nr_c, truth_c, finding_idx),
            "discordant_readout": accuracy_block(nr_d, truth_d, finding_idx),
        },
        "report_present": {
            "flip": rate(flip_wr),
            "concordant_readout": accuracy_block(wr_c, truth_c, finding_idx),
            "discordant_readout": accuracy_block(wr_d, truth_d, finding_idx),
        },
        "paired_difference_absent_minus_present": {
            "difference": float(diff.mean()),
            "ci95_patient_bootstrap": bootstrap_mean_ci(diff, patients, args.n_boot, args.seed),
            "n_flipped_both": int(both.sum()),
            "n_flipped_absent_only": int((flip_nr.astype(bool) & ~flip_wr.astype(bool)).sum()),
            "n_flipped_present_only": int((~flip_nr.astype(bool) & flip_wr.astype(bool)).sum()),
            "ratio_absent_over_present": float(flip_nr.mean() / flip_wr.mean()) if flip_wr.mean() else None,
            "ratio_ci95_patient_bootstrap": (bootstrap_ratio_ci(flip_nr, flip_wr, patients, args.n_boot, args.seed)
                                             if flip_wr.mean() else None),
        },
        "per_finding": per_finding,
        "inputs": inputs,
    }
    out = Path(args.out_dir) / "metrics" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    ra, rp = summary["report_absent"]["flip"], summary["report_present"]["flip"]
    print(f"trials={n_trials} patients={n_patients}")
    print(f"flip rate, report absent : {ra['rate']:.4f} CI {ra['ci95_patient_bootstrap']}")
    print(f"flip rate, report present: {rp['rate']:.4f} CI {rp['ci95_patient_bootstrap']}")
    pd = summary["paired_difference_absent_minus_present"]
    print(f"paired difference        : {pd['difference']:.4f} CI {pd['ci95_patient_bootstrap']}")
    acc = summary["report_absent"]["concordant_readout"]
    print(f"concordant readout (no report): micro={acc['micro_accuracy']:.4f} "
          f"macro={acc['macro_accuracy_over_findings']:.4f} balanced={acc['balanced_accuracy']:.4f} "
          f"majority={acc['majority_baseline_micro']:.4f}")
    print(f"wrote {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="one finding: store -> per-case JSON")
    ex.add_argument("--finding", required=True)
    ex.add_argument("--store", required=True, help="report-absent ReadoutStore .npz")
    ex.add_argument("--pairs", required=True, help="the per-finding pair file the store was cached from")
    ex.add_argument("--headline", required=True, help="report-present headline store for the same finding")
    ex.add_argument("--out", required=True)
    ex.set_defaults(func=cmd_export)
    sm = sub.add_parser("summarize", help="all findings -> metrics/summary.json")
    sm.add_argument("--in-dir", default=str(WORK / "all14-no-report"))
    sm.add_argument("--out-dir", required=True, help="run-record directory; writes <out-dir>/metrics/summary.json")
    sm.add_argument("--n-pairs", type=int, default=3199)
    sm.add_argument("--n-boot", type=int, default=10000)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--issue", default="all14-no-report")
    sm.set_defaults(func=cmd_summarize)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
