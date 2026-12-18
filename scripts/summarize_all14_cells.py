#!/usr/bin/env python3
"""The four modality cells on the all-14-findings unit (MIMIC-CXR, 3,199 pairs x 14 questions).

Every cell answers the identical 44,786 (pair, finding question) trials; they differ only in
what the prompt carries:

    cell            report   image      source
    full            yes      original   headline per-finding stores, concordant readout
    image_only      no       original   slurm/38 report-absent stores (all14-no-report), concordant
    text_only       yes      none       slurm/40 ablation-driver outputs (all14-cells-<model>)
    question_only   no       none       slurm/40, same file

For each cell: micro accuracy, balanced accuracy, sensitivity (recall of "yes"), specificity
(recall of "no"), per-finding balanced accuracy, all against the finding question's CheXpert
label for the original image, plus the majority baseline. Then the 2x2 decomposition: the image
effect with and without the report, the report effect with and without the image, and the
interaction, on micro and balanced accuracy. Every interval is a percentile bootstrap that
resamples PATIENTS (293 MIMIC subjects), and one set of draws is shared by all cells so the
contrasts are paired: the same resampled patients enter both sides of each difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
CELLS = ("full", "image_only", "text_only", "question_only")
WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")


def slug_of(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trials(args) -> tuple[dict, dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list]:
    """One row per trial, in finding order then pair order, for all four cells."""
    preds = {c: [] for c in CELLS}
    truth, patients, finding_idx, inputs = [], [], [], []
    for k, finding in enumerate(FINDINGS):
        slug = slug_of(finding)
        nr_path = Path(args.no_report_dir) / f"{slug}.json"
        cells_path = Path(args.cells_dir) / f"{slug}.json"
        head_path = Path(args.headline_dir) / f"perfinding_{slug}_{args.split}_n{args.n_pairs}_{args.model_slug}.npz"
        for p in (nr_path, cells_path, head_path):
            if not p.exists():
                raise SystemExit(f"missing {p}: finding {finding!r} is not complete")
        nr = json.load(open(nr_path))
        cl = json.load(open(cells_path))
        head = np.load(head_path, allow_pickle=True)
        labels = [str(x) for x in head["answer_labels"]]
        h_ids = [str(x) for x in head["case_ids"]]
        h_pred = [labels[i] for i in head["concordant"][:, -1, :].argmax(-1)]
        if nr["n"] != args.n_pairs or cl["n_pairs"] != args.n_pairs or len(h_ids) != args.n_pairs:
            raise SystemExit(f"{finding}: n mismatch nr={nr['n']} cells={cl['n_pairs']} headline={len(h_ids)}")
        if {"text_only", "question_only"} - set(cl["arms"]):
            raise SystemExit(f"{cells_path}: arms {list(cl['arms'])}, need text_only and question_only")
        for i, (a, b) in enumerate(zip(nr["per_case"], cl["per_case"])):
            if not (a["case_id"] == b["case_id"] == h_ids[i]):
                raise SystemExit(f"{finding}: case order differs at row {i}")
            if a["answer"] != b["answer"]:
                raise SystemExit(f"{finding}: label differs at row {i} ({a['answer']} vs {b['answer']})")
            preds["full"].append(a["with_report"]["pred_concordant"])
            if a["with_report"]["pred_concordant"] != h_pred[i]:
                raise SystemExit(f"{finding}: headline readout differs from the exported one at row {i}")
            preds["image_only"].append(a["no_report"]["pred_concordant"])
            preds["text_only"].append(b["text_only"])
            preds["question_only"].append(b["question_only"])
            truth.append(a["answer"]); patients.append(a["patient"]); finding_idx.append(k)
        inputs.append({
            "finding": finding,
            "headline_store": str(head_path), "headline_sha256": sha256(head_path),
            "no_report_json": str(nr_path), "no_report_sha256": sha256(nr_path),
            "cells_json": str(cells_path), "cells_sha256": sha256(cells_path),
            "cells_model": cl["model"], "cells_revision": cl["revision"],
            "no_report_model": nr["model"], "no_report_revision": nr["revision"],
        })
        prompts = cl["prompt_templates"]
    meta = {"prompt_templates": {
        "full": "[image] Report: <report>\\n\\nQuestion: <finding question>",
        "image_only": "[image] Question: <finding question>",
        "text_only": prompts["text_only"], "question_only": prompts["question_only"]}}
    return (meta, {c: np.array(v) for c, v in preds.items()}, np.array(truth),
            np.array(patients), np.array(finding_idx), inputs)


class ClusterBoot:
    """Patient-resampled sums, shared across every statistic so contrasts are paired."""

    def __init__(self, patients: np.ndarray, n_boot: int, seed: int):
        self.uniq, self.inv = np.unique(patients, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.n = len(self.uniq)
        self.draws = rng.integers(0, self.n, size=(n_boot, self.n))
        # multiplicity of each patient in each draw, (n_boot, n_patients)
        self.weights = np.stack([np.bincount(d, minlength=self.n) for d in self.draws]).astype(float)

    def sums(self, values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        v = values.astype(float)
        if mask is not None:
            v = v * mask
        per_patient = np.bincount(self.inv, weights=v, minlength=self.n)
        return self.weights @ per_patient        # (n_boot,)


def ci(x: np.ndarray) -> list[float]:
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def cell_stats(pred: np.ndarray, truth: np.ndarray, boot: ClusterBoot, mask: np.ndarray | None = None) -> dict:
    """Point estimates and bootstrap vectors for one cell (optionally one finding)."""
    m = np.ones(len(truth), bool) if mask is None else mask
    correct = (pred == truth).astype(float)
    yes = (truth == "yes"); no = (truth == "no")
    n = boot.sums(m)
    acc_b = boot.sums(correct, m) / n
    sens_b = boot.sums(correct, m & yes) / boot.sums(m & yes)
    spec_b = boot.sums(correct, m & no) / boot.sums(m & no)
    bal_b = (sens_b + spec_b) / 2
    sens = float(correct[m & yes].mean()); spec = float(correct[m & no].mean())
    point = {
        "n": int(m.sum()),
        "micro_accuracy": float(correct[m].mean()), "micro_accuracy_ci95": ci(acc_b),
        "balanced_accuracy": (sens + spec) / 2, "balanced_accuracy_ci95": ci(bal_b),
        "sensitivity": sens, "sensitivity_ci95": ci(sens_b),
        "specificity": spec, "specificity_ci95": ci(spec_b),
        "prediction_counts": {"yes": int((pred[m] == "yes").sum()), "no": int((pred[m] == "no").sum())},
    }
    return {"point": point, "acc_b": acc_b, "bal_b": bal_b}


def contrast(a: dict, b: dict) -> dict:
    """a minus b, on micro and balanced accuracy, paired through the shared draws."""
    d_acc = a["acc_b"] - b["acc_b"]; d_bal = a["bal_b"] - b["bal_b"]
    out = {
        "micro_accuracy": a["point"]["micro_accuracy"] - b["point"]["micro_accuracy"],
        "micro_accuracy_ci95": ci(d_acc),
        "balanced_accuracy": a["point"]["balanced_accuracy"] - b["point"]["balanced_accuracy"],
        "balanced_accuracy_ci95": ci(d_bal),
    }
    out["micro_significant"] = not (out["micro_accuracy_ci95"][0] <= 0 <= out["micro_accuracy_ci95"][1])
    out["balanced_significant"] = not (out["balanced_accuracy_ci95"][0] <= 0 <= out["balanced_accuracy_ci95"][1])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headline-dir", default=str(WORK / "stores"))
    ap.add_argument("--no-report-dir", default=str(WORK / "all14-no-report"))
    ap.add_argument("--cells-dir", default=str(WORK / "all14-cells-27b"))
    ap.add_argument("--model-slug", default="27b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-pairs", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True, help="run-record directory; writes <out-dir>/metrics/summary.json")
    args = ap.parse_args(argv)

    meta, preds, truth, patients, finding_idx, inputs = load_trials(args)
    n_trials = len(truth)
    if n_trials != args.n_pairs * len(FINDINGS):
        raise SystemExit(f"{n_trials} trials, expected {args.n_pairs * len(FINDINGS)}")
    boot = ClusterBoot(patients, args.n_boot, args.seed)
    print(f"trials={n_trials} patients={boot.n} draws={args.n_boot} seed={args.seed}", flush=True)

    stats = {c: cell_stats(preds[c], truth, boot) for c in CELLS}
    majority = "no" if (truth == "no").mean() >= 0.5 else "yes"
    majority_rate = float((truth == majority).mean())

    per_finding = {}
    for k, finding in enumerate(FINDINGS):
        m = finding_idx == k
        row = {"n": int(m.sum()), "n_yes": int((truth[m] == "yes").sum()),
               "majority_baseline": float(max((truth[m] == "yes").mean(), (truth[m] == "no").mean()))}
        for c in CELLS:
            s = cell_stats(preds[c], truth, boot, m)["point"]
            row[c] = {"balanced_accuracy": s["balanced_accuracy"],
                      "balanced_accuracy_ci95": s["balanced_accuracy_ci95"],
                      "micro_accuracy": s["micro_accuracy"],
                      "sensitivity": s["sensitivity"], "specificity": s["specificity"]}
        per_finding[finding] = row

    decomposition = {
        "image_effect_with_report (full - text_only)": contrast(stats["full"], stats["text_only"]),
        "image_effect_without_report (image_only - question_only)": contrast(stats["image_only"], stats["question_only"]),
        "report_effect_with_image (full - image_only)": contrast(stats["full"], stats["image_only"]),
        "report_effect_without_image (text_only - question_only)": contrast(stats["text_only"], stats["question_only"]),
    }
    inter_acc = ((stats["full"]["acc_b"] - stats["text_only"]["acc_b"])
                 - (stats["image_only"]["acc_b"] - stats["question_only"]["acc_b"]))
    inter_bal = ((stats["full"]["bal_b"] - stats["text_only"]["bal_b"])
                 - (stats["image_only"]["bal_b"] - stats["question_only"]["bal_b"]))
    p = {c: stats[c]["point"] for c in CELLS}
    decomposition["interaction ((full - text_only) - (image_only - question_only))"] = {
        "micro_accuracy": (p["full"]["micro_accuracy"] - p["text_only"]["micro_accuracy"])
                          - (p["image_only"]["micro_accuracy"] - p["question_only"]["micro_accuracy"]),
        "micro_accuracy_ci95": ci(inter_acc),
        "balanced_accuracy": (p["full"]["balanced_accuracy"] - p["text_only"]["balanced_accuracy"])
                             - (p["image_only"]["balanced_accuracy"] - p["question_only"]["balanced_accuracy"]),
        "balanced_accuracy_ci95": ci(inter_bal),
    }
    d = decomposition["interaction ((full - text_only) - (image_only - question_only))"]
    d["micro_significant"] = not (d["micro_accuracy_ci95"][0] <= 0 <= d["micro_accuracy_ci95"][1])
    d["balanced_significant"] = not (d["balanced_accuracy_ci95"][0] <= 0 <= d["balanced_accuracy_ci95"][1])

    summary = {
        "experiment": "MIMIC-CXR modality factorial on the all-14-findings unit: full, image_only, "
                      "text_only, question_only on the same 44,786 (pair, finding question) trials",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unit": "trial = (pair, finding question); every cell is scored against the finding "
                "question's CheXpert label for the original image",
        "n_trials": n_trials, "n_pairs": args.n_pairs, "n_findings": len(FINDINGS),
        "n_patients": int(boot.n), "n_boot": args.n_boot, "seed": args.seed,
        "bootstrap": "percentile CI resampling patients (MIMIC subject id) with replacement; one "
                     "shared set of draws for every cell, so each contrast is paired",
        "model_slug": args.model_slug,
        "prompt_templates": meta["prompt_templates"],
        "majority_class": majority, "majority_baseline_micro": majority_rate,
        "truth_counts": {"yes": int((truth == "yes").sum()), "no": int((truth == "no").sum())},
        "cells": p,
        "decomposition": decomposition,
        "per_finding": per_finding,
        "inputs": inputs,
    }
    out = Path(args.out_dir) / "metrics" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    for c in CELLS:
        s = p[c]
        print(f"{c:14s} micro={s['micro_accuracy']:.4f} {s['micro_accuracy_ci95']} "
              f"bal={s['balanced_accuracy']:.4f} {s['balanced_accuracy_ci95']} "
              f"sens={s['sensitivity']:.4f} spec={s['specificity']:.4f} pred_yes={s['prediction_counts']['yes']}")
    print(f"majority baseline ({majority}) = {majority_rate:.4f}")
    for k, v in decomposition.items():
        print(f"  {k}: micro {v['micro_accuracy']:+.4f} {v['micro_accuracy_ci95']} | "
              f"balanced {v['balanced_accuracy']:+.4f} {v['balanced_accuracy_ci95']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
