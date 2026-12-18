#!/usr/bin/env python3
"""Merge the per-arm #266 outputs and compute the pairwise gaps with patient-level CIs.

The SLURM array runs one arm per task so the four decodes backfill across free GPUs, which
means no single task can compute a gap: a gap needs both arms' per-case predictions. This
combiner joins them on ``case_id``, so it is also the guard that the arms really did score the
identical cohort rather than four differently-drawn ones.

CPU only, no GPU, no model load.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_modality_ablation import bootstrap_ci, paired_gap_ci, patient_of  # noqa: E402

from modalens.schema import Pair  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", required=True, help="per-arm run json files")
    ap.add_argument("--pairs", type=Path, required=True, help="pairs.json for patient grouping")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = [json.loads(Path(p).read_text()) for p in args.inputs]
    per_arm_cases: dict[str, dict[str, str]] = {}
    truth: dict[str, str] = {}
    meta = {}
    for run in runs:
        arms = list(run["arms"].keys())
        for arm in arms:
            table = {}
            for row in run["per_case"]:
                table[row["case_id"]] = row[arm]
                if row.get("answer") is not None:
                    truth[row["case_id"]] = row["answer"]
            if arm in per_arm_cases:
                raise ValueError(f"arm {arm!r} appears in more than one input file")
            per_arm_cases[arm] = table
        for key in ("model", "revision", "pairs_sha256"):
            if key in meta and meta[key] != run.get(key):
                raise ValueError(
                    f"inputs disagree on {key}: {meta[key]!r} vs {run.get(key)!r}. The arms must "
                    "share one cohort and one pinned revision to be comparable."
                )
            meta[key] = run.get(key)
        meta.setdefault("prompt_templates", {}).update(run.get("prompt_templates") or {})

    arms = sorted(per_arm_cases)
    # Intersect, then require the intersection to be the whole of every arm. A silent shrink here
    # would make the gaps be measured on a different cohort than each accuracy.
    shared = set.intersection(*(set(t) for t in per_arm_cases.values()))
    for arm, table in per_arm_cases.items():
        if len(table) != len(shared):
            raise ValueError(
                f"arm {arm!r} scored {len(table)} cases but only {len(shared)} are shared across "
                "all arms; the arms did not run on the identical cohort"
            )
    case_ids = sorted(c for c in shared if c in truth)
    print(f"arms={arms}  shared cases={len(shared)}  scorable={len(case_ids)}", flush=True)

    pair_by_id = {d["case_id"]: Pair(**d) for d in json.loads(args.pairs.read_text())}
    missing = [c for c in case_ids if c not in pair_by_id]
    if missing:
        raise ValueError(f"{len(missing)} scored cases absent from --pairs (e.g. {missing[0]!r})")
    groups = np.array([patient_of(pair_by_id[c]) for c in case_ids], dtype=object)
    y = np.array([truth[c] for c in case_ids], dtype=object)
    print(f"patients={len(np.unique(groups))}", flush=True)

    correct = {
        arm: (np.array([per_arm_cases[arm][c] for c in case_ids], dtype=object) == y).astype(float)
        for arm in arms
    }

    summary = {}
    for arm in arms:
        ok = correct[arm]
        summary[arm] = {
            "accuracy": float(ok.mean()),
            "accuracy_ci95": bootstrap_ci(ok, groups, args.n_boot, args.seed),
            "n_scored": int(ok.size),
        }
        print(f"{arm:14s} acc={summary[arm]['accuracy']:.4f} "
              f"CI={[round(v, 4) for v in summary[arm]['accuracy_ci95']]}", flush=True)

    gaps = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            ci = paired_gap_ci(correct[a], correct[b], groups, args.n_boot, args.seed)
            gaps[f"{a}_minus_{b}"] = {
                "gap": float(correct[a].mean() - correct[b].mean()),
                "gap_ci95": ci,
                "significant": not (ci[0] <= 0.0 <= ci[1]),
            }
            g = gaps[f"{a}_minus_{b}"]
            print(f"  {a}_minus_{b:24s} {g['gap']:+.4f} CI={[round(v, 4) for v in ci]} "
                  f"{'SIG' if g['significant'] else 'ns'}", flush=True)

    headline = None
    key = "full_minus_question_only"
    if key in gaps:
        ci = gaps[key]["gap_ci95"]
        if ci[0] <= 0.0 <= ci[1]:
            headline = ("LIMITATION ON THE WHOLE COHORT: question-only accuracy is within the "
                        "CI of full-input accuracy, so on this cohort the answer needs neither "
                        "the image nor the report. Every other arm's number inherits this.")
        else:
            headline = ("full input beats the question-only prior with a CI excluding zero, so "
                        "the cohort carries information beyond the question set.")
        print(f"HEADLINE: {headline}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#266",
        "experiment": "EXP-M60 modality ablation, combined",
        "inputs": [str(p) for p in args.inputs],
        "arms": summary,
        "gaps": gaps,
        "headline": headline,
        "n_cases": len(case_ids),
        "n_patients": int(len(np.unique(groups))),
        "n_boot": args.n_boot,
        "seed": args.seed,
        **meta,
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
