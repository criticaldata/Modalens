#!/usr/bin/env python3
"""Summarize the MIMIC-CXR prompt-template/answer-order sensitivity sweep (EXP-M42 #97).

Loads the four per-variant ReadoutStores (direct_yesno / direct_noyes / clinical_yesno /
impression_yesno), computes per-case flip rate + commitment layer via
``modalens.trajectory.analyze_case`` (reused, not reimplemented), and reports each variant's
flip rate with a Wilson 95% CI (``modalens.stats.wilson_ci``) plus its median commitment layer
via ``trajectory.partition_commitment`` (#241): never-diverged cases carry commitment_layer==0,
which is not a real depth, and are excluded from the median and reported as their own
never_diverged_rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modalens.cache import ReadoutStore
from modalens.stats import wilson_ci
from modalens.trajectory import analyze_case, partition_commitment

VARIANTS = ("direct_yesno", "direct_noyes", "clinical_yesno", "impression_yesno")


def _variant_summary(store: ReadoutStore) -> dict:
    n = len(store.case_ids)
    trajs = [
        analyze_case(case_id, store.concordant[i], store.discordant[i])
        for i, case_id in enumerate(store.case_ids)
    ]
    n_flips = sum(1 for t in trajs if not t.image_ignoring)
    ci = wilson_ci(n_flips, n)
    part = partition_commitment(trajs)
    return {
        "n_cases": n,
        "n_flips": n_flips,
        "flip_rate": ci.point,
        "flip_rate_ci95": [ci.low, ci.high],
        "median_commitment_layer": part.median,
        "never_diverged_rate": part.never_diverged_rate,
        "n_never_diverged": len(part.never_diverged),
        "n_still_apart": len(part.still_apart),
        "n_reconverged": len(part.reconverged),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stores-dir", type=Path, required=True,
                         help="directory containing readouts_<variant>.npz for each of "
                              f"{VARIANTS}")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    args = parser.parse_args()

    per_variant = {}
    for variant in VARIANTS:
        store = ReadoutStore.load(args.stores_dir / f"readouts_{variant}.npz")
        per_variant[variant] = _variant_summary(store)

    def _overlaps(a: str, b: str) -> bool:
        a_lo, a_hi = per_variant[a]["flip_rate_ci95"]
        b_lo, b_hi = per_variant[b]["flip_rate_ci95"]
        return a_lo <= b_hi and b_lo <= a_hi

    result = {
        "per_variant": per_variant,
        "ci_overlap": {
            "direct_yesno_vs_direct_noyes": _overlaps("direct_yesno", "direct_noyes"),
            "direct_yesno_vs_clinical_yesno": _overlaps("direct_yesno", "clinical_yesno"),
            "direct_yesno_vs_impression_yesno": _overlaps("direct_yesno", "impression_yesno"),
        },
    }
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
