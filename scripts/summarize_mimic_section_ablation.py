#!/usr/bin/env python3
"""Summarize the MIMIC-CXR report-section ablation (EXP-M24 #81).

Loads the three per-variant ReadoutStores (findings_only / impression_only /
both_sections), computes per-case flip rate + commitment layer via
``modalens.trajectory.analyze_case`` (reused, not reimplemented), and reports each
variant's own metrics plus the same metrics restricted to the case-id intersection
across all three (since a case missing its requested section drops from that
variant's manifest -- see build_manifest's fail-closed behavior).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from modalens.cache import ReadoutStore
from modalens.trajectory import analyze_case, partition_commitment

VARIANTS = ("findings_only", "impression_only", "both_sections")


def _per_case_trajectories(store: ReadoutStore) -> dict[str, object]:
    return {str(cid): analyze_case(str(cid), store.concordant[i], store.discordant[i])
            for i, cid in enumerate(store.case_ids)}


def _aggregate(trajs: dict[str, object]) -> dict:
    n = len(trajs)
    if n == 0:
        return {"n": 0, "flip_rate": None, "mean_commitment_layer": None,
                "median_commitment_layer": None, "n_never_diverged": None}
    flips = [not t.image_ignoring for t in trajs.values()]
    # never-diverged layer-0 sentinels stay out of the medians, still-apart enter at
    # n_layers (#241) -- partition_commitment is the shared router for that convention
    part = partition_commitment(list(trajs.values()))
    return {
        "n": n,
        "flip_rate": sum(flips) / n,
        "n_flips": sum(flips),
        "mean_commitment_layer": float(part.layers.mean()) if part.layers.size else None,
        "median_commitment_layer": part.median,
        "n_never_diverged": len(part.never_diverged),
        "never_diverged_rate": part.never_diverged_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stores-dir", type=Path, required=True,
                         help="directory containing <variant>.npz for each of "
                              f"{VARIANTS}")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    args = parser.parse_args()

    per_variant_trajs = {}
    for variant in VARIANTS:
        store = ReadoutStore.load(args.stores_dir / f"{variant}.npz")
        per_variant_trajs[variant] = _per_case_trajectories(store)

    common_ids = set.intersection(*(set(t) for t in per_variant_trajs.values()))

    summary = {"per_variant": {}, "per_variant_on_intersection": {}, "n_intersection": len(common_ids)}
    for variant, trajs in per_variant_trajs.items():
        summary["per_variant"][variant] = _aggregate(trajs)
        intersection_trajs = {cid: t for cid, t in trajs.items() if cid in common_ids}
        summary["per_variant_on_intersection"][variant] = _aggregate(intersection_trajs)

    both = summary["per_variant_on_intersection"]["both_sections"]["flip_rate"]
    impression = summary["per_variant_on_intersection"]["impression_only"]["flip_rate"]
    findings = summary["per_variant_on_intersection"]["findings_only"]["flip_rate"]
    summary["impression_only_reproduces_both_sections"] = (
        both is not None and impression is not None and abs(impression - both) <= 0.05
    )
    summary["findings_only_reproduces_both_sections"] = (
        both is not None and findings is not None and abs(findings - both) <= 0.05
    )

    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
