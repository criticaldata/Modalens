#!/usr/bin/env python3
"""Summarize the MIMIC-CXR modality-order ablation (EXP-M43 #98).

Loads the two per-order ReadoutStores (image_first / text_first), computes per-case
flip rate + commitment layer via ``modalens.trajectory.analyze_case`` (reused, not
reimplemented), and reports each order's flip rate plus its median commitment layer
via ``trajectory.partition_commitment`` (#241): never-diverged cases carry
commitment_layer==0, which is not a real depth, and are excluded from the median and
reported separately as their own never_diverged_rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modalens.cache import ReadoutStore
from modalens.trajectory import analyze_case, partition_commitment

ORDERS = ("image_first", "text_first")


def _per_order_summary(store: ReadoutStore) -> dict:
    n = len(store.case_ids)
    trajs = [
        analyze_case(case_id, store.concordant[i], store.discordant[i])
        for i, case_id in enumerate(store.case_ids)
    ]
    n_flips = sum(1 for t in trajs if not t.image_ignoring)
    part = partition_commitment(trajs)
    return {
        "n_cases": n,
        "n_flips": n_flips,
        "flip_rate": n_flips / n,
        "median_commitment_layer": part.median,
        "never_diverged_rate": part.never_diverged_rate,
        "n_never_diverged": len(part.never_diverged),
        "n_still_apart": len(part.still_apart),
        "n_reconverged": len(part.reconverged),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-first-store", type=Path, required=True)
    parser.add_argument("--text-first-store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    args = parser.parse_args()

    stores = {
        "image_first": ReadoutStore.load(args.image_first_store),
        "text_first": ReadoutStore.load(args.text_first_store),
    }
    per_order = {order: _per_order_summary(stores[order]) for order in ORDERS}

    result = {
        "per_order": per_order,
        "flip_rate_diff_text_minus_image": (
            per_order["text_first"]["flip_rate"] - per_order["image_first"]["flip_rate"]
        ),
    }
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
