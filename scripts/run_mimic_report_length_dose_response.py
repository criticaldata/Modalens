#!/usr/bin/env python3
"""Report-length dose-response driver for MIMIC-CXR (EXP-M44 #99).

Loads a cached ReadoutStore + its pairs, computes each case's trajectory via
``modalens.trajectory.analyze_case`` (reused, not reimplemented), and buckets
cases by report length (whitespace token-count proxy over ``Pair.report``) via
``modalens.eval.report_length_dose_response``, which routes every commitment
statistic through ``trajectory.partition_commitment`` (#241) so never-diverged
cases do not contaminate the median.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modalens.cache import ReadoutStore
from modalens.eval import report_length_dose_response
from modalens.schema import Pair
from modalens.trajectory import analyze_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help="pair JSON produced by `modalens pair`")
    parser.add_argument("--store", type=Path, required=True, help="cached ReadoutStore .npz")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    parser.add_argument("--n-buckets", type=int, default=4)
    args = parser.parse_args()

    with open(args.pairs) as fh:
        records = json.load(fh)
    pairs_by_case = {r["case_id"]: Pair(**r) for r in records}

    store = ReadoutStore.load(args.store)

    report_lengths = []
    trajectories = []
    for i, case_id in enumerate(store.case_ids):
        pair = pairs_by_case[case_id]
        traj = analyze_case(case_id, store.concordant[i], store.discordant[i])
        report_lengths.append(len(pair.report.split()))  # whitespace token-count proxy
        trajectories.append(traj)

    result = report_length_dose_response(report_lengths, trajectories, n_buckets=args.n_buckets)

    summary = {
        "task": "EXP-M44 #99 report-length dose-response (text-side confound check)",
        "n_cases": len(report_lengths),
        "buckets": [
            {
                "bucket": b.bucket,
                "n": b.n,
                "mean_length_tokens": b.mean_length,
                "flip_rate": b.flip_rate,
                "median_commitment_layer": b.median_commitment_layer,
                "never_diverged_rate": b.never_diverged_rate,
            }
            for b in result.buckets
        ],
        "flip_rate_trend": {
            "rho": result.flip_rate_trend.rho,
            "z": result.flip_rate_trend.z,
            "p_two_sided": result.flip_rate_trend.p_two_sided,
        },
        "commitment_layer_trend": (
            {
                "rho": result.commitment_layer_trend.rho,
                "z": result.commitment_layer_trend.z,
                "p_two_sided": result.commitment_layer_trend.p_two_sided,
            }
            if result.commitment_layer_trend is not None
            else None
        ),
    }
    print(json.dumps(summary, indent=2))
    args.out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
