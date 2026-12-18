#!/usr/bin/env python3
"""Swap-severity dose-response on MIMIC-CXR (EXP-M22 #80).

Buckets discordant pairs by how different the swapped-in image's CheXpert profile is from
the original case's (Hamming distance over the 14 CheXpert labels, i.e. size of the symmetric
difference between the two positive-finding sets), and tests whether a larger visual-evidence
conflict moves the commitment layer earlier and/or raises the image-swap flip rate.

Reuses ``modalens.trajectory.analyze_case``/``partition_commitment`` (via
``modalens.eval.commitment_layer_by_group``, #241-safe) and
``modalens.eval.spearman_trend`` for the dose-response trend test. CPU-only: no new model
run, just a grouping/aggregation pass over an already-cached ``ReadoutStore`` (per the
issue's own stated compute).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modalens.cache import ReadoutStore
from modalens.data import load_cases
from modalens.datasets.mimic_cxr import label_positives
from modalens.eval import commitment_layer_by_group, spearman_trend
from modalens.stats import wilson_ci
from modalens.trajectory import analyze_case


def _severity_bucket(n: int) -> str:
    """0/1/2 exact, "3+" pooled -- large severities are rare and would be underpowered alone."""
    return str(n) if n < 3 else "3+"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                         help="manifest CSV covering every case/image in --pairs, including "
                              "swap-image sources (needed to look up the swapped image's own "
                              "CheXpert profile)")
    parser.add_argument("--pairs", type=Path, required=True, help="pair JSON produced by `modalens pair`")
    parser.add_argument("--store", type=Path, required=True, help="cached ReadoutStore .npz")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    parser.add_argument("--per-case-out", type=Path, default=None,
                         help="optional path for a per-case table (case_id, severity, flipped, "
                              "commitment_layer, never_diverged) so rho/p are independently "
                              "reproducible without re-deriving severities from raw pairs/manifest")
    args = parser.parse_args()

    cases = load_cases(args.manifest)
    positives_by_image = {c.image_id: label_positives(c.label) for c in cases}

    with open(args.pairs) as fh:
        records = json.load(fh)
    pairs_by_case = {r["case_id"]: r for r in records}

    store = ReadoutStore.load(args.store)

    severities = []
    trajectories = []
    for i, case_id in enumerate(store.case_ids):
        pair = pairs_by_case[case_id]
        discordant_image_id = pair["discordant_image_id"]
        if discordant_image_id not in positives_by_image:
            raise KeyError(
                f"swap image {discordant_image_id!r} (case {case_id!r}) is not covered by "
                f"--manifest {args.manifest} -- its CheXpert profile can't be looked up, so "
                f"the severity metric would silently collapse to len(own_positives) instead "
                f"of erroring. Pass a --manifest that covers every swap-image source."
            )
        own_positives = set(label_positives(pair.get("label")))
        swapped_positives = set(positives_by_image[discordant_image_id])
        severities.append(len(own_positives ^ swapped_positives))
        trajectories.append(analyze_case(case_id, store.concordant[i], store.discordant[i]))

    bucket_labels = [_severity_bucket(s) for s in severities]
    by_group = commitment_layer_by_group(trajectories, bucket_labels)

    buckets = []
    for group in by_group.groups:
        idx = [i for i, b in enumerate(bucket_labels) if b == group.group]
        n_flips = sum(1 for i in idx if not trajectories[i].image_ignoring)
        ci = wilson_ci(n_flips, len(idx))
        buckets.append({
            "severity_bucket": group.group,
            "n": len(idx),
            "n_flips": n_flips,
            "flip_rate": ci.point,
            "flip_rate_ci95": [ci.low, ci.high],
            "median_commitment_layer": group.median,
            "never_diverged_rate": group.never_diverged_rate,
        })
    buckets.sort(key=lambda b: (b["severity_bucket"] == "3+", b["severity_bucket"]))

    def _safe_trend(x, y):
        # spearman_trend raises on a constant array (e.g. a zero-flip pool) rather than
        # silently returning NaN -- that's a real "cannot test this trend" state, not an error
        # in this driver, so report it as None rather than crashing the whole summary.
        try:
            return spearman_trend(x, y)
        except ValueError:
            return None

    flips = [0.0 if t.image_ignoring else 1.0 for t in trajectories]
    flip_trend = _safe_trend(severities, flips)

    depth_idx = [i for i, t in enumerate(trajectories) if not t.never_diverged]
    commitment_trend = (
        _safe_trend(
            [severities[i] for i in depth_idx],
            [float(trajectories[i].commitment_layer)
             if trajectories[i].commitment_layer is not None
             else float(trajectories[i].n_layers)
             for i in depth_idx],
        )
        if len(depth_idx) >= 3
        else None
    )

    result = {
        "task": "EXP-M22 #80 swap-severity dose-response",
        "n_cases": len(severities),
        "severity_metric": "Hamming distance (symmetric difference size) over the 14 CheXpert labels",
        "buckets": buckets,
        "flip_rate_trend": (
            {"rho": flip_trend.rho, "z": flip_trend.z, "p_two_sided": flip_trend.p_two_sided}
            if flip_trend is not None
            else None
        ),
        "commitment_layer_trend": (
            {"rho": commitment_trend.rho, "z": commitment_trend.z, "p_two_sided": commitment_trend.p_two_sided}
            if commitment_trend is not None
            else None
        ),
    }
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2))

    if args.per_case_out is not None:
        per_case = [
            {
                "case_id": store.case_ids[i],
                "severity": severities[i],
                "flipped": not trajectories[i].image_ignoring,
                "commitment_layer": trajectories[i].commitment_layer,
                "never_diverged": trajectories[i].never_diverged,
            }
            for i in range(len(severities))
        ]
        args.per_case_out.write_text(json.dumps(per_case, indent=2))


if __name__ == "__main__":
    main()
