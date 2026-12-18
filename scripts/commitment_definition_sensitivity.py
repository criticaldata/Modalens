#!/usr/bin/env python3
"""Does the commitment finding survive its own definitional choices? (EXP-M52 #406)

Every MIMIC commitment number is computed at one threshold with one divergence metric, and
nothing has shown the finding survives the other choices. OmniMedVQA has this check as #329;
the best-powered lane does not.

The question is not academic here. Two results this pass already showed the statistic is
fragile: #410 found the median pinned at the ceiling because still-diverged cases are mapped
to ``n_layers`` by construction, and #405 found the depth causally under-determined. And the
project has been bitten before, by the layer-0 sentinel that moved a Mann-Whitney p from
0.001167 to 0.050561 while every median stayed at exactly 59.0. A definitional choice here
can cross alpha without moving the number anyone is checking.

The grid is every metric in ``DIVERGENCE_METRICS`` crossed with a threshold sweep. For each
cell we report the quantities a reader would actually quote, and then how many cells preserve
the headline rather than how many produce a pretty number.

Reported per cell:
    median_commitment_layer   over cases with a real depth, the usual headline
    never_diverged_rate       cases that never cross threshold, which carry no depth at all
    still_apart_rate          cases mapped to n_layers by construction (#410's saturation)
    reconverged_rate          the only population with a genuinely measured depth
    median_saturated          whether the median has pinned at the ceiling

CPU only: reads cached readouts, computes no forward passes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import (
    DIVERGENCE_METRICS,
    commitment_layer,
    divergence,
    label_image_ignoring,
)

# tv/js/cosine live in [0, 1]; kl is in nats and unbounded, so a shared sweep would be
# meaningless for it. Each metric therefore gets a range matched to its own scale.
THRESHOLD_GRID = {
    "tv": [0.01, 0.02, 0.05, 0.10, 0.20, 0.30],
    "js": [0.01, 0.02, 0.05, 0.10, 0.20, 0.30],
    "cosine": [0.01, 0.02, 0.05, 0.10, 0.20, 0.30],
    "kl": [0.005, 0.01, 0.05, 0.10, 0.50, 1.00],
}


def score_cell(con: np.ndarray, dis: np.ndarray, as_logits: bool,
               metric: str, threshold: float) -> dict:
    """One (metric, threshold) cell, partitioned the way #241 requires."""
    n_cases, n_layers = con.shape[0], con.shape[1]
    never, still_apart, depths = 0, 0, []

    for i in range(n_cases):
        div = divergence(con[i], dis[i], metric=metric, as_logits=as_logits)
        if not (div > threshold).any():
            # never crosses threshold: no commitment layer exists, and its sentinel 0 is not
            # a depth. Counting it as depth 0 is the layer-0 trap this project has already hit.
            never += 1
            continue
        layer = commitment_layer(div, threshold)
        if layer is None:
            # diverged and never reconverged: mapped to n_layers BY CONSTRUCTION, which is a
            # convention for computing a median rather than a depth the model committed at
            still_apart += 1
            depths.append(n_layers)
        else:
            depths.append(int(layer))

    reconverged = len(depths) - still_apart
    median = float(np.median(depths)) if depths else None
    return {
        "metric": metric,
        "threshold": threshold,
        "n": n_cases,
        "median_commitment_layer": median,
        "median_saturated": bool(median is not None and median >= n_layers),
        "never_diverged_rate": round(never / n_cases, 4),
        "still_apart_rate": round(still_apart / n_cases, 4),
        "reconverged_rate": round(reconverged / n_cases, 4),
        "n_with_a_depth": len(depths),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = np.load(args.store, allow_pickle=True)
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    case_ids = [str(c) for c in data["case_ids"]]
    # decide logits-vs-probabilities from EVERY row, not one sampled row (#389)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    n_layers = int(con.shape[1])
    print(f"{len(case_ids)} cases, {n_layers} layers, as_logits={as_logits}")

    # image_ignoring does not depend on threshold or metric (it compares final answers), so it
    # is reported once as the anchor the grid is judged against rather than per cell
    ignoring = float(np.mean([label_image_ignoring(con[i], dis[i], as_logits)
                              for i in range(len(case_ids))]))

    cells = []
    for metric in DIVERGENCE_METRICS:
        for threshold in THRESHOLD_GRID[metric]:
            cell = score_cell(con, dis, as_logits, metric, threshold)
            cells.append(cell)
            print(f"  {metric:>6} @ {threshold:<5} median={cell['median_commitment_layer']} "
                  f"saturated={cell['median_saturated']} "
                  f"never={cell['never_diverged_rate']:.3f} "
                  f"apart={cell['still_apart_rate']:.3f} "
                  f"recon={cell['reconverged_rate']:.3f}")

    saturated = [c for c in cells if c["median_saturated"]]
    medians = [c["median_commitment_layer"] for c in cells
               if c["median_commitment_layer"] is not None]
    recon = [c["reconverged_rate"] for c in cells]

    # The headline this grid is testing is "commitment is late", i.e. the median sits in the
    # top third of the decoder. Reporting the fraction of cells preserving it is the point:
    # a claim that holds in one cell out of twenty-four is a claim about that cell.
    late = [c for c in cells if c["median_commitment_layer"] is not None
            and c["median_commitment_layer"] >= (2 / 3) * n_layers]
    frac_late = len(late) / len(cells) if cells else 0.0
    frac_saturated = len(saturated) / len(cells) if cells else 0.0

    verdict = (
        f"'Commitment is late' holds in {len(late)} of {len(cells)} cells "
        f"({frac_late:.0%}). Medians span {min(medians):.1f} to {max(medians):.1f} of "
        f"{n_layers}. But {len(saturated)} of {len(cells)} cells ({frac_saturated:.0%}) have "
        f"a median pinned at the ceiling, where the number is set by the still-apart mapping "
        f"rather than measured, and the reconverged fraction (the only population with a real "
        f"depth) ranges {min(recon):.3f} to {max(recon):.3f} across the grid. Read the "
        f"lateness claim as robust to the definitional choices ONLY in the cells that are not "
        f"saturated; elsewhere it is the convention, not the model.")

    out = {
        "task": "EXP-M52 commitment-layer definition sensitivity on MIMIC (#406)",
        "store": args.store,
        "n_cases": len(case_ids),
        "n_layers": n_layers,
        "readout_is_logits": as_logits,
        "image_ignoring_rate": round(ignoring, 4),
        "image_ignoring_note": ("independent of threshold and metric, since it compares final "
                                "answers; reported once as the anchor for the grid"),
        "n_cells": len(cells),
        "fraction_cells_median_late": round(frac_late, 4),
        "fraction_cells_median_saturated": round(frac_saturated, 4),
        "median_range": [min(medians), max(medians)] if medians else None,
        "reconverged_rate_range": [min(recon), max(recon)],
        "cells": cells,
        "verdict": verdict,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("\n" + verdict)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
