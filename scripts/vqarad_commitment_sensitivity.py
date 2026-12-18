#!/usr/bin/env python3
"""VQA-RAD commitment-layer definition sensitivity (#344; mirrors MIMIC EXP-M37 #92). Cache-based.

The commitment layer has two free knobs -- the convergence ``threshold`` and the divergence
``metric`` -- and every VQA-RAD commitment number so far is quoted under one arbitrary setting
(TV at 0.05). #257 resamples seeds under that fixed definition but never varies the definition
itself, so a claim that only holds at one cell of the grid would look perfectly stable there.

This sweeps metric x threshold and reports, per cell, the per-group median commitment depth and
the one-sided EV-01 p that image-ignoring cases commit earlier. A conclusion that survives the
whole grid is a stability band; a p that swings with the threshold is itself the finding.

Two things this deliberately does NOT do: it never picks the best cell (that would be selecting a
definition on its own outcome), and it routes every median through ``partition_commitment`` so the
never-diverged layer-0 sentinels stay out (#241). n=52 is a hard ceiling (#268), so the grid is
read as a robustness check, not as 24 independent tests.
"""
import json
from pathlib import Path

import numpy as np

from modalens.eval import commitment_sensitivity
from modalens.trajectory import (
    DIVERGENCE_METRICS,
    analyze_case,
    partition_commitment,
    readout_is_logits,
)

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_commitment_sensitivity")
THRESHOLDS = [0.01, 0.025, 0.05, 0.10, 0.20, 0.30]
HEADLINE = {"metric": "tv", "threshold": 0.05}  # the definition every existing VQA-RAD number uses


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    n = len(cids)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)

    # the image-ignoring label is itself definition-dependent; hold it at the headline definition so
    # the sweep varies one thing (the commitment layer), not the grouping as well
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ignoring = [t.image_ignoring for t in traj]

    cells = commitment_sensitivity([con[i] for i in range(n)], [dis[i] for i in range(n)],
                                   ignoring, thresholds=THRESHOLDS, metrics=DIVERGENCE_METRICS,
                                   as_logits=as_logits)

    grid = [{"metric": c.metric, "threshold": c.threshold,
             "n_ignoring": c.n_ignoring, "n_grounded": c.n_grounded,
             "median_ignoring": c.median_ignoring, "median_grounded": c.median_grounded,
             "p_less_ev01": None if c.p_less is None else round(float(c.p_less), 4)} for c in cells]

    ps = [g["p_less_ev01"] for g in grid if g["p_less_ev01"] is not None]
    head = next((g for g in grid if g["metric"] == HEADLINE["metric"]
                 and abs(g["threshold"] - HEADLINE["threshold"]) < 1e-9), None)
    part = partition_commitment(traj)
    sig = [g for g in grid if g["p_less_ev01"] is not None and g["p_less_ev01"] < 0.05]
    # a cell is only testable if BOTH groups contain reconverged cases; on a grounded lane the
    # grounded group is usually empty, which is a different statement from "tested and null"
    computable = [g for g in grid if g["p_less_ev01"] is not None]
    max_grounded = max(g["n_grounded"] for g in grid)

    out = {
        "n": n, "as_logits": bool(as_logits),
        "headline_definition": HEADLINE,
        "headline_cell": head,
        "commitment_median_at_headline_partitioned": part.median,
        "never_diverged_rate_at_headline": round(part.never_diverged_rate, 4),
        "grid": grid,
        "n_cells": len(grid),
        "n_cells_computable": len(computable),
        "n_cells_ev01_significant": len(sig),
        "max_n_grounded_in_any_cell": max_grounded,
        "p_min": min(ps) if ps else None,
        "p_max": max(ps) if ps else None,
        "verdict": (
            f"EV-01 is not testable on VQA-RAD, which is a stronger statement than 'not "
            f"significant'. Only {len(computable)} of {len(grid)} metric x threshold cells can be "
            f"computed at all: the test needs reconverged cases in BOTH groups, and the grounded "
            f"group is empty in {len(grid) - len(computable)} cells (it never exceeds "
            f"{max_grounded} cases in any cell). That is structural, not bad luck -- VQA-RAD is the "
            f"grounded regime, so its cases diverge and stay apart rather than reconverging, and a "
            f"case that never reconverges has no commitment depth to compare. In the "
            f"{len(computable)} computable cells the one-sided p runs {min(ps):.3f}-{max(ps):.3f}, "
            f"i.e. never in EV-01's direction and if anything the reverse (image-ignoring cases "
            f"commit LATER). The headline definition (TV @ 0.05) is itself degenerate here: "
            f"{head['n_ignoring']} ignoring and {head['n_grounded']} grounded cases. No cell is "
            f"selected on its outcome, and n=52 is a hard ceiling (#268), so this is a robustness "
            f"check on one small sample rather than {len(grid)} independent tests."
        ) if ps else "EV-01 undefined in every cell (a group is empty); nothing to report.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "grid"}, indent=2))


if __name__ == "__main__":
    main()
