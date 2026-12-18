#!/usr/bin/env python3
"""OmniMedVQA commitment-layer definition sensitivity (#329; mirrors VQA-RAD #344 / EXP-M37 #92).

Cache-based, CPU-only, on the corrected store. The commitment layer has two free knobs -- the
convergence ``threshold`` and the divergence ``metric`` -- and every OmniMedVQA commitment
number so far is quoted under one arbitrary setting (TV at 0.05). This sweeps metric x
threshold and reports, per cell, the per-group median commitment depth and the one-sided EV-01
p that image-ignoring cases commit earlier. A conclusion that survives the whole grid is a
stability band; a p that swings with the threshold is itself the finding.

Deliberately does NOT pick a best cell, and routes every median through
``partition_commitment`` so the never-diverged layer-0 sentinels stay out (#241). The grid is
read as a robustness check, not as independent tests.
"""
import json
from pathlib import Path

from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.eval import commitment_sensitivity
from modalens.trajectory import DIVERGENCE_METRICS, analyze_case, partition_commitment

OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_commitment_sensitivity")
THRESHOLDS = [0.01, 0.025, 0.05, 0.10, 0.20, 0.30]
HEADLINE = {"metric": "tv", "threshold": 0.05}  # the definition every existing number uses


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    n = len(cids)
    as_logits = bool(d["as_logits"])

    # hold the image-ignoring label at the headline definition so the sweep varies one thing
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
    computable = [g for g in grid if g["p_less_ev01"] is not None]
    sig = [g for g in computable if g["p_less_ev01"] < 0.05]
    med_band = [g["median_ignoring"] for g in grid if g["median_ignoring"] is not None]
    max_grounded = max(g["n_grounded"] for g in grid)

    if not computable:
        verdict = (f"EV-01 is not testable in any of the {len(grid)} cells: the test needs "
                   f"reconverged cases in both groups and the grounded group never exceeds "
                   f"{max_grounded} cases. Structural, not bad luck.")
    elif len(sig) == len(computable):
        verdict = (f"EV-01 significant in every computable cell ({len(sig)}/{len(computable)} of "
                   f"{len(grid)}; p range {min(ps)}-{max(ps)}), ignoring-median band "
                   f"{min(med_band)}-{max(med_band)}: the earlier-commitment direction does not "
                   f"depend on the definition knobs, though {len(grid) - len(computable)} cells "
                   f"are untestable outright.")
    else:
        verdict = (f"EV-01 is definition-dependent: significant in {len(sig)} of "
                   f"{len(computable)} computable cells ({len(grid)} total; p range "
                   f"{min(ps)}-{max(ps)}), ignoring-median band {min(med_band)}-{max(med_band)}. "
                   f"A claim quoted at TV/0.05 alone is not supported by the grid, and the swing "
                   f"is itself the finding.")

    out = {
        "n": n, "as_logits": as_logits, "source_cache": d.source_readouts,
        "headline_definition": HEADLINE, "headline_cell": head,
        "commitment_median_at_headline_partitioned": part.median,
        "never_diverged_rate_at_headline": round(part.never_diverged_rate, 4),
        "grid": grid, "n_cells": len(grid),
        "n_cells_computable": len(computable), "n_cells_ev01_significant": len(sig),
        "max_n_grounded_in_any_cell": max_grounded,
        "p_min": min(ps) if ps else None, "p_max": max(ps) if ps else None,
        "verdict": verdict,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
