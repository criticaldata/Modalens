#!/usr/bin/env python3
"""CPU-side grounding-trajectory + commitment-layer analysis on a cached ReadoutStore.

Runs on the residual/readout store produced by `modalens cache` (no GPU). Produces the
paper's core measurement (TR-03/04/05, EV-01): per-case commitment layer, image-ignoring
labels, the commitment-layer distribution, and the one-sided Mann-Whitney test that
image-ignoring cases commit earlier. Also emits the threshold-sensitivity sweep (EXP-M37
#92) and enough per-case detail for the seed/subsample stability study (EXP-M28 #85).

Writes a committed run record under results/<dataset>/<run_id>/ per CONTRIBUTING.md section 10.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from modalens.eval import earlier_commitment_test
from modalens.trajectory import (
    analyze_case,
    partition_commitment,
    softmax,
    trajectory_divergence,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="ReadoutStore .npz from `modalens cache`")
    ap.add_argument("--out-dir", required=True, help="results/<dataset>/<run_id>/ dir")
    ap.add_argument("--threshold", type=float, default=0.05, help="convergence threshold (TR-04)")
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()

    store_path = Path(args.store)
    d = np.load(store_path, allow_pickle=True)
    concordant, discordant = d["concordant"], d["discordant"]
    case_ids = [str(c) for c in d["case_ids"]]
    n_cases, n_layers, _ = concordant.shape

    # Per-case trajectory analysis at the primary threshold.
    trajectories = [
        analyze_case(case_ids[i], concordant[i], discordant[i], threshold=args.threshold)
        for i in range(n_cases)
    ]
    ignoring = np.array([t.image_ignoring for t in trajectories])
    # A never-diverged case carries commitment_layer 0, which means "the image never mattered at
    # any depth", not "committed at layer 0". Being a finite int it survives `is not None`, so it
    # has to be split out explicitly; see the caution on trajectory.commitment_layer. It matters
    # doubly for EV-01 below, because never-diverged cases are image-ignoring by construction (if
    # the trajectories never separate, the final answer cannot flip), so leaving them in loads the
    # ignoring arm with zeros and manufactures the "commits earlier" direction it is testing for.
    never_diverged = np.array([t.never_diverged for t in trajectories])
    part = partition_commitment(trajectories)
    part_ign = partition_commitment([t for t, ig in zip(trajectories, ignoring) if ig])
    part_grn = partition_commitment([t for t, ig in zip(trajectories, ignoring) if not ig])
    # None commitment == "image mattered to the last layer" == never committed to text, so it
    # enters at n_layers rather than being dropped.
    commit = np.array([t.commitment_layer if t.commitment_layer is not None else n_layers
                       for t in trajectories])
    committed_mask = np.array([t.commitment_layer is not None for t in trajectories]) & ~never_diverged

    # EV-01: do image-ignoring cases commit earlier than grounded ones? Tested over cases that
    # have a real depth only, so the never-diverged sentinels cannot drive the result.
    ign_commit = commit[ignoring & ~never_diverged]
    grn_commit = commit[~ignoring & ~never_diverged]
    mw = None
    if len(ign_commit) >= 1 and len(grn_commit) >= 1:
        mw = earlier_commitment_test(ign_commit, grn_commit)

    # EXP-M37 #92: commitment-layer definition sensitivity to the threshold.
    sweep = {}
    for thr in (0.02, 0.05, 0.1, 0.2):
        traj_thr = [
            analyze_case(case_ids[i], concordant[i], discordant[i], threshold=thr)
            for i in range(n_cases)
        ]
        p = partition_commitment(traj_thr)
        # The sweep is the guard against the primary threshold being load-bearing, so it has to
        # use the same three-way split as the headline or the two disagree by construction.
        sweep[str(thr)] = {
            "n_committed": len(p.reconverged),
            "n_never_diverged": len(p.never_diverged),
            "n_still_apart": len(p.still_apart),
            "never_diverged_rate": p.never_diverged_rate,
            "median_commitment_layer": p.median,
            "mean_commitment_layer": float(np.mean(p.layers)) if p.layers.size else None,
        }

    # The most interpretable numbers: does the swapped image change the FINAL answer, and how
    # much does it perturb the trajectory mid-network. A near-zero flip rate with non-zero
    # peak divergence is the signature of text-dominance (image perturbs, answer re-converges).
    peak_div = np.array([trajectory_divergence(concordant[i], discordant[i], True).max()
                         for i in range(n_cases)])
    fin_con = softmax(concordant[:, -1, :], axis=-1).argmax(-1)
    fin_dis = softmax(discordant[:, -1, :], axis=-1).argmax(-1)
    final_flip_rate = float((fin_con != fin_dis).mean())

    summary = {
        "n_cases": int(n_cases),
        "n_layers": int(n_layers),
        "model": str(d["model_name"]),
        "readout_method": str(d["readout_method"]),
        "threshold_primary": args.threshold,
        "final_answer_flip_rate": final_flip_rate,
        "peak_divergence_median": float(np.median(peak_div)),
        "peak_divergence_max": float(peak_div.max()),
        "n_cases_peak_div_gt_threshold": int((peak_div > args.threshold).sum()),
        "image_ignoring_rate": float(ignoring.mean()),
        "n_image_ignoring": int(ignoring.sum()),
        "n_committed_to_text": int(committed_mask.sum()),
        # Every median below is over cases with a real commitment depth: never-diverged excluded
        # and reported as its own rate, still-apart entering at n_layers.
        "n_never_diverged": int(never_diverged.sum()),
        "never_diverged_rate": part.never_diverged_rate,
        "n_still_apart": len(part.still_apart),
        "median_commitment_layer_all": part.median,
        "median_commitment_layer_ignoring": part_ign.median,
        "median_commitment_layer_grounded": part_grn.median,
        "never_diverged_rate_ignoring": part_ign.never_diverged_rate,
        "never_diverged_rate_grounded": part_grn.never_diverged_rate,
        "earlier_commitment_test": (
            {"u": mw.u, "p_less": mw.p_less, "n_ignoring": len(ign_commit),
             "n_grounded": len(grn_commit)} if mw else None
        ),
        "threshold_sweep_M92": sweep,
    }

    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2))

    # Per-case detail for the #85 stability study (seed/subsample resampling is downstream).
    # never_diverged is serialized so downstream consumers can make the three-way split without
    # reloading the store; commitment_layer 0 alone cannot distinguish the two cases.
    per_case = [
        {"case_id": t.case_id, "image_ignoring": bool(t.image_ignoring),
         "commitment_layer": t.commitment_layer, "never_diverged": bool(t.never_diverged),
         "n_layers": t.n_layers}
        for t in trajectories
    ]
    (out_dir / "metrics" / "per_case.json").write_text(json.dumps(per_case))

    run = {
        "schema_version": 1,
        "run_id": args.run_id,
        "task": "TR-03/04/05 + EV-01 commitment analysis on MIMIC-CXR (CPU)",
        "status": "completed",
        "model": {"name": str(d["model_name"]), "revision": str(d["model_revision"])},
        "method": {"readout": str(d["readout_method"]), "threshold": args.threshold,
                   "prompt_version": str(d["prompt_version"])},
        "inputs": {"store": str(store_path), "store_sha256": _sha256(store_path),
                   "n_cases": int(n_cases)},
        "metrics": summary,
        "limitations": [
            (
                "Logit-lens readout (not the trained tuned lens, GL-03); a sanity pass, not the "
                "final commitment-layer claim."
            ),
            "Single split subset (n=" + str(n_cases) + "); the seed/subsample stability study "
            "(EXP-M28 #85) resamples this downstream.",
            (
                "Every commitment median excludes never-diverged cases, whose commitment_layer 0 is "
                "not a depth; read them with never_diverged_rate, since a median over 40% of cases "
                "and one over 60% are not the same claim even at the same layer."
            ),
        ],
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2))

    # checksums for the committed artifacts
    lines = []
    for rel in ("run.json", "metrics/summary.json", "metrics/per_case.json"):
        lines.append(f"{_sha256(out_dir / rel)}  {rel}")
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
