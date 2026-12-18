#!/usr/bin/env python3
"""Select the cases the lens arbitration can actually run on (EXP-M50 #405).

#91 found Pearson r = -0.09 between logit-lens and tuned-lens commitment layers. A
correlation cannot say which instrument is right; only an intervention can. But the
intervention is only defined on cases where BOTH lenses give a real depth to inject at, and
where those depths actually differ, so this selects that set and writes it out before any GPU
time is spent.

Three filters, each of which would otherwise silently weaken the experiment:

* **A real depth under both lenses.** ``partition_commitment`` returns 0 for never-diverged
  cases, which is a sentinel and not a depth (the layer-0 trap this project has already been
  bitten by), and None for still-apart cases. Injecting at a sentinel would be injecting at
  the embedding layer while calling it a commitment layer.
* **The two depths must differ.** Where both lenses agree on the layer, arms A and B are the
  same intervention, so the case contributes nothing to the contrast and only dilutes it.
* **The layer must be in range for the model.** A depth at or past the final layer has no
  decoder block left to hook.

The output records the per-case layer pair, so the steering run injects at each case's own
depth rather than at a pooled median. That distinction matters: #91's disagreement is
per case, and a pooled median would average it away before the experiment starts.

CPU only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import analyze_case, partition_commitment


def commitment_by_case(store_path: str) -> tuple[dict[str, int | None], int]:
    """case_id -> commitment layer (None where there is no real depth), plus n_layers."""
    data = np.load(store_path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(case_ids))]
    part = partition_commitment(traj)

    # CommitmentPartition.layers is ordered `reconverged + still_apart`, NOT case order, and
    # is shorter than case_ids because never-diverged cases have no depth at all. Zipping it
    # against case_ids pairs the wrong case with the wrong layer and silently truncates.
    # Only `reconverged` cases carry a real measured depth: `still_apart` cases are mapped to
    # n_layers by construction, which is a convention for computing a median, not a layer the
    # model actually committed at, so injecting there would be injecting at a placeholder.
    out: dict[str, int | None] = {c: None for c in case_ids}
    layers = np.asarray(part.layers)
    for index, case_id in enumerate(part.reconverged):
        out[case_id] = int(layers[index])
    return out, int(con.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logit-lens", required=True)
    ap.add_argument("--tuned-lens", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    logit, n_layers_logit = commitment_by_case(args.logit_lens)
    tuned, n_layers_tuned = commitment_by_case(args.tuned_lens)
    if n_layers_logit != n_layers_tuned:
        raise SystemExit(
            f"layer counts differ ({n_layers_logit} vs {n_layers_tuned}); the two lenses must "
            f"describe the same decoder for a per-layer arbitration to mean anything")
    n_layers = n_layers_logit

    shared = sorted(set(logit) & set(tuned))
    both_real = [c for c in shared if logit[c] is not None and tuned[c] is not None]
    # the last layer has no block after it to hook, so it cannot host an injection
    in_range = [c for c in both_real
                if 0 < logit[c] < n_layers - 1 and 0 < tuned[c] < n_layers - 1]
    differing = [c for c in in_range if logit[c] != tuned[c]]

    selected = [{"case_id": c,
                 "logit_lens_layer": logit[c],
                 "tuned_lens_layer": tuned[c],
                 "layer_gap": abs(logit[c] - tuned[c])}
                for c in differing]

    gaps = [s["layer_gap"] for s in selected]
    out = {
        "task": "EXP-M50 lens arbitration case selection (#405)",
        "n_layers": n_layers,
        "n_shared": len(shared),
        "n_with_real_depth_both_lenses": len(both_real),
        "n_in_range": len(in_range),
        "n_selected_differing_layers": len(differing),
        "layer_gap_median": float(np.median(gaps)) if gaps else None,
        "layer_gap_max": int(max(gaps)) if gaps else None,
        "stores": {"logit_lens": args.logit_lens, "tuned_lens": args.tuned_lens},
        "selection_rule": (
            "both lenses give a real (non-sentinel, non-None) depth, both depths are strictly "
            "inside the decoder, and the two depths differ so arms A and B are distinct "
            "interventions"),
        "cases": selected,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")

    print(f"shared cases:                    {len(shared)}")
    print(f"  real depth under both lenses:  {len(both_real)}")
    print(f"  both depths inside the decoder:{len(in_range)}")
    print(f"  depths actually differ:        {len(differing)}   <- the arbitration set")
    if gaps:
        print(f"  median layer gap:              {np.median(gaps):.1f} (max {max(gaps)})")
    if len(differing) < 30:
        print("\nWARNING: fewer than 30 usable cases. A paired flip-rate contrast at this n "
              "will not separate the arms; report the power problem rather than the point "
              "estimate.")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
