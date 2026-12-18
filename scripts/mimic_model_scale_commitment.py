#!/usr/bin/env python3
"""MIMIC model-scale ablation: MedGemma-4B vs 27B relative commitment depth (EXP-M56 #410).

Is the commitment layer a computational STAGE, landing at a consistent fraction of the way
through the decoder, or a quirk of one checkpoint? Two lanes already asked and could not
answer: #342 (VQA-RAD) was declared NOT TESTABLE at n=52 because the commitment median
saturated at the ceiling, and #327 (OmniMedVQA) returned overlapping CIs at n=427. MIMIC has
n=3199, so it is the lane that can actually test the cross-lane claim.

Absolute layer indices are not comparable here: MedGemma-4B has 34 decoder layers and the
27B has 62. A commitment layer of 22 and one of 40 are the same stage; 22 and 22 are not. So
every depth is reported as layer/n_layers, and the two pools are asserted identical case for
case before anything is compared.

The saturation check is not optional. ``partition_commitment`` maps a still-apart case to
n_layers by construction, so a pool that is mostly still-apart pins the median at the ceiling
for a structural reason in ANY model. Reading two ceiling-pinned medians as agreement is
reading the mapping, not the model, and that is exactly how #342 produced a clean-looking
1.000 that meant nothing.

CPU only: reads two cached readout stores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment


def load(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    # decide logits-vs-probabilities from EVERY row, not one sampled row (#389)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(case_ids))]
    part = partition_commitment(traj)
    return {
        "path": path,
        "case_ids": case_ids,
        "model_name": str(data["model_name"]) if "model_name" in data.files else None,
        "model_revision": str(data["model_revision"]) if "model_revision" in data.files else None,
        "n_layers": int(con.shape[1]),
        "n": len(case_ids),
        "as_logits": bool(as_logits),
        "partition": part,
        "image_ignoring": np.array([t.image_ignoring for t in traj], dtype=float),
    }


def ci(values, statistic=np.mean) -> dict | None:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    c = bootstrap_ci(arr, statistic=statistic, seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
            "n": int(arr.size)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small", required=True, help="MedGemma-4B readout store")
    ap.add_argument("--large", required=True, help="MedGemma-27B readout store")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    small, large = load(args.small), load(args.large)

    # The whole comparison rests on this being the same pool, case for case. #396's driver
    # refuses rather than intersecting, and the same rule applies here: an intersection
    # would quietly redefine the cohort rather than surface that the stores disagree.
    if small["case_ids"] != large["case_ids"]:
        only_s = set(small["case_ids"]) - set(large["case_ids"])
        only_l = set(large["case_ids"]) - set(small["case_ids"])
        raise SystemExit(
            f"the two stores are not the same pool: {len(only_s)} cases only in --small, "
            f"{len(only_l)} only in --large. Relative depth is not comparable across "
            f"different case sets. First few: {sorted(only_s)[:3]} / {sorted(only_l)[:3]}")

    rows = []
    for tag, store in (("medgemma-4b", small), ("medgemma-27b", large)):
        depths = np.asarray(store["partition"].layers, dtype=float)
        relative = depths / store["n_layers"]
        n_recon = len(store["partition"].reconverged)
        rows.append({
            "model": store["model_name"] or tag,
            "revision": store["model_revision"],
            "store": store["path"],
            "n_layers": store["n_layers"],
            "n": store["n"],
            "readout_is_logits": store["as_logits"],
            "commitment_layer_median_absolute": store["partition"].median,
            "commitment_depth_relative": ci(relative, np.median),
            # the partition split is what says whether the median means anything
            "n_never_diverged": len(store["partition"].never_diverged),
            "n_still_apart": len(store["partition"].still_apart),
            "n_reconverged": n_recon,
            "reconverged_rate": ci([1.0] * n_recon + [0.0] * (store["n"] - n_recon)),
            "never_diverged_rate": round(store["partition"].never_diverged_rate, 4),
            "median_is_saturated_at_ceiling":
                bool(store["partition"].median == store["n_layers"]),
            # Exact equality with the ceiling is a symptom, not a diagnostic: it fires only
            # when the sentinel population happens to cross half the cases, and reads as a
            # clean False right up to that point (#416 review). The fractions are what
            # actually says how much of the median is sentinel rather than measured depth.
            "ceiling_sentinel_fraction": round(len(store["partition"].still_apart)
                                               / store["n"], 4) if store["n"] else None,
            # The median is taken over the DIVERGED cases only (#241 excludes never-diverged),
            # so this is the denominator that says how much of the median is sentinel rather
            # than measured depth, and it is the figure quoted in the #416 review.
            "ceiling_sentinel_fraction_of_diverged": round(
                len(store["partition"].still_apart)
                / (len(store["partition"].still_apart) + len(store["partition"].reconverged)), 4)
            if (len(store["partition"].still_apart) + len(store["partition"].reconverged)) else None,
            "zero_sentinel_fraction": round(len(store["partition"].never_diverged)
                                            / store["n"], 4) if store["n"] else None,
            "image_ignoring_rate": ci(store["image_ignoring"]),
        })

    a, b = rows[0]["commitment_depth_relative"], rows[1]["commitment_depth_relative"]
    overlap = (a is not None and b is not None
               and not (a["ci95"][1] < b["ci95"][0] or b["ci95"][1] < a["ci95"][0]))
    saturated = [r for r in rows if r["median_is_saturated_at_ceiling"]]

    if saturated:
        # The true shape is the OPPOSITE of "most cases diverge and never reconverge": most
        # cases never diverge at all, and among the minority that do, more stay apart than
        # reconverge. That minority alone is enough to pin the median at the ceiling, since
        # partition_commitment maps a still-apart case to n_layers by construction (#416).
        never_diverged_clause = "; ".join(
            f"{r['model']} {r['n_never_diverged']}/{r['n']} never-diverged" for r in rows)
        # Per model, never pooled into one claim: on this lane 4B reconverges MORE often than
        # it stays apart, so a blanket "more stay apart than reconverge" is false for it and
        # true only of 27B (#416 review). State each arm's own direction.
        still_vs_reconverged_clause = "; ".join(
            f"{r['model']} {r['n_still_apart']} still-apart vs {r['n_reconverged']} "
            f"reconverged ({'more stay apart' if r['n_still_apart'] > r['n_reconverged'] else 'more reconverge'})"
            for r in rows)
        sentinel_clause = "; ".join(
            f"{r['model']} {r['ceiling_sentinel_fraction_of_diverged']:.2%} of its diverged "
            f"cases at the ceiling ({r['ceiling_sentinel_fraction']:.2%} of all cases) and "
            f"{r['zero_sentinel_fraction']:.2%} never diverged"
            for r in rows if r["ceiling_sentinel_fraction_of_diverged"] is not None)
        verdict = (
            f"NOT TESTABLE as specified on this lane, the same outcome as #342. The "
            f"commitment median is pinned at the ceiling for "
            f"{', '.join(r['model'] for r in saturated)}: most cases never diverge at all "
            f"({never_diverged_clause}); among the minority that do diverge, the direction "
            f"differs by arm ({still_vs_reconverged_clause}), and partition_commitment maps "
            f"a still-apart case to n_layers by construction, which alone is enough to pin "
            f"the median. Any agreement between the two relative depths is the mapping, not "
            f"the model. Sentinel fractions, which are the diagnostic rather than the exact "
            f"median-equals-ceiling test: {sentinel_clause}. Whether a fraction-based bar "
            f"should replace exact equality as the trigger is a cross-lane convention call, "
            f"not this driver's to make.")
    elif overlap:
        # Two overlapping MARGINAL intervals are not a difference test, and nothing here
        # computes the paired difference or a minimum detectable effect, so neither
        # "consistent with a shared stage" nor "well-powered" is supported by what was run
        # (#416 review; same defect @duckyquang corrected in wilson_ci's docstring on #446).
        verdict = (
            f"NOT DECIDED. Relative commitment depth is {a['point']:.3f} {a['ci95']} at 4B "
            f"({rows[0]['n_layers']} layers) against {b['point']:.3f} {b['ci95']} at 27B "
            f"({rows[1]['n_layers']} layers) over n={small['n']} shared cases. The two "
            f"MARGINAL intervals overlap, which is not a test of their difference: no paired "
            f"difference interval and no minimum detectable effect were computed here, so "
            f"this lane says nothing about whether the depths agree and nothing about how "
            f"large a difference it could have detected. Reporting it as a well-powered "
            f"non-rejection would be an inference the run does not support.")
    else:
        verdict = (
            f"DISJOINT: commitment does NOT land at the same relative depth in the two "
            f"sizes. {a['point']:.3f} {a['ci95']} at 4B against {b['point']:.3f} {b['ci95']} "
            f"at 27B, n={small['n']}. The cross-lane 'computational stage' framing is "
            f"contradicted by the best-powered lane and must be retracted or qualified.")

    zero_width = [r["model"] for r in rows
                  if r["commitment_depth_relative"]
                  and r["commitment_depth_relative"]["ci95"][0]
                  == r["commitment_depth_relative"]["ci95"][1]]
    if zero_width:
        verdict += (
            f" NOTE: {', '.join(zero_width)} has a zero-width interval, meaning every "
            f"bootstrap resample returned the same median. That is a discrete-median "
            f"artefact, not precision; read it as 'the median is stable at this value'.")

    out = {
        "task": "EXP-M56 MIMIC model-scale ablation, MedGemma-4B vs 27B (#410)",
        "n": small["n"],
        "pool": "the 3199-case MIMIC atelectasis test cohort, identical case set in both stores",
        "depth_convention": ("relative depth = commitment layer / n_layers; absolute indices "
                             "are not comparable across 34 vs 62 decoder layers"),
        "commitment_statistic": ("modalens.trajectory.partition_commitment: never-diverged "
                                 "excluded, still-apart entered at n_layers (#241)"),
        "models": rows,
        "cis_overlap": bool(overlap),
        "median_saturated_at_ceiling": [r["model"] for r in saturated],
        "verdict": verdict,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("\n" + verdict)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
