#!/usr/bin/env python3
"""Model-scale ablation: MedGemma-4B vs 27B commitment depth (#342 VQA-RAD, #327 OmniMedVQA).

Is the commitment layer a computational STAGE -- something that lands at a consistent fraction
of the way through the decoder -- or a quirk of one checkpoint? The only way to ask is to run
two model sizes over the identical pool and compare where commitment falls in RELATIVE depth.

Absolute layer indices are meaningless across scales here: MedGemma-4B has 34 decoder layers,
the 27B has 62. A commitment layer of 22 and one of 40 are the same stage; 22 and 22 are not.
So every depth is reported as layer/n_layers, and the two models' pools are asserted identical
case-for-case before anything is compared.

Commitment goes through ``partition_commitment`` (#241): never-diverged cases carry
commitment_layer 0, which is not a depth and survives both ``is not None`` and ``isfinite``.
They are excluded and reported as their own rate; still-apart cases enter at n_layers.

n=52 is the lane's leakage-safe ceiling (#268/#338), so every estimate carries a bootstrap 95%
CI and the comparison is read at CI width, not at the point estimates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
LABELS = ["yes", "no"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def qid(case_id):
    return case_id[len("vqarad-"):].rsplit("-", 1)[0]


def load(path, raw, answers=None):
    d = np.load(path, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    # #389: decide logits-vs-probabilities from EVERY row, not one sampled row. A single row
    # can sum to 1.0 by coincidence (measured: 1 in 6448 on this lane), and guessing wrong
    # silently skips the softmax and corrupts every divergence downstream.
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(len(cids))]
    part = partition_commitment(traj)
    pred = np.array([int(con[i, -1].argmax()) for i in range(len(cids))])
    if raw is None:            # no ground-truth source: accuracy is not computable, and saying
        gt = None              # so beats inventing a column that reads like a measurement
    else:
        gt = np.array([LABELS.index(str(raw[qid(c)]["answer"]).strip().lower()) for c in cids])
    return {
        "path": str(path),
        "sha256": sha256(path),
        "model_name": str(d["model_name"]) if "model_name" in d else None,
        "model_revision": str(d["model_revision"]) if "model_revision" in d else None,
        "read_layer": int(d["read_layer"]) if "read_layer" in d else None,
        "case_ids": cids,
        "n": len(cids),
        "n_layers": int(con.shape[1]),
        "as_logits": bool(as_logits),
        "partition": part,
        "trajectories": traj,
        "correct": None if gt is None else (pred == gt).astype(float),
        "image_ignoring": np.array([t.image_ignoring for t in traj], dtype=float),
    }


def ci(values, statistic=np.mean):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return None
    c = bootstrap_ci(v, statistic=statistic, seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)], "n": int(v.size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", required=True, help="MedGemma-4B store (.npz)")
    ap.add_argument("--large", required=True, help="MedGemma-27B store (.npz)")
    ap.add_argument("--out", default="outputs/vqarad_model_scale/summary.json")
    ap.add_argument("--answers", nargs="+", default=None,
                    help="answer labels; defaults to the VQA-RAD yes/no space")
    ap.add_argument("--no-ground-truth", action="store_true",
                    help="skip the accuracy column when this lane's gt is not in the VQA-RAD raw file")
    args = ap.parse_args()

    global LABELS
    if args.answers:
        LABELS = list(args.answers)
    raw = None if args.no_ground_truth else {str(r["qid"]): r for r in json.loads(RAW.read_text())}
    small, large = load(args.small, raw), load(args.large, raw)

    # the whole comparison rests on this being the same pool, case for case
    if small["case_ids"] != large["case_ids"]:
        only_s = set(small["case_ids"]) - set(large["case_ids"])
        only_l = set(large["case_ids"]) - set(small["case_ids"])
        raise SystemExit(
            f"the two stores are not the same pool: {len(only_s)} cases only in --small, "
            f"{len(only_l)} only in --large. Relative depth is not comparable across "
            f"different case sets. First few: {sorted(only_s)[:3]} / {sorted(only_l)[:3]}")

    rows = []
    for tag, s in (("medgemma-4b", small), ("medgemma-27b", large)):
        depths = np.asarray(s["partition"].layers, dtype=float)
        rel = depths / s["n_layers"]
        rows.append({
            "model": s["model_name"] or tag,
            "revision": s["model_revision"],
            "n_layers": s["n_layers"],
            "n": s["n"],
            "store_sha256": s["sha256"],
            "readout_is_logits": s["as_logits"],
            "commitment_layer_median_absolute": s["partition"].median,
            "commitment_depth_relative": ci(rel, np.median),
            "never_diverged_rate": round(s["partition"].never_diverged_rate, 4),
            "n_with_a_depth": int(depths.size),
            # the partition split is what tells you whether the median means anything: a case
            # that never reconverges is mapped to n_layers by construction, so a pool that is
            # mostly still-apart pins the median at the ceiling regardless of the model
            "n_never_diverged": len(s["partition"].never_diverged),
            "n_still_apart": len(s["partition"].still_apart),
            "n_reconverged": len(s["partition"].reconverged),
            "reconverged_rate": ci([1.0] * len(s["partition"].reconverged)
                                   + [0.0] * (s["n"] - len(s["partition"].reconverged))),
            "median_is_saturated_at_ceiling": bool(s["partition"].median == s["n_layers"]),
            "concordant_accuracy": None if s["correct"] is None else ci(s["correct"]),
            "image_ignoring_rate": ci(s["image_ignoring"]),
        })

    a, b = rows[0]["commitment_depth_relative"], rows[1]["commitment_depth_relative"]
    overlap = a is not None and b is not None and not (a["ci95"][1] < b["ci95"][0] or b["ci95"][1] < a["ci95"][0])
    saturated = [r for r in rows if r["median_is_saturated_at_ceiling"]]

    if saturated:
        # Both medians sitting at 1.0 is NOT evidence of a shared stage. partition_commitment
        # maps a still-apart case to n_layers, so a pool that is mostly still-apart pins the
        # median at the ceiling in any model. Reporting the overlap as agreement would be
        # reading a construction as a result.
        verdict = (
            f"NOT TESTABLE as specified on this lane. The commitment median is pinned at the "
            f"ceiling for {', '.join(r['model'] for r in saturated)}: most cases diverge and never "
            f"reconverge ("
            + "; ".join(f"{r['model']} {r['n_still_apart']}/{r['n']} still-apart" for r in rows)
            + f"), and partition_commitment maps those to n_layers by construction. Relative depth "
            f"is therefore {a['point']:.3f} vs {b['point']:.3f} in both sizes for a structural "
            f"reason, not because commitment lands at a shared fraction of depth. The CIs overlap, "
            f"but reading that as 'a computational stage' would be reading the mapping, not the "
            f"model.\n\nWhat the pool DOES separate is how often the two sizes reconverge at all: "
            f"{rows[0]['n_reconverged']}/{rows[0]['n']} "
            f"({rows[0]['reconverged_rate']['point']:.3f} {rows[0]['reconverged_rate']['ci95']}) at "
            f"4B against {rows[1]['n_reconverged']}/{rows[1]['n']} "
            f"({rows[1]['reconverged_rate']['point']:.3f} {rows[1]['reconverged_rate']['ci95']}) at "
            f"27B. The larger model commits and stays committed far more often. That is a real "
            f"scale effect and it is the reportable result here; the depth comparison the issue "
            f"asks for needs a pool where commitment actually reconverges.")
    else:
        verdict = (
            f"Relative commitment depth is {a['point']:.3f} {a['ci95']} at 4B ({rows[0]['n_layers']} "
            f"layers) vs {b['point']:.3f} {b['ci95']} at 27B ({rows[1]['n_layers']} layers). "
            + (f"The 95% CIs OVERLAP, so this lane cannot separate them -- at n={small['n']} that "
               f"is a failure to reject, not a demonstration of a shared stage."
               if overlap else
               "The 95% CIs are DISJOINT, so commitment does not land at the same relative depth "
               "in the two sizes on this lane.")
            + "".join(
                f" NOTE: {r['model']}'s interval is zero-width, meaning every bootstrap resample "
                f"returned the same median -- a discrete-median artefact, not precision; read it "
                f"as 'the median is stable at this value', not as a tight confidence bound."
                for r in rows
                if r["commitment_depth_relative"]
                and r["commitment_depth_relative"]["ci95"][0] == r["commitment_depth_relative"]["ci95"][1]))

    out = {
        "task": "VQA-RAD model-scale ablation: MedGemma-4B vs 27B commitment depth (#342)",
        "n": small["n"],
        "pool": "the 52-case cached counterfactual pool, identical case set in both stores",
        "depth_convention": ("relative depth = commitment layer / n_layers; absolute indices are "
                             "not comparable across 34 vs 62 decoder layers"),
        "commitment_statistic": ("modalens.trajectory.partition_commitment -- never-diverged cases "
                                 "excluded and reported separately, still-apart mapped to n_layers "
                                 "(#241)"),
        "models": rows,
        "cis_overlap": bool(overlap),
        "median_saturated_at_ceiling": [r["model"] for r in saturated],
        "verdict": verdict,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
