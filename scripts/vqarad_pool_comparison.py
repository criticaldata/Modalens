#!/usr/bin/env python3
"""Does any VQA-RAD headline move on the relaxed 64-case pool? (#338 fold-in, #380 review)

#380 argued from CI width that re-caching the relaxed pool is not worth it. The review asked for
the stronger version: run it and show whether the numbers actually move. This recomputes every
cache-derived headline from BOTH stores with one code path -- so a difference is a difference in
the pool, not in how the two were measured -- and reports each with a bootstrap 95% CI plus the
shipped pool's CI for reference.

Cache-derived only, by design. The probe and steering arms need their own forward passes and,
on the relaxed pool, a different CV split unit (image-sharing components, not question groups --
#120/#338); mixing that in here would confound a pool comparison with a grouping change. Those
arms are run separately.

Reads the two stores through `VQARAD_CACHE`-style paths passed on the command line, so neither
pool is privileged in the code.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from modalens.datasets.vqarad import JSON_NAME
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

# Default is the brev-box layout the committed record was produced under (#458).
RAW_ROOT = Path(os.environ.get("VQARAD_RAW_ROOT", "/data/DATASETS/VQA-RAD"))
LABELS = ["yes", "no"]


def qid(case_id):
    return case_id[len("vqarad-"):].rsplit("-", 1)[0]


def ci(values):
    v = np.asarray(values, dtype=float)
    c = bootstrap_ci(v, seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)], "n": int(v.size)}


def headlines(store_path, raw):
    d = np.load(store_path, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)

    pred = np.array([int(con[i, -1].argmax()) for i in range(len(cids))])
    swap = np.array([int(dis[i, -1].argmax()) for i in range(len(cids))])
    gt = np.array([LABELS.index(str(raw[qid(c)]["answer"]).strip().lower()) for c in cids])

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(len(cids))]
    part = partition_commitment(traj)
    ignoring = np.array([t.image_ignoring for t in traj], dtype=float)

    return {
        "n": len(cids),
        "concordant_accuracy": ci(pred == gt),
        "flip_rate": ci(pred != swap),
        "image_ignoring_rate": ci(ignoring),
        "commitment_layer_median": part.median,
        "never_diverged_rate": round(part.never_diverged_rate, 4),
        "case_ids": cids,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shipped", required=True, help="52-case store (.npz)")
    ap.add_argument("--relaxed", required=True, help="64-case store (.npz)")
    ap.add_argument("--out", default="outputs/vqarad_pool_comparison/summary.json")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT,
                    help=f"directory holding '{JSON_NAME}' (default: $VQARAD_RAW_ROOT)")
    args = ap.parse_args()

    raw = {str(r["qid"]): r for r in json.loads((args.raw_root / JSON_NAME).read_text())}
    shipped = headlines(args.shipped, raw)
    relaxed = headlines(args.relaxed, raw)

    shared = sorted(set(shipped.pop("case_ids")) & set(relaxed.pop("case_ids")))
    moved = []
    for key in ("concordant_accuracy", "flip_rate", "image_ignoring_rate"):
        s, r = shipped[key], relaxed[key]
        # "moved" = the relaxed point estimate falls outside the shipped pool's own 95% band. The
        # two pools overlap heavily, so this is a readability check, not an independent test.
        if not (s["ci95"][0] <= r["point"] <= s["ci95"][1]):
            moved.append(key)
    if shipped["commitment_layer_median"] != relaxed["commitment_layer_median"]:
        moved.append("commitment_layer_median")

    out = {
        "shipped_pool": shipped,
        "relaxed_pool": relaxed,
        "shared_cases": len(shared),
        "relaxed_only_cases": relaxed["n"] - len(shared),
        "headlines_that_moved": moved,
        "comparison_rule": "a headline 'moved' if the relaxed point estimate falls outside the "
                           "shipped pool's 95% CI (or the commitment median changed). The pools "
                           "share most cases, so this is not an independent-sample test -- it "
                           "answers 'would a reader of the shipped table read a different number'.",
        "verdict": (
            f"No headline moves: every relaxed estimate sits inside the shipped pool's own 95% CI "
            f"and the commitment median is unchanged. The {relaxed['n'] - shipped['n']} extra cases "
            f"buy precision, not a different result -- which is the citable version of #338's "
            f"'the ceiling holds'."
            if not moved else
            f"Moved: {', '.join(moved)}. The relaxed pool is not a free precision gain -- the "
            f"shipped table's numbers are pool-dependent and must be restated, not just narrowed."
        ),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
