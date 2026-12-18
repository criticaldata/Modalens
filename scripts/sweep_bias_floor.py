#!/usr/bin/env python3
"""Apply the response-bias floor to every cached readout store (#418). CPU only.

Answers the question the issue was filed for: how much of each lane's reported
image-ignoring rate survives once the model's own answer habits are accounted for, and are
the lanes' raw rates comparable at all.

For each store this reports the observed image-ignoring rate, the floor implied by that
model's marginal answer distribution, the excess, and the excess normalized by the available
headroom. The normalized figure is the one that compares across lanes: a uniform 4-way space
floors at 0.25 and a skewed binary near 0.69, so raw rates from the two are not on the same
scale and a lower raw rate can represent a stronger effect.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.bias_floor import bias_floor
from modalens.trajectory import analyze_case


def score_store(path: Path) -> dict | None:
    data = np.load(path, allow_pickle=True)
    if "concordant" not in data.files or "discordant" not in data.files:
        return None
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    if con.ndim != 3 or con.shape[0] == 0:
        return None
    case_ids = [str(c) for c in data["case_ids"]]
    labels = ([str(a) for a in data["answer_labels"]]
              if "answer_labels" in data.files else None)
    # decide logits-vs-probabilities from EVERY row, not one sampled row (#389)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(case_ids))]
    observed = float(np.mean([t.image_ignoring for t in traj]))
    preds = np.array([int(con[i, -1].argmax()) for i in range(len(case_ids))], dtype=int)

    floor = bias_floor(observed, preds, labels=labels)
    return {
        "store": path.name,
        "model": str(data["model_name"]) if "model_name" in data.files else None,
        "readout": str(data["readout_method"]) if "readout_method" in data.files else None,
        "n": floor.n,
        "n_answers": len(floor.answer_share),
        "answer_share": floor.answer_share,
        "image_ignoring_observed": round(floor.observed, 4),
        "bias_floor": round(floor.floor, 4),
        "excess_over_floor": round(floor.excess, 4),
        "normalized_excess": round(floor.normalized_excess, 4),
        "carries_signal_above_floor": floor.above_floor,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stores", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows, failed = [], {}
    for spec in args.stores:
        path = Path(spec)
        if not path.is_file():
            failed[path.name] = "missing"
            continue
        try:
            row = score_store(path)
        except Exception as exc:                      # noqa: BLE001
            failed[path.name] = f"{type(exc).__name__}: {exc}"
            continue
        if row is None:
            failed[path.name] = "no usable readout arrays"
            continue
        rows.append(row)
        print(f"{row['store'][:52]:<52} obs={row['image_ignoring_observed']:.3f} "
              f"floor={row['bias_floor']:.3f} excess={row['excess_over_floor']:+.3f} "
              f"norm={row['normalized_excess']:.3f}")

    summary = {
        "task": "EXP #418 response-bias floor sweep across cached stores",
        "n_stores_scored": len(rows),
        "stores_skipped": failed,
        "note": ("normalized_excess is the cross-lane comparable figure: raw rates sit on "
                 "different scales because the floor depends on the answer space and on how "
                 "skewed that model's answers are"),
        "rows": sorted(rows, key=lambda r: -r["normalized_excess"]),
    }
    if rows:
        floors = [r["bias_floor"] for r in rows]
        summary["floor_range"] = [round(min(floors), 4), round(max(floors), 4)]
        summary["verdict"] = (
            f"Scored {len(rows)} stores. Floors span {min(floors):.3f} to {max(floors):.3f}, so "
            f"raw image-ignoring rates are NOT comparable across these stores: the same raw "
            f"number means different things depending on the answer space and the model's own "
            f"answer skew. Report normalized_excess for any cross-lane statement.")
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n{summary.get('verdict', 'no stores scored')}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
