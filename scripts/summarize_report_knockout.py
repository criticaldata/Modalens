#!/usr/bin/env python3
"""Pool the layer shards of the report-knockout sweep into one curve, and check they agree.

Each shard of ``run_report_knockout_sweep.py`` recomputes the same subsample's baselines and its
own no-op control, because a shard whose numbers cannot be read on their own is not worth having.
That redundancy is used here as a consistency gate rather than thrown away: every shard must report
the identical case set (by hashed id, in order) and identical baselines, since they share a seed and
a subsample rule. A mismatch means the shards are not measuring the same cohort and pooling them
would produce a curve stitched from two different experiments.

Output is a tidy per-layer curve for the intervention and every control on one axis, plus the
separation test the verdict rests on.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CONTROL_OF = {"report": "image_matched", "report_matched": "text_all"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--curve-csv", type=Path, required=True)
    args = ap.parse_args()

    shards = [json.loads(p.read_text()) for p in args.shards]
    ref = shards[0]
    for path, shard in zip(args.shards, shards, strict=True):
        if shard["case_ids_hashed"] != ref["case_ids_hashed"]:
            raise SystemExit(
                f"{path} covers a different case set than {args.shards[0]}; the shards share a "
                f"seed and a subsample rule, so this means they are not the same experiment"
            )
        for key in ("baseline_report_present_flip_rate", "baseline_report_absent_flip_rate"):
            if shard[key] != ref[key]:
                raise SystemExit(
                    f"{path} reports {key}={shard[key]} against {ref[key]} in "
                    f"{args.shards[0]}; identical cases must give identical baselines"
                )
        noop = shard.get("baselines", {}).get("noop", {}).get("identical_logit_rate")
        if noop is not None and noop != 1.0:
            raise SystemExit(f"{path} has a failing no-op control ({noop})")

    rows = []
    seen = set()
    for shard in shards:
        for row in shard["sweep"]:
            key = (row["arm"], row["variant"], row["query_scope"], row["layer"])
            if key in seen:
                raise SystemExit(f"duplicate sweep point across shards: {key}")
            seen.add(key)
            rows.append(row)
    rows.sort(key=lambda r: (r["variant"], r["query_scope"], r["arm"], r["layer"]))
    by_key = {(r["arm"], r["variant"], r["query_scope"], r["layer"]): r for r in rows}

    present = ref["baseline_report_present_flip_rate"]
    absent = ref["baseline_report_absent_flip_rate"]
    separating = []
    for row in rows:
        control_arm = CONTROL_OF.get(row["arm"])
        if control_arm is None:
            continue
        ctrl = by_key.get((control_arm, row["variant"], row["query_scope"], row["layer"]))
        if ctrl is None:
            continue
        if row["flip_rate_ci95"][0] > present and row["flip_rate_ci95"][0] > ctrl["flip_rate_ci95"][1]:
            separating.append(
                {
                    "arm": row["arm"],
                    "control_arm": control_arm,
                    "variant": row["variant"],
                    "query_scope": row["query_scope"],
                    "layer": row["layer"],
                    "flip_rate": row["flip_rate"],
                    "flip_rate_ci95": row["flip_rate_ci95"],
                    "control_flip_rate": ctrl["flip_rate"],
                    "control_flip_rate_ci95": ctrl["flip_rate_ci95"],
                }
            )

    fields = [
        "arm",
        "variant",
        "query_scope",
        "layer",
        "layer_type",
        "n_cases",
        "n_flipped",
        "flip_rate",
        "flip_rate_ci95_lo",
        "flip_rate_ci95_hi",
        "flip_rate_decisive",
        "restoration_fraction",
        "agreement_report_label_concordant",
        "agreement_report_label_substituted",
        "identical_logit_rate",
    ]
    args.curve_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.curve_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "arm": row["arm"],
                    "variant": row["variant"],
                    "query_scope": row["query_scope"],
                    "layer": row["layer"],
                    "layer_type": row.get("layer_type"),
                    "n_cases": row["n_cases"],
                    "n_flipped": row["n_flipped"],
                    "flip_rate": row["flip_rate"],
                    "flip_rate_ci95_lo": row["flip_rate_ci95"][0],
                    "flip_rate_ci95_hi": row["flip_rate_ci95"][1],
                    "flip_rate_decisive": row.get("flip_rate_decisive"),
                    "restoration_fraction": row.get("restoration_fraction"),
                    "agreement_report_label_concordant": row["agreement_report_label_concordant"],
                    "agreement_report_label_substituted": row["agreement_report_label_substituted"],
                    "identical_logit_rate": row["identical_logit_rate"],
                }
            )

    peaks = {}
    for variant in sorted({r["variant"] for r in rows}):
        for qscope in sorted({r["query_scope"] for r in rows}):
            arm_rows = [
                r
                for r in rows
                if r["arm"] == "report" and r["variant"] == variant and r["query_scope"] == qscope
            ]
            if arm_rows:
                best = max(arm_rows, key=lambda r: r["flip_rate"])
                peaks[f"{variant}/{qscope}"] = {
                    "layer": best["layer"],
                    "flip_rate": best["flip_rate"],
                    "flip_rate_ci95": best["flip_rate_ci95"],
                    "restoration_fraction": best.get("restoration_fraction"),
                }

    summary = {
        "n_shards": len(shards),
        "n_cases": ref["n_cases"],
        "n_patients": ref["n_patients"],
        "layers_swept": sorted({r["layer"] for r in rows}),
        "n_layers_swept": len({r["layer"] for r in rows}),
        "conditions": sorted({f"{r['arm']}:{r['variant']}:{r['query_scope']}" for r in rows}),
        "baseline_report_present_flip_rate": present,
        "baseline_report_absent_flip_rate": absent,
        "baselines": ref["baselines"],
        "instrument_check": ref.get("instrument_check"),
        "span_sizes": ref["span_sizes"],
        "peak_report_arm_by_condition": peaks,
        "separating_points": separating,
        "verdict": (
            f"{len(separating)} swept point(s) where the report arm's 95% interval clears both the "
            f"report-present baseline and its magnitude-matched control's interval"
            if separating
            else "no swept point separates the report knockout from both the report-present "
                 "baseline and its magnitude-matched control"
        ),
        "curve_csv": str(args.curve_csv.name),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["peak_report_arm_by_condition"], indent=2))
    print(summary["verdict"])
    print(f"wrote {args.out} and {args.curve_csv}")


if __name__ == "__main__":
    main()
