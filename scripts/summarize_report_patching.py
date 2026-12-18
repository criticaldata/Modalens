#!/usr/bin/env python3
"""Pool the case shards of the cross-condition patching sweep into one curve.

The patching driver shards by CASE, so its shards hold disjoint cohorts. Two disjoint shards'
intervals cannot be averaged into a pooled interval, so this reads the per-case outcome bits each
shard writes and runs ONE patient-clustered bootstrap over the union, with patients clustered across
shard boundaries (a patient can appear in both shards, since the stride slicing that made the shards
cuts across the round-robin's patient order).

Both readouts are pooled, for the true patch and for the wrong-donor control on the same axis, and
the separation test is recomputed on the pooled numbers rather than inherited from a shard.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_frozen_protocol_stats import patient_cluster_bootstrap  # noqa: E402


def bits(text: str) -> np.ndarray:
    return np.asarray([float(c) for c in text])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--curve-csv", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    shards = [json.loads(p.read_text()) for p in args.shards]
    for path, shard in zip(args.shards, shards, strict=True):
        if "per_case_bits" not in shard:
            raise SystemExit(
                f"{path} has no per_case_bits, so it cannot be pooled with another shard; "
                f"rerun that shard with the current driver"
            )
        worst = max((r["max_abs_logit_diff"] for r in shard["noop_control"]["results"]), default=0.0)
        if worst > shard["noop_control"]["tolerance"]:
            raise SystemExit(f"{path} has a failing no-op control ({worst})")

    seen_cases = set()
    for shard in shards:
        overlap = seen_cases & set(shard["case_ids_hashed"])
        if overlap:
            raise SystemExit(f"shards overlap on {len(overlap)} case(s); pooling would double count")
        seen_cases |= set(shard["case_ids_hashed"])

    patients = np.concatenate([np.asarray(s["patients_hashed"], dtype=object) for s in shards])
    eligible = np.concatenate([bits(s["eligible_bits"]) for s in shards]).astype(bool)
    present_flip = np.concatenate([bits(s["image_flip_present_bits"]) for s in shards])
    absent_flip = np.concatenate([bits(s["image_flip_absent_bits"]) for s in shards])

    layers = sorted({int(k.split(":")[0]) for s in shards for k in s["per_case_bits"]})
    variants = sorted({k.split(":")[1] for s in shards for k in s["per_case_bits"]})

    def _mean(arr: np.ndarray) -> float | None:
        return float(arr.mean()) if arr.size else None

    def ci(values: np.ndarray, mask: np.ndarray | None = None):
        vals = values if mask is None else values[mask]
        pats = patients if mask is None else patients[mask]
        if vals.size == 0:
            return None, [float("nan"), float("nan")]
        return patient_cluster_bootstrap(_mean, pats, args.n_boot, args.seed, vals)

    present_point, present_ci = ci(present_flip)
    absent_point, absent_ci = ci(absent_flip)

    rows = []
    for layer in layers:
        for variant in variants:
            key = f"{layer}:{variant}"
            missing = [str(p) for p, s in zip(args.shards, shards, strict=True) if key not in s["per_case_bits"]]
            if missing:
                raise SystemExit(f"{key} missing from {missing}; the shards swept different layers")
            patched = np.concatenate([bits(s["per_case_bits"][key]["patched_to_absent"]) for s in shards])
            control = np.concatenate([bits(s["per_case_bits"][key]["control_to_absent"]) for s in shards])
            avail = np.concatenate(
                [bits(s["per_case_bits"][key]["control_available"]) for s in shards]
            ).astype(bool)
            iflip = np.concatenate(
                [bits(s["per_case_bits"][key]["image_flip_patched"]) for s in shards]
            )
            ciflip = np.concatenate(
                [bits(s["per_case_bits"][key]["image_flip_control"]) for s in shards]
            )
            point, interval = ci(patched, eligible)
            cpoint, cinterval = ci(control, eligible & avail)
            ipoint, iinterval = ci(iflip)
            cipoint, ciinterval = ci(ciflip, avail)
            rows.append(
                {
                    "layer": layer,
                    "position_variant": variant,
                    "n_eligible": int(eligible.sum()),
                    "n_control_eligible": int((eligible & avail).sum()),
                    "flip_to_absent": point,
                    "flip_to_absent_ci95": interval,
                    "control_flip_to_absent": cpoint,
                    "control_flip_to_absent_ci95": cinterval,
                    "image_flip_rate_patched": ipoint,
                    "image_flip_rate_patched_ci95": iinterval,
                    "image_flip_rate_control": cipoint,
                    "image_flip_rate_control_ci95": ciinterval,
                    "separates_from_control": bool(
                        cpoint is not None and interval[0] > cinterval[1]
                    ),
                }
            )

    args.curve_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.curve_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "layer",
                "position_variant",
                "n_eligible",
                "flip_to_absent",
                "flip_to_absent_ci95_lo",
                "flip_to_absent_ci95_hi",
                "control_flip_to_absent",
                "control_flip_to_absent_ci95_lo",
                "control_flip_to_absent_ci95_hi",
                "image_flip_rate_patched",
                "image_flip_rate_control",
                "separates_from_control",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["layer"],
                    r["position_variant"],
                    r["n_eligible"],
                    r["flip_to_absent"],
                    r["flip_to_absent_ci95"][0],
                    r["flip_to_absent_ci95"][1],
                    r["control_flip_to_absent"],
                    r["control_flip_to_absent_ci95"][0],
                    r["control_flip_to_absent_ci95"][1],
                    r["image_flip_rate_patched"],
                    r["image_flip_rate_control"],
                    int(r["separates_from_control"]),
                ]
            )

    separating = [r for r in rows if r["separates_from_control"]]
    summary = {
        "n_shards": len(shards),
        "n_cases": int(patients.size),
        "n_patients": int(len(set(patients.tolist()))),
        "n_eligible": int(eligible.sum()),
        "layers_swept": layers,
        "position_variants": variants,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "baseline_report_present_image_flip_rate": present_point,
        "baseline_report_present_image_flip_rate_ci95": present_ci,
        "baseline_report_absent_image_flip_rate": absent_point,
        "baseline_report_absent_image_flip_rate_ci95": absent_ci,
        "noop_control_max_abs_logit_diff": max(
            (r["max_abs_logit_diff"] for s in shards for r in s["noop_control"]["results"]),
            default=None,
        ),
        "sweep": rows,
        "separating_points": separating,
        "verdict": (
            f"{len(separating)} swept point(s) where the true report-absent patch clears the "
            f"wrong-donor control's interval"
            if separating
            else "no swept layer separates the true report-absent patch from a semantically wrong, "
                 "format- and magnitude-matched donor patch"
        ),
        "curve_csv": str(args.curve_csv.name),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["verdict"])
    print(f"wrote {args.out} and {args.curve_csv}")


if __name__ == "__main__":
    main()
