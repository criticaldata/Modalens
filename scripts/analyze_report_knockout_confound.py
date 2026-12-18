#!/usr/bin/env python3
"""Separate report-specific override from generic text-position disruption, on the data already run.

THE PROBLEM THIS EXISTS FOR. On the headline arm (cumulative, query scope text) the report knockout
restores image sensitivity, but so does ``text_all``, the control that blocks the question and the
instruction from the same positions over the same depth window. A flip caused by the model no longer
knowing what was asked is not image sensitivity restored, so a flip rate alone cannot tell the two
apart wherever both arms move. This script asks whether they are the same effect, using three
readings the flip rate does not give:

1. A PAIRED difference. The two arms are measured on the identical 400 cases, so the difference is
   available per case and its interval is a patient-clustered bootstrap of that difference, not the
   overlap of two marginal intervals. Two intervals overlapping is not a null.
2. WHICH cases flip. If the two arms are one effect, the same cases should flip. Jaccard and phi
   against what independence would give say whether they do.
3. WHERE the answer goes. A report-specific effect should move the answer off the report's label;
   generic disruption need not. Agreement with the report-derived label is compared against the two
   real operating points measured in the same run, report present and report absent.

The decisive subset (the asked finding's label differs between the two images) is carried
throughout, since only there does following the image mean anything.
"""

from __future__ import annotations

import argparse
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
    ap.add_argument("--variant", default="cumulative")
    ap.add_argument("--query-scope", default="text")
    ap.add_argument("--arm", default="report")
    ap.add_argument("--controls", nargs="+", default=["text_all", "image_matched"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    shards = [json.loads(p.read_text()) for p in args.shards]
    ref = shards[0]
    for path, shard in zip(args.shards, shards, strict=True):
        if shard["case_ids_hashed"] != ref["case_ids_hashed"]:
            raise SystemExit(f"{path} covers a different case set; the arms are not comparable")

    patients = np.asarray(ref["patients_hashed"], dtype=object)
    decisive = bits(ref["decisive_bits"]).astype(bool)

    flips: dict[tuple[str, int], np.ndarray] = {}
    rows: dict[tuple[str, int], dict] = {}
    for shard in shards:
        for key, bitstring in shard["per_case_flip_bits"].items():
            arm, variant, qscope, layer = key.split(":")
            if variant != args.variant or qscope != args.query_scope:
                continue
            flips[(arm, int(layer))] = bits(bitstring)
        for row in shard["sweep"]:
            if row["variant"] == args.variant and row["query_scope"] == args.query_scope:
                rows[(row["arm"], row["layer"])] = row

    layers = sorted({layer for _arm, layer in flips if _arm == args.arm})

    def _mean(a: np.ndarray) -> float | None:
        return float(a.mean()) if a.size else None

    def ci(values: np.ndarray, mask: np.ndarray | None = None):
        vals = values if mask is None else values[mask]
        pats = patients if mask is None else patients[mask]
        return patient_cluster_bootstrap(_mean, pats, args.n_boot, args.seed, vals)

    out_rows = []
    for layer in layers:
        a = flips[(args.arm, layer)]
        entry = {
            "layer": layer,
            "arm": args.arm,
            "flip_rate": float(a.mean()),
            "flip_rate_decisive": float(a[decisive].mean()),
            "agreement_report_label_concordant": rows[(args.arm, layer)][
                "agreement_report_label_concordant"
            ],
            "agreement_report_label_substituted": rows[(args.arm, layer)][
                "agreement_report_label_substituted"
            ],
            "controls": {},
        }
        for control in args.controls:
            b = flips.get((control, layer))
            if b is None:
                continue
            diff = a - b
            point, interval = ci(diff)
            dpoint, dinterval = ci(diff, decisive)
            n_a, n_b = int(a.sum()), int(b.sum())
            both = int(((a > 0) & (b > 0)).sum())
            union = int(((a > 0) | (b > 0)).sum())
            n = a.size
            expected = n_a * n_b / n if n else 0.0
            denom = np.sqrt(n_a * n_b * (n - n_a) * (n - n_b))
            phi = float((both * n - n_a * n_b) / denom) if denom > 0 else None
            entry["controls"][control] = {
                "control_flip_rate": float(b.mean()),
                "control_flip_rate_decisive": float(b[decisive].mean()),
                "paired_difference": point,
                "paired_difference_ci95": interval,
                "paired_difference_decisive": dpoint,
                "paired_difference_decisive_ci95": dinterval,
                "separates_paired": bool(interval[0] > 0),
                "separates_paired_decisive": bool(dinterval[0] > 0),
                "n_arm_flips": n_a,
                "n_control_flips": n_b,
                "n_both": both,
                "n_union": union,
                "jaccard": (both / union) if union else None,
                "expected_overlap_if_independent": expected,
                "phi": phi,
                "control_agreement_report_label_concordant": rows[(control, layer)][
                    "agreement_report_label_concordant"
                ],
                "control_agreement_report_label_substituted": rows[(control, layer)][
                    "agreement_report_label_substituted"
                ],
            }
        out_rows.append(entry)

    baselines = ref["baselines"]
    summary = {
        "variant": args.variant,
        "query_scope": args.query_scope,
        "arm": args.arm,
        "controls": args.controls,
        "n_cases": int(patients.size),
        "n_patients": int(len(set(patients.tolist()))),
        "n_decisive": int(decisive.sum()),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "baseline_report_present": {
            "flip_rate": baselines["report_present"]["flip_rate"],
            "flip_rate_ci95": baselines["report_present"]["flip_rate_ci95"],
            "flip_rate_decisive": baselines["report_present"].get("flip_rate_decisive"),
            "agreement_report_label_concordant": baselines["report_present"][
                "agreement_report_label_concordant"
            ],
            "agreement_report_label_substituted": baselines["report_present"][
                "agreement_report_label_substituted"
            ],
        },
        "baseline_report_absent": {
            "flip_rate": baselines["report_absent"]["flip_rate"],
            "flip_rate_ci95": baselines["report_absent"]["flip_rate_ci95"],
            "flip_rate_decisive": baselines["report_absent"].get("flip_rate_decisive"),
            "agreement_report_label_concordant": baselines["report_absent"][
                "agreement_report_label_concordant"
            ],
            "agreement_report_label_substituted": baselines["report_absent"][
                "agreement_report_label_substituted"
            ],
        },
        "layers": out_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
