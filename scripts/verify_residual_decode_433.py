#!/usr/bin/env python3
"""Prove the decode is right on the real stores, not just on fixtures (#433).

A synthetic round trip shows the codec is self-consistent. It cannot show that the decoded
values are the ones the rest of the project has been computing with. This reads residual stores
on project storage and, for the bf16 ones, reports what a raw read would have produced
alongside what the decode produces, so the size of the averted error is on record rather than
asserted.

The check that matters is the reference-layer norm: #408's committed artifact recorded a layer
20 median residual norm of 12373.3 for the MIMIC train store, computed through the decode path.
If this script reproduces that number, the decode agrees with what the project already
published; if it reproduced the raw value instead, every direct call site would have been
silently wrong by that factor.

CPU only: it reads stores, it does not run a model.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.residual_dtype import STORAGE_KIND


def build_summary(rows: list[dict], bf16: int, legacy: int) -> dict:
    """Build the verdict from the rows actually scanned, never from what is usually true.

    A legacy float16 store overflowing is the known, already-recorded #403 limitation on
    stores nobody has re-cached, not a #433 finding, and a scan with zero bf16 stores in scope
    has no "up to Nx" number to report. The first version of this verdict said "all stores read
    finite" and quoted an error factor unconditionally, which is exactly the artifact-versus-
    claim gap this project has blocked three PRs for -- caught here by running it on a
    legacy-only sample before shipping, not by inspection.
    """
    affected = [r for r in rows if r["residual_storage"] == STORAGE_KIND]
    worst = max((r["error_factor_if_read_raw"] for r in affected), default=None)
    non_finite = [r["store"] for r in rows if not r["all_finite"]]
    non_finite_bf16 = [r["store"] for r in rows
                       if not r["all_finite"] and r["residual_storage"] == STORAGE_KIND]

    if not affected:
        bf16_line = "No bfloat16-as-uint16 stores were in this scan's scope."
    else:
        bf16_line = (f"On the {len(affected)} bf16 store(s) scanned, an undecoded read "
                    f"overstates the residual norm by up to {worst}x, which is the error "
                    "every one of the 29 direct call sites would have made the moment it was "
                    "pointed at a corrected store.")
    if non_finite_bf16:
        finite_line = (f"NEW non-finite values found in decoded bf16 stores, a real #433 "
                       f"regression: {non_finite_bf16}.")
    elif non_finite:
        finite_line = (f"{len(non_finite)} legacy float16 store(s) are non-finite "
                       f"({non_finite}), the pre-existing #403 overflow on stores that have "
                       "not been re-cached; this is unrelated to the #433 decode and expected.")
    else:
        finite_line = "All stores in this scan read finite."

    return {
        "task": "#433 decode verification on the real residual stores",
        "n_stores": len(rows),
        "n_bf16_encoded": bf16,
        "n_legacy": legacy,
        "worst_error_factor_if_read_raw": worst,
        "legacy_non_finite_stores": [r for r in non_finite if r not in non_finite_bf16],
        "cross_check": (
            "#408's committed artifact records a layer 20 median residual norm of 12373.3 for "
            "mimic_train_atelectasis_resid_bf16, computed through the decode path. Reproducing "
            "it here is what shows the decode agrees with the numbers already published."),
        "stores": rows,
        "verdict": (
            f"{bf16} of {len(rows)} stores in this scan are bfloat16-as-uint16 and need the "
            f"decode; the other {legacy} are legacy float16 where a raw read is correct. "
            f"{bf16_line} {finite_line}"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores", required=True, help="glob for .npz residual stores")
    ap.add_argument("--reference-layer", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows, bf16, legacy = [], 0, 0
    for path in sorted(glob.glob(args.stores)):
        data = np.load(path, allow_pickle=True)
        if "all_layer_residual" not in data:
            continue
        kind = str(data["residual_storage"].item()) if "residual_storage" in data else None
        raw = data["all_layer_residual"]
        store = ReadoutStore.load(path)
        dec = store.all_layer_residual
        layer = min(args.reference_layer, dec.shape[1] - 1)
        row = {
            "store": Path(path).name,
            "residual_storage": kind,
            "on_disk_dtype": str(raw.dtype),
            "in_memory_dtype": str(dec.dtype),
            "shape": list(dec.shape),
            "all_finite": bool(np.isfinite(dec).all()),
            "reference_layer": layer,
            "decoded_median_norm": round(
                float(np.median(np.linalg.norm(dec[:, layer, :], axis=-1))), 1),
        }
        if kind == STORAGE_KIND:
            bf16 += 1
            raw_norm = float(np.median(np.linalg.norm(
                raw[:, layer, :].astype(np.float32), axis=-1)))
            row["raw_read_median_norm_if_undecoded"] = round(raw_norm, 1)
            row["error_factor_if_read_raw"] = round(
                raw_norm / max(row["decoded_median_norm"], 1e-9), 1)
        else:
            legacy += 1
        rows.append(row)
        print(f"  {row['store']}: {row['in_memory_dtype']} "
              f"norm@{layer}={row['decoded_median_norm']}", flush=True)

    summary = build_summary(rows, bf16, legacy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + summary["verdict"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
