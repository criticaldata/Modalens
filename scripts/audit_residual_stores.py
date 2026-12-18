#!/usr/bin/env python3
"""Audit residual stores for the float16 overflow (#403 / #400). CPU only, no GPU needed.

Reports, per store, which layers carry non-finite values and what fraction of cases are
affected, so the blast radius is a measured table rather than an assumption. A store that
predates #403 is stored as float16 and may be corrupt; a store written after is bfloat16
and should be clean, which this also verifies rather than trusts.

The per-layer breakdown matters more than a single yes/no: a store whose corruption starts
at layer 50 of 62 is still usable for the layer-20 frozen probe, while one corrupt from
layer 28 of 34 has lost the entire top of the network. Those need different decisions, so
the audit reports the boundary rather than a verdict.

Usage:
    python3 scripts/audit_residual_stores.py STORE.npz [STORE2.npz ...] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def audit_store(path: str | Path) -> dict:
    """Per-layer non-finite audit of one store. Returns a JSON-ready record."""
    path = Path(path)
    data = np.load(path, allow_pickle=True)
    record: dict = {"store": str(path), "exists": True}

    if "all_layer_residual" not in data.files:
        record.update(has_residuals=False, verdict="no residuals in this store, nothing to audit")
        return record

    residual = data["all_layer_residual"]
    storage = str(data["residual_storage"].item()) if "residual_storage" in data.files else None
    record.update(
        has_residuals=True,
        shape=[int(x) for x in residual.shape],
        dtype=str(residual.dtype),
        residual_storage=storage or "(untagged, treat as legacy float16)",
    )

    if residual.dtype == np.uint16:
        # bfloat16 bit pattern: decode before asking about finiteness, since the raw uint16
        # is never non-finite by construction and would trivially "pass" an unconverted check
        from modalens.residual_dtype import decode_bf16

        values = decode_bf16(residual)
    else:
        values = np.asarray(residual, dtype=np.float32)

    n_cases, n_layers = values.shape[0], values.shape[1]
    per_layer = []
    for layer in range(n_layers):
        block = values[:, layer, :]
        affected = int((~np.isfinite(block)).any(axis=1).sum())
        if affected:
            per_layer.append({
                "layer": layer,
                "cases_affected": affected,
                "fraction_of_cases": round(affected / n_cases, 4),
            })

    bad_layers = [entry["layer"] for entry in per_layer]
    record.update(
        n_cases=n_cases,
        n_layers=n_layers,
        non_finite_layers=bad_layers,
        per_layer_detail=per_layer,
        first_bad_layer=(min(bad_layers) if bad_layers else None),
        clean=not bad_layers,
    )
    if bad_layers:
        record["verdict"] = (
            f"CORRUPT: layers {min(bad_layers)}-{max(bad_layers)} of {n_layers} carry "
            f"non-finite values. Any probe fit at or above layer {min(bad_layers)} is invalid. "
            f"Layers below {min(bad_layers)} are unaffected and remain usable."
        )
    else:
        record["verdict"] = f"CLEAN: all {n_layers} layers finite across {n_cases} cases."
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stores", nargs="+", help="one or more .npz residual stores")
    ap.add_argument("--json", default=None, help="write the full audit record here")
    args = ap.parse_args()

    records = []
    for store in args.stores:
        if not Path(store).is_file():
            records.append({"store": store, "exists": False, "verdict": "MISSING"})
            print(f"MISSING  {store}")
            continue
        record = audit_store(store)
        records.append(record)
        print(f"\n=== {Path(store).name} ===")
        print(f"  dtype={record.get('dtype')} storage={record.get('residual_storage')}")
        if record.get("has_residuals"):
            print(f"  shape={record.get('shape')}")
        print(f"  {record['verdict']}")
        for entry in record.get("per_layer_detail", [])[:5]:
            print(f"    layer {entry['layer']:>3}: {entry['cases_affected']} cases "
                  f"({entry['fraction_of_cases']:.2%})")
        if len(record.get("per_layer_detail", [])) > 5:
            print(f"    ... {len(record['per_layer_detail']) - 5} more affected layers")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(records, indent=2) + "\n")
        print(f"\nwrote {out}")

    if any(r.get("clean") is False for r in records):
        raise SystemExit(1)  # non-zero so this can gate a pipeline


if __name__ == "__main__":
    main()
