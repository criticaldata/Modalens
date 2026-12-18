"""The #433 verify script's own verdict must match what it scanned.

The first version claimed "All stores read finite" and quoted an undecoded-read error factor
unconditionally, regardless of what was actually in the scan. Running it on a legacy-only
sample (no bf16 stores, all non-finite by the pre-existing #403 overflow) is what surfaced
both: the error-factor line had nothing to report, and the finite claim was flatly false.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "verify_residual_decode_433", ROOT / "scripts" / "verify_residual_decode_433.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _row(store, kind, finite, error_factor=None):
    row = {"store": store, "residual_storage": kind, "all_finite": finite}
    if kind == mod.STORAGE_KIND:
        row["error_factor_if_read_raw"] = error_factor
    return row


def test_a_legacy_only_scan_does_not_claim_a_bf16_error_factor():
    """The exact scan that caught the bug: 5 legacy stores, zero bf16, all non-finite."""
    rows = [_row(f"legacy{i}.npz", None, finite=False) for i in range(5)]
    summary = mod.build_summary(rows, bf16=0, legacy=5)
    assert "No bfloat16-as-uint16 stores were in this scan's scope." in summary["verdict"]
    assert "up to" not in summary["verdict"].split("scope.")[0]


def test_a_legacy_only_scan_does_not_claim_everything_is_finite():
    rows = [_row(f"legacy{i}.npz", None, finite=False) for i in range(5)]
    summary = mod.build_summary(rows, bf16=0, legacy=5)
    assert "All stores in this scan read finite" not in summary["verdict"]
    assert "pre-existing #403 overflow" in summary["verdict"]
    assert summary["legacy_non_finite_stores"] == [f"legacy{i}.npz" for i in range(5)]


def test_a_clean_bf16_scan_reports_the_error_factor_and_finiteness():
    rows = [_row("bf16a.npz", mod.STORAGE_KIND, finite=True, error_factor=219.8),
            _row("bf16b.npz", mod.STORAGE_KIND, finite=True, error_factor=12.3)]
    summary = mod.build_summary(rows, bf16=2, legacy=0)
    assert "up to 219.8x" in summary["verdict"]
    assert "All stores in this scan read finite." in summary["verdict"]
    assert summary["worst_error_factor_if_read_raw"] == 219.8


def test_a_non_finite_bf16_store_is_flagged_as_a_real_regression_not_the_known_legacy_one():
    """A decoded bf16 store going non-finite would be a #433 bug, not the #403 legacy overflow,
    and the verdict must not launder it into the familiar, already-explained finding."""
    rows = [_row("bf16_broken.npz", mod.STORAGE_KIND, finite=False, error_factor=1.0)]
    summary = mod.build_summary(rows, bf16=1, legacy=0)
    assert "real #433 regression" in summary["verdict"]
    assert "pre-existing #403" not in summary["verdict"]


def test_mixed_scan_reports_only_the_legacy_stores_as_non_finite():
    rows = [_row("clean_bf16.npz", mod.STORAGE_KIND, finite=True, error_factor=5.0),
            _row("legacy_inf.npz", None, finite=False)]
    summary = mod.build_summary(rows, bf16=1, legacy=1)
    assert summary["legacy_non_finite_stores"] == ["legacy_inf.npz"]
    assert "up to 5.0x" in summary["verdict"]
