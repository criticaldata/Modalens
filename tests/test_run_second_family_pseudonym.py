"""Verify run_second_family pseudonymization and non-zero raw-MIMIC-ID guard."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_second_family", ROOT / "scripts" / "run_second_family.py"
)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_pseudonymize_id_masks_raw_mimic_identifiers():
    raw_pat = "p19999901"
    raw_study = "s59999901"
    raw_dicom = "0a1b2c3d-0a1b2c3d-0a1b2c3d-0a1b2c3d-0a1b2c3d"

    p_out = mod.pseudonymize_id(raw_pat, "p")
    s_out = mod.pseudonymize_id(raw_study, "s")
    d_out = mod.pseudonymize_id(raw_dicom, "img")

    assert p_out.startswith("p_") and raw_pat not in p_out
    assert s_out.startswith("s_") and raw_study not in s_out
    assert d_out.startswith("img_") and raw_dicom not in d_out
    assert p_out == mod.pseudonymize_id(raw_pat, "p")
    assert mod.pseudonymize_id("p_000005", "p") == "p_000005"


def test_assert_no_raw_mimic_ids_fails_nonzero_on_leak():
    for sample in (
        '{"patient": "p19999901"}',
        '{"study": "s59999901"}',
        '{"case_id": "0a1b2c3d-0a1b2c3d-0a1b2c3d-0a1b2c3d-0a1b2c3d"}',
    ):
        with pytest.raises(SystemExit):
            mod.assert_no_raw_mimic_ids(sample, context="unit_test")

    mod.assert_no_raw_mimic_ids('{"patient": "p_000005", "case_id": "img_002554"}')
