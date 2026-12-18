"""The lane's image-ignoring rate belongs to a store, not to a literal (#459).

The corrected lane store and the legacy cache disagree by four cases, so a rate typed into a
driver is right for exactly one of them and silently wrong for the other the moment that driver
is repointed -- which is what #445 did. These derive both rates from the committed per-case
records so the numbers in the drivers stay tied to a run rather than to a memory of one.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results" / "omnimedvqa"
CORRECTED = RESULTS / "20260812T023401Z-omnimedvqa-per-modality-breakdown-231-seed0"
LEGACY = RESULTS / "20260804T025300Z-omnimedvqa-per-modality-breakdown-231-seed0"


def _rate(record: Path) -> tuple[float, int, int]:
    rows = json.loads((record / "metrics" / "per_case.json").read_text())
    ignoring = sum(1 for r in rows if r["image_ignoring"])
    return ignoring / len(rows), ignoring, len(rows)


def _stated(record: Path) -> float:
    summary = json.loads((record / "metrics" / "summary.json").read_text())
    return summary["pooled"]["readout_image_ignoring_rate"]


@pytest.mark.parametrize(
    ("record", "expected", "n_ignoring"),
    [(CORRECTED, 0.9321, 398), (LEGACY, 0.9227, 394)],
)
def test_each_record_states_the_rate_its_own_cases_produce(record, expected, n_ignoring):
    rate, ignoring, n = _rate(record)
    assert (ignoring, n) == (n_ignoring, 427)
    assert round(rate, 4) == expected
    assert _stated(record) == expected


def test_the_two_stores_really_do_disagree():
    """If these ever converge, the whole reason for #459 is gone and this should be revisited."""
    corrected, _, _ = _rate(CORRECTED)
    legacy, _, _ = _rate(LEGACY)
    assert corrected != legacy, "the two lane stores no longer differ; drop the per-store handling"
    assert abs(corrected - legacy) == pytest.approx(4 / 427, abs=1e-9)


def test_grounded_mining_uses_the_corrected_lane_fraction():
    """CACHED_GROUNDED sizes the arm's expected yield, so it has to track the store it names."""
    src = (Path(__file__).resolve().parents[1] / "scripts" / "omnimedvqa_grounded_mining.py").read_text()
    corrected, _, n = _rate(CORRECTED)
    assert f"CACHED_GROUNDED = {round(1 - corrected, 4)}" in src
    assert f"CACHED_N = {n}" in src


def test_the_corruption_driver_derives_the_rate_rather_than_pinning_it():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "omnimedvqa_corruption.py").read_text()
    assert "IMAGE_IGNORING = " not in src, "the pinned constant is back; derive it from the store"
    assert "_image_ignoring_rate(cache)" in src
    assert '"image_ignoring_rate"' in src, "the record must carry the rate the run measured"
