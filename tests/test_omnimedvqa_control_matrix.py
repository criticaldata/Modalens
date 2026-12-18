"""CPU-only contracts for the OmniMedVQA control-matrix assembler (#275).

The 2026-08-04 table was built by glob-latest and kept quoting superseded records. These pin
the two things that stop that from recurring: an arm resolves to its CURRENT record through the
supersession chain even when the replacement carries a different name, and chance is derived
from the committed option-count histogram rather than typed. Shape tests only (CONTRIBUTING
section 3); the table itself is a committed record.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "omnimedvqa_control_matrix", ROOT / "scripts" / "omnimedvqa_control_matrix.py")
matrix = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = matrix
SPEC.loader.exec_module(matrix)


def _records(*pairs):
    return [{"dir": ROOT / "results" / "omnimedvqa" / run_id, "dataset": "omnimedvqa",
             "run_id": run_id, "record": record} for run_id, record in pairs]


def _resolve(records, pattern):
    return matrix.resolve_arm(records, matrix.index.resolve_supersession(records), pattern)


def test_an_arm_resolves_to_its_current_record_through_a_rename():
    """The #294 modality-ablation record is superseded by the #477 blank-image record, whose
    run ID does not contain the arm's name; glob-latest never finds it."""
    records = _records(
        ("20260804T205352Z-omnimedvqa-modality-ablation-294", {}),
        ("20260812T024518Z-omnimedvqa-modality-ablation-294",
         {"supersedes": "20260804T205352Z-omnimedvqa-modality-ablation-294"}),
        ("20260905T005649Z-omnimed-blank-b38c06f-seed0",
         {"supersedes": "20260812T024518Z-omnimedvqa-modality-ablation-294"}),
    )
    current = _resolve(records, "*omnimedvqa-modality-ablation-*")
    assert current["run_id"] == "20260905T005649Z-omnimed-blank-b38c06f-seed0"


def test_two_live_records_for_one_arm_is_refused_not_picked_between():
    records = _records(("20260804T000000Z-omnimedvqa-corruption-300", {}),
                       ("20260812T000000Z-omnimedvqa-corruption-300", {}))
    with pytest.raises(SystemExit, match="2 current records"):
        _resolve(records, "*omnimedvqa-corruption-*")


def test_a_missing_arm_is_an_error_not_a_pending_row():
    records = _records(("20260804T000000Z-omnimedvqa-corruption-300", {}))
    with pytest.raises(SystemExit, match="no committed record"):
        _resolve(records, "*omnimedvqa-abstention-*")


def test_pooled_chance_comes_from_the_committed_option_counts():
    """The schema flattens metrics, so the #332 record commits `option_counts.2`; the pooled
    1/k must agree with the 0.478 the lane's #432 caveats quote."""
    record = {"run_id": "x", "metrics": {"option_counts.2": 390, "option_counts.4": 37}}
    counts = matrix.option_counts(record)
    assert counts == {2: 390, 4: 37}
    assert round(matrix.pooled_chance(counts), 3) == 0.478
    with pytest.raises(SystemExit, match="option_counts"):
        matrix.option_counts({"run_id": "y", "metrics": {"n": 427}})


def test_chance_adjustment_is_the_lane_convention():
    """The arm records commit accuracy_above_chance = (0.5761 - 0.25) / 0.75 = 0.4348."""
    assert round(matrix.adjusted(0.5761, 0.25), 4) == 0.4348
    assert matrix.adjusted(0.478, 0.478) == 0.0
    assert matrix.adjusted(1.0, 0.478) == 1.0
