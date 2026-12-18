"""CPU-only contracts for the ProbMed control-matrix estimand boundary."""
from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "probmed_control_matrix", ROOT / "scripts" / "probmed_control_matrix.py")
matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(matrix)


def test_shared_image_swap_is_visible_but_not_counted_as_a_ten_arm_control():
    row = matrix.shared_image_swap_row({
        "n_cases": 2634,
        "final_answer_flip_rate": 0.3986,
        "image_ignoring_rate": 0.6014,
        "n_image_ignoring": 1584,
        "median_commitment_layer_ignoring": 62.0,
        "median_commitment_layer_grounded": 62.0,
    })
    assert row["row"].endswith("(lane-specific)")
    assert "flip 0.399" in row["value"]
    assert "1584/2634" in row["value"]
    assert "not counted in the ten-arm coverage total" in row["note"]
    assert "median-separation confirmation" in row["note"]


def test_shared_image_swap_row_fails_closed_on_incomplete_summary():
    assert matrix.shared_image_swap_row(None) is None
    assert matrix.shared_image_swap_row({"n_cases": 2634}) is None
    assert matrix.shared_image_swap_row({
        "n_cases": 0,
        "final_answer_flip_rate": 0.4,
        "image_ignoring_rate": 0.6,
        "n_image_ignoring": 1,
        "median_commitment_layer_ignoring": 62,
        "median_commitment_layer_grounded": 62,
    }) is None
