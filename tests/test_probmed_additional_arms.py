"""CPU-only contracts for the newly completed ProbMed control-matrix arms."""
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_probmed_open_ended import (  # noqa: E402
    parse_explicit_polarity,
    slice_rows,
    summarize_records,
)
from summarize_probmed_condition_accuracy import score_rows  # noqa: E402


def test_open_ended_polarity_parser_requires_a_leading_token():
    assert parse_explicit_polarity("Yes, the finding is present.") == "yes"
    assert parse_explicit_polarity("  no.") == "no"
    assert parse_explicit_polarity("The answer is yes.") is None
    assert parse_explicit_polarity("yesterday") is None


def test_open_ended_slices_are_disjoint_and_cover_the_rows():
    rows = [{"pair_key": f"p{i}"} for i in range(11)]
    left, left_label = slice_rows(rows, "0of2")
    right, right_label = slice_rows(rows, "1of2")
    assert (left_label, right_label) == ("0of2", "1of2")
    assert {row["pair_key"] for row in left}.isdisjoint(
        row["pair_key"] for row in right
    )
    assert left + right == rows


def test_open_ended_summary_keeps_pair_metrics_and_unscorable_rows_separate():
    records = [
        {
            "image_group": "img-a",
            "family": "entity",
            "gt_polarity": "yes",
            "adversarial_polarity": "no",
            "gt_correct": 1.0,
            "adversarial_yes": 0.0,
            "polarity_flip": 1.0,
            "identical": 0.0,
            "jaccard": 0.2,
        },
        {
            "image_group": "img-b",
            "family": "grounding",
            "gt_polarity": "yes",
            "adversarial_polarity": None,
            "gt_correct": 1.0,
            "adversarial_yes": None,
            "polarity_flip": None,
            "identical": 1.0,
            "jaccard": 1.0,
        },
    ]
    summary = summarize_records(records, seed=0, n_boot=100)
    assert summary["n_pairs"] == 2
    assert summary["n_pair_polarity_parsed"] == 1
    assert summary["unscorable_pair_rate"] == 0.5
    assert summary["pair_polarity_flip"]["estimate"] == 1.0


def test_condition_accuracy_scores_question_side_not_image_swap():
    rows = [
        {
            "image_group": "img-a",
            "family": "entity",
            "gt_raw": "yes",
            "adversarial_raw": "no",
            "gt_correct": 1.0,
            "adversarial_yes": 0.0,
            "question_side_flip": 1.0,
        },
        {
            "image_group": "img-b",
            "family": "entity",
            "gt_raw": "yes",
            "adversarial_raw": "yes",
            "gt_correct": 1.0,
            "adversarial_yes": 1.0,
            "question_side_flip": 0.0,
        },
    ]
    summary = score_rows(rows, seed=0, n_boot=100)
    assert summary["n_pairs"] == 2
    assert summary["n_gt_answered_yes"] == 2
    assert summary["n_adversarial_answered_yes"] == 1
    assert summary["false_premise_acceptance"]["estimate"] == 0.5
    assert summary["question_side_flip_rate"]["estimate"] == 0.5
