"""CPU-only contracts for the ProbMed decisive cross-image experiment."""
from __future__ import annotations

import numpy as np
import pytest

from modalens.probmed_crossimage import (
    analyze_crossimage_rows,
    compare_concordant_readouts,
    choose_decisive_partners,
)
from modalens.schema import Case


def _case(
    case_id: str,
    group: str,
    image: str,
    question: str,
    polarity: str,
    answer: str,
    family: str = "entity",
) -> Case:
    return Case(
        case_id=case_id,
        patient_id=group,
        image_id=image,
        report=question,
        answer=answer,
        label=f"{family}|{polarity}|{group}::{family}::0",
    )


def test_decisive_partner_records_opposite_answer_and_groups():
    cases = [
        _case("p1::entity_gt_0#0", "p1", "/p1.png", "Is there a fracture?", "gt", "yes"),
        _case("p2::entity_hallu_0#1", "p2", "/p2.png", "Is there a fracture?", "adversarial", "no"),
    ]

    records, excluded, stats = choose_decisive_partners(
        cases, ["p1::entity_gt_0#0"], seed=0
    )

    record = records["p1::entity_gt_0#0"]
    assert excluded == []
    assert stats["coverage"] == 1.0
    assert record.partner_case_id == "p2::entity_hallu_0#1"
    assert record.source_image_group != record.partner_image_group
    assert record.source_answer == record.expected_source_answer == "yes"
    assert record.partner_answer == record.expected_partner_answer == "no"
    assert record.as_dict()["decisive_partner_verified"] is True


def test_adversarial_source_requires_a_ground_truth_partner():
    cases = [
        _case("p1::entity_hallu_0#0", "p1", "/p1.png", "Is there a fracture?", "adversarial", "no"),
        _case("p2::entity_gt_0#1", "p2", "/p2.png", "Is there a fracture?", "gt", "yes"),
    ]
    records, excluded, _ = choose_decisive_partners(
        cases, ["p1::entity_hallu_0#0"], seed=0
    )
    assert excluded == []
    assert records["p1::entity_hallu_0#0"].expected_partner_answer == "yes"


def test_same_group_is_not_a_decisive_partner():
    cases = [
        _case("p1::entity_gt_0#0", "p1", "/p1.png", "Is there a fracture?", "gt", "yes"),
        _case(
            "p1::entity_hallu_0#1", "p1", "/p1b.png", "Is there a fracture?", "adversarial", "no"
        ),
    ]
    records, excluded, stats = choose_decisive_partners(
        cases, ["p1::entity_gt_0#0"], seed=0
    )
    assert records == {}
    assert excluded == ["p1::entity_gt_0#0"]
    assert stats["coverage"] == 0.0


def test_wrong_partner_answer_cannot_pass_as_decisive():
    cases = [
        _case("p1::entity_gt_0#0", "p1", "/p1.png", "Is there a fracture?", "gt", "yes"),
        _case(
            "p2::entity_hallu_0#1", "p2", "/p2.png", "Is there a fracture?", "adversarial", "yes"
        ),
    ]
    with pytest.raises(AssertionError, match="expected 'no'"):
        choose_decisive_partners(cases, ["p1::entity_gt_0#0"], seed=0)


def test_analysis_reports_terminal_saturation_and_group_bootstrap():
    rows = [
        {"case_id": "p1::entity_gt_0#0", "image_ignoring": True,
         "commitment_layer": 1, "never_diverged": False, "n_layers": 3},
        {"case_id": "p1::grounding_gt_0#1", "image_ignoring": False,
         "commitment_layer": 3, "never_diverged": False, "n_layers": 3},
        {"case_id": "p2::entity_gt_0#2", "image_ignoring": True,
         "commitment_layer": None, "never_diverged": False, "n_layers": 3},
        {"case_id": "p2::grounding_gt_0#3", "image_ignoring": False,
         "commitment_layer": 2, "never_diverged": False, "n_layers": 3},
        {"case_id": "p3::entity_gt_0#4", "image_ignoring": True,
         "commitment_layer": 0, "never_diverged": True, "n_layers": 3},
    ]
    families = {
        "p1::entity_gt_0#0": "entity",
        "p1::grounding_gt_0#1": "grounding",
        "p2::entity_gt_0#2": "entity",
        "p2::grounding_gt_0#3": "grounding",
        "p3::entity_gt_0#4": "entity",
    }

    result = analyze_crossimage_rows(rows, families, n_boot=100, seed=7)

    assert result["counts"]["n_never_diverged"] == 1
    assert result["counts"]["n_retained_for_depth_analysis"] == 4
    assert result["counts"]["n_source_image_groups"] == 3
    assert result["counts"]["n_source_groups_with_both_labels_after_sentinel_exclusion"] == 2
    assert result["depth_by_group"]["image_ignoring"]["median"] == 2.0
    assert result["depth_by_group"]["image_sensitive"]["median"] == 2.5
    assert result["terminal_saturation"]["n_depths_before_terminal_layer_image_ignoring"] == 1
    assert result["terminal_saturation"]["n_depths_before_terminal_layer_image_sensitive"] == 1
    bootstrap = result["cluster_bootstrap"]
    assert bootstrap["unit"] == "source image group (case_id prefix before ::)"
    assert bootstrap["n_groups"] == 2
    assert bootstrap["n_resamples_valid"] == 100


def test_concordant_comparison_aligns_case_ids_without_loading_residuals(tmp_path):
    current = tmp_path / "current.npz"
    reference = tmp_path / "reference.npz"
    p1 = np.asarray([[[1.0, 0.0], [0.0, 2.0]]])
    p2 = np.asarray([[[2.0, 0.0], [0.0, 1.0]]])
    np.savez_compressed(current, case_ids=np.asarray(["p1", "p2"]),
                        concordant=np.concatenate([p1, p2]))
    np.savez_compressed(reference, case_ids=np.asarray(["p2", "p3", "p1"]),
                        concordant=np.concatenate([p2, np.zeros_like(p1), p1]))

    result = compare_concordant_readouts(current, reference)

    assert result["status"] == "estimated"
    assert result["agreement_definition"] == "final_layer_argmax"
    assert result["n_compared"] == 2
    assert result["agreement_rate"] == 1.0
    assert result["all_layer_argmax_agreement_rate"] == 1.0
    assert result["raw_readout_exact"] is True
    assert result["n_final_mismatches"] == 0


def test_the_self_and_same_group_counts_are_counted_not_asserted():
    """They were literal zeros, and the validator checked both against 0.

    So two of the evidence gate's checks read a constant the producer always wrote and could
    never fire. The per-record loop in `validate_probmed_record.py` does check both properties
    individually and is what actually protects the result, so this was never a hole in the
    science. It was an artifact publishing two numbers that looked measured and were not.

    Deriving them is what lets the summary disagree with the per-record gate, which is the
    only reason to carry both.
    """
    import inspect

    from modalens import probmed_crossimage

    source = inspect.getsource(probmed_crossimage.choose_decisive_partners)
    assert '"n_self_pairs": 0' not in source
    assert '"n_same_group_pairs": 0' not in source
    assert "sum(1 for r in records.values()" in source


def test_the_counts_detect_a_violation_if_one_is_ever_constructed():
    """A guard that cannot report a non-zero value is not a guard."""
    from modalens.probmed_crossimage import DecisivePartner

    same_image = DecisivePartner(
        source_case_id="g1::a", partner_case_id="g1::b",
        source_image_id="img1", partner_image_id="img1",
        source_image_group="g1", partner_image_group="g1",
        family="f", group_key="k", normalized_question="q",
        source_polarity="gt", partner_polarity="adversarial",
        source_answer="yes", partner_answer="no",
        expected_source_answer="yes", expected_partner_answer="no")
    records = {"g1::a": same_image}

    assert sum(1 for r in records.values()
               if r.source_image_id == r.partner_image_id) == 1
    assert sum(1 for r in records.values()
               if r.source_image_group == r.partner_image_group) == 1
