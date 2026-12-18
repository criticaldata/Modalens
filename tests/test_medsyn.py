"""MEDSYN adapter unit tests.

The mapping and pairing are pure functions with no data dependency, so they are tested on
hand-built records/cases (the raw file reader is blocked on the unreleased dataset; its DoD is
the real-manifest smoke in tests/test_dataset_smoke.py).
"""

from __future__ import annotations

from modalens.datasets.medsyn import SPEC, _cases_from_records, build_pairs_for_medsyn


def _record(case_id, images, answer="A"):
    return {
        "case_id": case_id,
        "report": f"presentation for {case_id}",
        "question": "Most likely diagnosis?\nA) w\nB) x\nC) y\nD) z",
        "answer": answer,
        "images": [{"image_id": iid, "ce_type": ce} for iid, ce in images],
    }


def test_answer_space_is_the_fdx_four_option_mcq():
    """#114: FDx is a 4-option MCQ; DDx free text is not a closed single-token readout."""
    assert SPEC.answer_space == ["A", "B", "C", "D"]


def test_cases_from_records_explodes_one_case_per_image():
    cases = _cases_from_records([_record("c1", [("/ct.png", "CT"), ("/mri.png", "MRI")])])
    assert [c.case_id for c in cases] == ["c1#0", "c1#1"]          # unique per image
    assert {c.patient_id for c in cases} == {"c1"}                 # images grouped by case
    assert [c.label for c in cases] == ["CT", "MRI"]               # modality kept for swapping
    assert {c.question for c in cases} == {"Most likely diagnosis?\nA) w\nB) x\nC) y\nD) z"}
    assert {c.answer for c in cases} == {"A"}                      # case-level FDx shared


def test_cases_from_records_rejects_a_case_with_no_images():
    import pytest

    with pytest.raises(ValueError):
        _cases_from_records([{"case_id": "c1", "report": "r", "question": "q", "answer": "A",
                              "images": []}])


def test_pairs_are_same_modality_and_cross_case_never_within_case():
    # c1 has two CTs; c2 has a CT and an MRI. c1's CT must swap with c2's CT (cross-case,
    # same modality), never c1's own second CT (within-case = no-op), never an MRI.
    cases = _cases_from_records([
        _record("c1", [("/c1_ct_a.png", "CT"), ("/c1_ct_b.png", "CT")]),
        _record("c2", [("/c2_ct.png", "CT"), ("/c2_mri.png", "MRI")]),
    ])
    pairs, report = build_pairs_for_medsyn(cases, seed=0)
    by_case = {p.case_id: p for p in pairs}

    swap = by_case["c1#0"]  # c1's first CT
    assert swap.swap_source == "cross_case_same_modality"
    assert swap.discordant_image_id == "/c2_ct.png"               # the only cross-case CT
    assert swap.concordant_image_id == "/c1_ct_a.png"
    assert swap.discordant_image_id not in {"/c1_ct_b.png", "/c2_mri.png"}  # not within-case, not cross-modality
    # the lone MRI (c2#1) has no cross-case MRI partner -> skipped, not paired across modality
    assert "c2#1" in report.skipped_case_ids


def test_no_same_modality_partner_is_skipped_not_randomly_paired():
    # every image is a unique modality within a single case: no valid discordant swap exists.
    cases = _cases_from_records([_record("c1", [("/ct.png", "CT"), ("/mri.png", "MRI")])])
    pairs, report = build_pairs_for_medsyn(cases, seed=0)  # allow_random_fallback=False by default
    assert pairs == []
    assert set(report.skipped_case_ids) == {"c1#0", "c1#1"}


def test_random_fallback_is_opt_in_and_labeled():
    cases = _cases_from_records([_record("c1", [("/ct.png", "CT"), ("/mri.png", "MRI")])])
    pairs, _ = build_pairs_for_medsyn(cases, seed=0, allow_random_fallback=True)
    # with fallback on, the modality-orphans pair randomly, recorded as such so the primary
    # analysis can exclude it (same contract as pairing.build_pairs random swaps)
    assert {p.swap_source for p in pairs} == {"random"}
    assert all(p.discordant_image_id != p.concordant_image_id for p in pairs)
