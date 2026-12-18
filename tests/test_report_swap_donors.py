"""Unit tests for the #265 report-donor assignment.

The property that matters: no case ever borrows a report from its OWN patient. A same-patient
MIMIC report describes the same anatomy, chronic findings and support devices, so a same-patient
swap would read as a null and be indistinguishable from real text dominance. That makes a silent
same-patient donation the one bug that would invert the experiment's conclusion while leaving every
count looking healthy.

MIMIC patients contribute between 1 and 80 cases each, so the block sizes here are deliberately
lopsided rather than uniform. No real report text: it is PHI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_report_swap_symmetry import assign_report_donors, subject_of  # noqa: E402

from modalens.schema import Pair  # noqa: E402


def _pairs(counts: dict[str, int]) -> list[Pair]:
    """One pair per case, with the subject encoded in the image path the way MIMIC does."""
    out = []
    for subject, n in counts.items():
        for k in range(n):
            out.append(Pair(
                case_id=f"{subject}_c{k}",
                report=f"report for {subject} case {k}",
                concordant_image_id=f"/files/p10/{subject}/s{k}/{subject}_{k}.jpg",
                discordant_image_id=f"/files/p10/{subject}/s{k}/{subject}_{k}b.jpg",
                swap_source="same_patient",
                question="Is there a pneumothorax?",
                answer="yes",
                discordant_answer="no",
            ))
    return out


def test_every_donor_is_a_different_patient_on_a_uniform_cohort():
    pairs = _pairs({f"p1000{i:03d}": 4 for i in range(10)})

    donors = assign_report_donors(pairs, seed=0)

    assert len(donors) == len(pairs)
    for i, pair in enumerate(pairs):
        donor = pairs[donors[pair.case_id]]
        assert subject_of(donor) != subject_of(pair), pair.case_id


def test_every_donor_is_a_different_patient_on_a_lopsided_cohort():
    """The realistic shape: one subject with 80 cases alongside many singletons. A rotation whose
    shift is smaller than the longest block would hand a case its own patient's report."""
    counts = {"p1000000": 80}
    counts.update({f"p200{i:04d}": 1 for i in range(100)})
    pairs = _pairs(counts)

    donors = assign_report_donors(pairs, seed=0)

    for pair in pairs:
        donor = pairs[donors[pair.case_id]]
        assert subject_of(donor) != subject_of(pair), pair.case_id


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 1234])
def test_the_disjointness_property_holds_across_seeds(seed):
    """The block shuffle is seeded, so the assignment differs by seed. The property must not."""
    counts = {"p1000000": 12, "p1000001": 7, "p1000002": 3, "p1000003": 1, "p1000004": 9}
    pairs = _pairs(counts)

    donors = assign_report_donors(pairs, seed=seed)

    for pair in pairs:
        donor = pairs[donors[pair.case_id]]
        assert subject_of(donor) != subject_of(pair), (seed, pair.case_id)


def test_a_majority_patient_is_rejected_rather_than_silently_mis_assigned():
    """If one subject holds more than half the cohort, no derangement by patient exists. Failing
    loudly beats emitting an assignment where some cases borrow from themselves."""
    pairs = _pairs({"p1000000": 11, "p1000001": 2})

    with pytest.raises(ValueError, match="more than half"):
        assign_report_donors(pairs, seed=0)


def test_a_two_patient_cohort_split_evenly_still_works():
    """The boundary case of the majority check: exactly half is allowed."""
    pairs = _pairs({"p1000000": 5, "p1000001": 5})

    donors = assign_report_donors(pairs, seed=0)

    for pair in pairs:
        assert subject_of(pairs[donors[pair.case_id]]) != subject_of(pair)


def test_every_case_receives_exactly_one_donor_and_donors_are_spread():
    """Not a strict permutation requirement, but a single report donated to the whole cohort would
    make the swapped-report column one constant text and destroy the manipulation's variety."""
    pairs = _pairs({f"p1000{i:03d}": 3 for i in range(8)})

    donors = assign_report_donors(pairs, seed=0)

    assert set(donors) == {p.case_id for p in pairs}
    distinct = len(set(donors.values()))
    assert distinct == len(pairs), "the rotation should be a bijection over cases"


def test_subject_is_read_from_the_image_path_not_the_case_id():
    """case_id in the real pair files is a dicom id, not a subject id, so grouping on it would
    give one singleton group per case and every 'donor' would trivially look disjoint."""
    synth_pat = "p" + f"{10_000_005}"
    synth_s1 = "s" + f"{50_000_022}"
    synth_s2 = "s" + f"{50_000_181}"
    pair = Pair(
        case_id="img_002554",
        report="r",
        concordant_image_id=f"/data/files/p10/{synth_pat}/{synth_s1}/687754ce.jpg",
        discordant_image_id=f"/data/files/p10/{synth_pat}/{synth_s2}/aaaa.jpg",
        swap_source="same_patient",
        question="q",
    )

    assert subject_of(pair) == synth_pat
