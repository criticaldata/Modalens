"""Response-bias floor under agreement-style metrics (#418).

The floor decides how much of a reported image-ignoring rate is real, so the arithmetic is
pinned against cases whose answer is known analytically rather than only against our own
measurements.
"""

from __future__ import annotations

import numpy as np
import pytest

from modalens.bias_floor import agreement_floor, bias_floor


@pytest.mark.parametrize(("share", "expected"), [
    ([0.5, 0.5], 0.5),           # balanced binary: two coin flips agree half the time
    ([0.25] * 4, 0.25),          # uniform 4-way MCQ
    ([1.0, 0.0], 1.0),           # a constant predictor always agrees with itself
    ([0.8, 0.2], 0.68),          # the skew that motivated the issue
])
def test_floor_matches_closed_form(share, expected):
    assert agreement_floor(np.array(share)) == pytest.approx(expected)


def test_floor_is_lowest_for_a_uniform_answer_distribution():
    """Any skew raises the floor, which is why skewed lanes inflate the raw rate."""
    uniform = agreement_floor(np.array([0.25] * 4))
    skewed = agreement_floor(np.array([0.7, 0.1, 0.1, 0.1]))
    assert skewed > uniform


def test_unnormalized_shares_are_normalized_not_rejected():
    assert agreement_floor(np.array([8.0, 2.0])) == pytest.approx(0.68)


def test_constant_predictor_has_no_excess_over_its_own_floor():
    """A model that always answers the same thing agrees with itself 100% of the time, and
    that must register as zero signal rather than a perfect grounding failure."""
    preds = np.zeros(200, dtype=int)
    result = bias_floor(observed_agreement=1.0, predictions=preds, labels=["yes", "no"])
    assert result.floor == pytest.approx(1.0)
    assert result.excess == pytest.approx(0.0)
    assert not result.above_floor


def test_measured_mimic_case_reproduces_the_reported_floor():
    """The #411 measurement: 80.7% yes gives a 0.689 floor under a 0.951 observed rate."""
    n = 3199
    yes = int(round(0.8074 * n))
    preds = np.array([0] * yes + [1] * (n - yes), dtype=int)
    result = bias_floor(observed_agreement=0.9512, predictions=preds, labels=["yes", "no"])
    assert result.floor == pytest.approx(0.689, abs=0.002)
    assert result.excess == pytest.approx(0.262, abs=0.003)
    # of the headroom above the floor, most but not all was used
    assert 0.7 < result.normalized_excess < 0.9


def test_equal_raw_rates_can_mean_different_things_across_lanes():
    """The reason raw rates are not comparable across lanes, stated as a test.

    A 4-way lane and a skewed binary lane both reporting 0.90 are not equivalent: the binary
    lane started from a far higher floor and therefore used much less of its headroom.
    """
    mcq = bias_floor(0.90, np.array([0, 1, 2, 3] * 50))            # uniform, floor 0.25
    binary = bias_floor(0.90, np.array([0] * 160 + [1] * 40))      # 80/20, floor 0.68
    assert mcq.observed == binary.observed
    assert mcq.normalized_excess > binary.normalized_excess


def test_two_branch_floor_is_cohens_chance_agreement():
    """With both branches supplied the floor stops assuming a shared marginal."""
    p = np.array([0.8, 0.2])
    q = np.array([0.5, 0.5])
    assert agreement_floor(p) == pytest.approx(0.68)          # sum p_i^2
    assert agreement_floor(p, q) == pytest.approx(0.5)        # sum p_i q_i
    # and it is symmetric, as a chance agreement must be
    assert agreement_floor(p, q) == pytest.approx(agreement_floor(q, p))


def test_mismatched_answer_spaces_are_refused():
    with pytest.raises(ValueError, match="answer spaces differ"):
        agreement_floor(np.array([0.5, 0.5]), np.array([0.25] * 4))


def test_bias_floor_uses_both_branches_when_given_them():
    con = np.array([0] * 80 + [1] * 20)
    dis = np.array([0] * 50 + [1] * 50)
    one = bias_floor(0.9, con, labels=["yes", "no"])
    two = bias_floor(0.9, con, labels=["yes", "no"], other_predictions=dis)
    assert one.floor == pytest.approx(0.68)
    assert two.floor == pytest.approx(0.5)
    assert two.excess > one.excess          # a lower floor leaves more measured excess


def test_question_swaps_are_refused_rather_than_silently_wrong():
    """PeterLi's ProbMed finding: the pooled null does not apply to a question swap."""
    preds = np.array([0, 1, 2, 3] * 25)
    with pytest.raises(ValueError, match="not 'question' swaps"):
        bias_floor(0.3113, preds, swap_kind="question")


def test_image_swaps_remain_the_default_and_still_work():
    preds = np.array([0] * 160 + [1] * 40)
    assert bias_floor(0.9, preds).floor == pytest.approx(0.68)
