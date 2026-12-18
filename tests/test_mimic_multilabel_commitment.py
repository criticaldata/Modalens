"""Pure-Python logic for the #412 multi-label commitment driver.

The GPU run only produces per-layer finding-mention vectors; everything downstream of that
(trajectory construction, the AUROC comparison, the correlation) is ordinary Python and is
tested here so the GPU run is not the first thing to exercise it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mimic_multilabel_commitment_412", ROOT / "scripts" / "mimic_multilabel_commitment_412.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _layers(mentions_at_layers: set[int], n_layers: int, finding: str = "edema") -> list[dict]:
    """One finding's mention flag at every layer; 1 if the layer index is in the set."""
    return [{finding: int(layer in mentions_at_layers)} for layer in range(n_layers)]


def test_multilabel_trajectory_never_diverged_when_both_conditions_agree_everywhere():
    con = _layers(set(range(10)), 10)          # mentions "edema" from layer 0 onward
    dis = _layers(set(range(10)), 10)          # identical: never disagrees
    traj = mod.multilabel_trajectory("c0", "edema", con, dis)
    assert traj.never_diverged
    assert traj.image_ignoring is True
    assert traj.commitment_layer == 0


def test_multilabel_trajectory_reconverges_when_disagreement_settles_before_the_end():
    con = _layers(set(), 10)                    # never mentions edema
    dis = _layers({3, 4, 5}, 10)                 # mentions it only mid-network, then stops
    traj = mod.multilabel_trajectory("c1", "edema", con, dis)
    # disagreement at layers 3,4,5 only; layer 6 onward both say "no" again
    assert not traj.never_diverged
    assert traj.commitment_layer == 6
    assert traj.image_ignoring is True           # final layers agree, so the real answer didn't flip


def test_multilabel_trajectory_still_apart_when_disagreement_never_resolves():
    con = _layers(set(), 10)
    dis = _layers({7, 8, 9}, 10)                  # disagreement persists to the final layer
    traj = mod.multilabel_trajectory("c2", "edema", con, dis)
    assert traj.commitment_layer is None
    assert traj.image_ignoring is False           # final layers disagree: a real flip


def test_predictive_score_excludes_the_final_layer():
    """The regression this test locks down: the final layer's disagreement IS the "flipped"
    label predictive_score's caller grades against (score_case's own assertion guarantees
    the final layer equals the real generation), so averaging it in would let the predictor
    see its own answer. Flipping only the last layer must not move the score at all."""
    con = _layers(set(range(5)), 10)             # mentions edema at layers 0-4
    dis_no_final_flip = _layers(set(range(5)), 10)
    dis_final_flip = _layers(set(range(5)) | {9}, 10)   # same, plus a final-layer disagreement

    traj_a = mod.multilabel_trajectory("a", "edema", con, dis_no_final_flip)
    traj_b = mod.multilabel_trajectory("b", "edema", con, dis_final_flip)

    assert mod.predictive_score(traj_a) == pytest.approx(mod.predictive_score(traj_b)), (
        "a final-layer-only disagreement changed the predictive score; it must be excluded")
    assert traj_a.divergence[-1] != traj_b.divergence[-1], "the two trajectories must actually differ at the final layer for this test to mean anything"


def test_partition_commitment_reused_unchanged_for_multilabel_trajectories():
    """The whole point of reusing commitment_layer/partition_commitment: same sentinel
    handling the binary framing gets, verified end to end here rather than assumed."""
    from modalens.trajectory import partition_commitment

    never = mod.multilabel_trajectory("a", "edema", _layers(set(), 5), _layers(set(), 5))
    apart = mod.multilabel_trajectory("b", "edema", _layers(set(), 5), _layers({4}, 5))
    part = partition_commitment([never, apart])
    assert "a" in [c.split("::")[0] for c in part.never_diverged]
    assert 0 not in list(part.layers), "the never-diverged sentinel must not pollute the median"


def test_auroc_of_a_perfect_predictor_is_one():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert mod._auroc(y, scores) == pytest.approx(1.0)


def test_auroc_of_an_inverted_predictor_is_zero():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert mod._auroc(y, scores) == pytest.approx(0.0)


def test_auroc_handles_ties_via_average_rank():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    assert mod._auroc(y, scores) == pytest.approx(0.5)


def test_auroc_degenerate_single_class_is_the_documented_half():
    assert mod._auroc(np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9])) == 0.5
    assert mod._auroc(np.array([0, 0, 0]), np.array([0.1, 0.5, 0.9])) == 0.5


def test_paired_bootstrap_diff_is_positive_when_a_is_a_strictly_better_predictor():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    good = y + rng.normal(0, 0.05, n)             # tightly tracks y
    bad = rng.normal(0, 1, n)                      # unrelated to y
    point, lo, hi = mod.paired_bootstrap_auroc_diff(y, good, bad, seed=0, n_boot=500)
    assert point > 0.3
    assert lo > 0, "a clearly better predictor should give a CI excluding zero"


def test_paired_bootstrap_diff_is_antisymmetric_in_the_two_scores():
    """Swapping which score is 'a' and which is 'b' must exactly negate the point estimate
    and the interval. A statistical "must straddle zero" check on two noisy, merely
    same-distribution predictors is a coin-flip test (a 95% CI misses the true value about
    5% of the time by design), so this checks the one thing that is true by construction
    instead of true only on average."""
    rng = np.random.default_rng(1)
    n = 200
    y = rng.integers(0, 2, n)
    a = y + rng.normal(0, 0.3, n)
    b = y + rng.normal(0, 0.3, n)
    point_ab, lo_ab, hi_ab = mod.paired_bootstrap_auroc_diff(y, a, b, seed=0, n_boot=500)
    point_ba, lo_ba, hi_ba = mod.paired_bootstrap_auroc_diff(y, b, a, seed=0, n_boot=500)
    assert point_ab == pytest.approx(-point_ba)
    assert lo_ab == pytest.approx(-hi_ba)
    assert hi_ab == pytest.approx(-lo_ba)


def test_sample_pairs_is_deterministic_given_a_seed():
    pairs = list(range(100))
    a = mod.sample_pairs(pairs, 20, seed=0)
    b = mod.sample_pairs(pairs, 20, seed=0)
    c = mod.sample_pairs(pairs, 20, seed=1)
    assert a == b
    assert a != c
    assert len(a) == 20


def test_sample_pairs_returns_everything_when_n_exceeds_the_pool():
    pairs = list(range(10))
    assert mod.sample_pairs(pairs, 600, seed=0) == pairs


def test_all_findings_matches_the_pre_registered_lexicon_verbatim():
    """The whole point of importing FINDING_TERMS rather than redefining it: the two
    experiments being compared must score against the identical rule, or the comparison is
    not measuring what it claims to."""
    from run_open_ended_grounding import FINDING_TERMS

    assert mod.ALL_FINDINGS == tuple(FINDING_TERMS)
    assert len(mod.ALL_FINDINGS) == 14


# ---------------------------------------------------------------------------------------
# The trailing-layer leakage sweep (@duckyquang, #440).
#
# Excluding exactly one trailing layer removes the identity but leaves the NEAR-identities:
# the logit-lens projection converges on the final decode several layers early, so layers
# n-2, n-3 are near-copies of the very text the flip label is read from. These tests pin
# that predictive_score's exclusion parameter actually reaches those layers, and that a
# score built ONLY from leakage collapses under the sweep while a genuine trajectory signal
# does not. Without the second pair of tests, the sweep could report reassuring numbers
# while measuring nothing.
# ---------------------------------------------------------------------------------------

def _traj(div: list[int], case_id: str = "x"):
    """A CaseTrajectory carrying an explicit 0/1 divergence vector."""
    con = [{"edema": 0} for _ in div]
    dis = [{"edema": int(v)} for v in div]
    return mod.multilabel_trajectory(case_id, "edema", con, dis)


def test_exclusion_of_one_is_the_default_and_matches_the_headline_definition():
    t = _traj([0, 0, 1, 1, 1, 0, 1, 1, 1, 1])
    assert mod.predictive_score(t) == pytest.approx(mod.predictive_score(t, exclude_trailing=1))
    assert mod.predictive_score(t, exclude_trailing=1) == pytest.approx(np.mean(t.divergence[:9]))


def test_deeper_exclusions_actually_drop_the_near_identity_layers():
    """A trajectory that disagrees ONLY in its last three layers. Excluding one still sees
    two of them; excluding five must see none. If exclude_trailing did not reach past the
    final layer this would stay non-zero and the sweep would be decorative."""
    t = _traj([0] * 7 + [1, 1, 1])
    assert mod.predictive_score(t, exclude_trailing=1) > 0, "layers 7,8 are still in"
    assert mod.predictive_score(t, exclude_trailing=3) == pytest.approx(0.0)
    assert mod.predictive_score(t, exclude_trailing=5) == pytest.approx(0.0)


def test_exclusion_deeper_than_the_trajectory_raises_rather_than_averaging_nothing():
    """np.mean of an empty slice is nan and would poison an AUROC silently, so this must not
    return one. It must not silently return the FULL-trajectory mean either, which is what it
    used to do: that restores the final layer the function exists to exclude, so the most
    conservative cell in the sweep would have become the least conservative one and reported
    itself as a deeper exclusion holding up. Failing loudly is the only option that is wrong
    in neither direction. Raised by @duckyquang on #440."""
    t = _traj([1, 0, 1])
    with pytest.raises(ValueError, match="at least one non-final layer"):
        mod.predictive_score(t, exclude_trailing=10)

    # And specifically NOT the old behaviour, which this test used to assert.
    with pytest.raises(ValueError):
        mod.predictive_score(t, exclude_trailing=3)
    assert mod.predictive_score(t, exclude_trailing=2) == pytest.approx(1.0)


def test_a_pure_leakage_score_collapses_to_chance_under_the_sweep():
    """Construct the failure mode being guarded against: the ONLY signal about the flip sits
    in the last three layers, exactly where the readout is already a copy of the answer.
    Excluding one trailing layer leaves an almost-perfect AUROC; excluding five must destroy
    it. A sweep that cannot show this collapse cannot certify anything."""
    n = 20
    flipped = [_traj([0] * 17 + [1, 1, 1], f"p{i}") for i in range(n)]
    not_flipped = [_traj([0] * 20, f"n{i}") for i in range(n)]
    y = np.array([1] * n + [0] * n)

    shallow = np.array([mod.predictive_score(t, exclude_trailing=1)
                        for t in flipped + not_flipped])
    deep = np.array([mod.predictive_score(t, exclude_trailing=5)
                     for t in flipped + not_flipped])

    assert mod._auroc(y, shallow) == pytest.approx(1.0), "leakage should look perfect at k=1"
    assert mod._auroc(y, deep) == pytest.approx(0.5), "and must collapse to chance at k=5"


def test_a_genuine_early_trajectory_signal_survives_the_sweep():
    """The contrast case, so the previous test is not just "deeper exclusion lowers AUROC".
    Here the signal lives in the EARLY layers, which no exclusion touches, and the AUROC
    must stay perfect all the way out to the deepest exclusion in the sweep."""
    n = 20
    flipped = [_traj([1] * 8 + [0] * 12, f"p{i}") for i in range(n)]
    not_flipped = [_traj([0] * 20, f"n{i}") for i in range(n)]
    y = np.array([1] * n + [0] * n)

    for k in mod.LEAKAGE_SWEEP_EXCLUSIONS:
        scores = np.array([mod.predictive_score(t, exclude_trailing=k)
                           for t in flipped + not_flipped])
        assert mod._auroc(y, scores) == pytest.approx(1.0), (
            f"an early-layer signal must survive excluding {k} trailing layers")


def test_the_sweep_covers_the_exclusions_duckyquang_asked_for():
    assert mod.LEAKAGE_SWEEP_EXCLUSIONS == (1, 3, 5, 10)


def _sweep_inputs(flip_div: list[int], noflip_div: list[int], n: int = 20):
    flipped = [_traj(flip_div, f"p{i}") for i in range(n)]
    not_flipped = [_traj(noflip_div, f"n{i}") for i in range(n)]
    y = np.array([1] * n + [0] * n)
    trajs = flipped + not_flipped
    # a binary comparator that is genuinely uninformative, as the real one turned out to be
    binary = np.full(len(trajs), 0.5)
    return y, trajs, binary


def test_leakage_sweep_reports_the_collapse_when_the_signal_is_only_in_the_tail():
    y, trajs, binary = _sweep_inputs([0] * 17 + [1, 1, 1], [0] * 20)
    sweep = mod.leakage_sweep_for(y, trajs, binary, seed=0)

    assert set(sweep) == {f"exclude_trailing_{k}" for k in mod.LEAKAGE_SWEEP_EXCLUSIONS}
    assert sweep["exclude_trailing_1"]["auroc_multilabel"] == pytest.approx(1.0)
    assert sweep["exclude_trailing_5"]["auroc_multilabel"] == pytest.approx(0.5)
    assert sweep["exclude_trailing_1"]["wins"] is True
    assert sweep["exclude_trailing_5"]["wins"] is False


def test_leakage_sweep_reports_survival_when_the_signal_is_early():
    y, trajs, binary = _sweep_inputs([1] * 8 + [0] * 12, [0] * 20)
    sweep = mod.leakage_sweep_for(y, trajs, binary, seed=0)
    for k in mod.LEAKAGE_SWEEP_EXCLUSIONS:
        cell = sweep[f"exclude_trailing_{k}"]
        assert cell["auroc_multilabel"] == pytest.approx(1.0)
        assert cell["wins"] is True


def test_summarize_leakage_sweep_flags_a_collapse_as_not_holding():
    y, trajs, binary = _sweep_inputs([0] * 17 + [1, 1, 1], [0] * 20)
    per_finding = {"edema": {"leakage_sweep": mod.leakage_sweep_for(y, trajs, binary, seed=0)}}
    summary, holds = mod.summarize_leakage_sweep(per_finding)
    assert holds is False, "a 1.0 -> 0.5 collapse must not be reported as a surviving signal"
    assert summary["exclude_trailing_1"]["median_auroc_multilabel"] == pytest.approx(1.0)
    assert summary["exclude_trailing_10"]["median_auroc_multilabel"] == pytest.approx(0.5)


def test_summarize_leakage_sweep_flags_a_surviving_signal_as_holding():
    y, trajs, binary = _sweep_inputs([1] * 8 + [0] * 12, [0] * 20)
    per_finding = {"edema": {"leakage_sweep": mod.leakage_sweep_for(y, trajs, binary, seed=0)}}
    _, holds = mod.summarize_leakage_sweep(per_finding)
    assert holds is True


def test_summarize_leakage_sweep_tolerates_findings_with_no_sweep():
    """Findings with a single class have no AUROC and therefore no sweep; they must be
    skipped rather than raise, since 4 of the 14 real findings are in that position."""
    y, trajs, binary = _sweep_inputs([1] * 8 + [0] * 12, [0] * 20)
    per_finding = {
        "edema": {"leakage_sweep": mod.leakage_sweep_for(y, trajs, binary, seed=0)},
        "fracture": {"leakage_sweep": None},
        "pleural_other": {},
    }
    summary, holds = mod.summarize_leakage_sweep(per_finding)
    assert summary["exclude_trailing_1"]["n_findings"] == 1
    assert holds is True


def test_summarize_leakage_sweep_on_nothing_does_not_claim_the_signal_holds():
    summary, holds = mod.summarize_leakage_sweep({"edema": {"leakage_sweep": None}})
    assert summary == {}
    assert holds is False
