"""Shape tests for scripts/summarize_asked_finding_rescoring.py (CONTRIBUTING §3).

The script's numbers come from the cached MIMIC stores, which are not in the repository, so
these tests pin the arithmetic on synthetic arrays: the transition table must reconstruct the
pooled concordant accuracy, the pooled discordant accuracy and the flip count; the composite
No Finding check must accept an OR and reject anything else; the patient bootstrap must make
the draws the cohort-sensitivity summarizer makes, so intervals are comparable across records.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "summarize_asked_finding_rescoring", ROOT / "scripts" / "summarize_asked_finding_rescoring.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _synthetic(seed: int = 3, n: int = 400):
    rng = np.random.default_rng(seed)
    y_c = rng.random(n) < 0.3
    y_d = np.where(rng.random(n) < 0.25, ~y_c, y_c)
    pc = np.where(rng.random(n) < 0.7, y_c, ~y_c)
    pd_ = np.where(rng.random(n) < 0.1, ~pc, pc)
    return y_c, y_d, pc, pd_


def test_transition_table_reconstructs_the_pooled_accuracies_and_the_flip_count():
    y_c, y_d, pc, pd_ = _synthetic()
    mask = np.ones(y_c.size, dtype=bool)
    tr = mod.transition_counts(pc == y_c, pd_ == y_d, pc != pd_, y_c != y_d, mask)
    a = tr["all"]
    assert a["total"] == y_c.size
    assert a["correct_to_correct"] + a["correct_to_wrong"] == int((pc == y_c).sum())
    assert a["correct_to_correct"] + a["wrong_to_correct"] == int((pd_ == y_d).sum())
    assert tr["reconstruction"]["flips_observed"] == int((pc != pd_).sum())
    assert tr["reconstruction"]["identities_hold"]
    # on label-unchanged trials a change of correctness is exactly a flip
    s = tr["same"]
    assert s["n_flips"] == s["correct_to_wrong"] + s["wrong_to_correct"]
    # on label-changed trials keeping correctness is exactly a flip
    c = tr["changed"]
    assert c["n_flips"] == c["correct_to_correct"] + c["wrong_to_wrong"]


def test_transition_table_respects_the_question_mask():
    y_c, y_d, pc, pd_ = _synthetic()
    mask = np.arange(y_c.size) % 14 != 13
    tr = mod.transition_counts(pc == y_c, pd_ == y_d, pc != pd_, y_c != y_d, mask)
    assert tr["all"]["total"] == int(mask.sum())
    assert tr["reconstruction"]["concordant_correct_observed"] == int(((pc == y_c) & mask).sum())


def test_composite_target_is_the_or_of_the_thirteen_real_findings():
    n_pairs, n_f = 7, len(mod.FINDINGS)
    rng = np.random.default_rng(0)
    grid = rng.random((n_f, n_pairs)) < 0.2
    grid[mod.NO_FINDING_INDEX] = grid[mod.REAL_INDICES].any(axis=0)
    assert mod.composite_matches_or_of_real_findings(grid.reshape(-1), n_pairs)
    broken = grid.copy()
    broken[mod.NO_FINDING_INDEX, 0] = not broken[mod.NO_FINDING_INDEX, 0]
    assert not mod.composite_matches_or_of_real_findings(broken.reshape(-1), n_pairs)
    with pytest.raises(SystemExit):
        mod.check_composite_target(broken.reshape(-1), grid.reshape(-1), n_pairs)


def test_patient_bootstrap_makes_the_cohort_summarizer_draws_and_weights_sums():
    patients = np.array(["p3", "p1", "p2", "p1", "p3", "p3"])
    boot = mod.PatientBoot(patients, n_boot=5, seed=0)
    rng = np.random.default_rng(0)
    for b in range(5):
        pick = rng.integers(0, 3, size=3)
        assert np.array_equal(boot.weights[b], np.bincount(pick, minlength=3))
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    per_patient = np.array([2.0 + 4.0, 3.0, 1.0 + 5.0 + 6.0])       # p1, p2, p3 in sorted order
    assert np.allclose(boot.sums(values), boot.weights @ per_patient)
    matrix = np.stack([values, values * 2], axis=1)
    assert np.allclose(boot.sums(matrix)[:, 1], 2 * boot.sums(values))


def test_ratio_and_balanced_accuracy_point_estimates_are_the_plain_formulas():
    y_c, y_d, pc, pd_ = _synthetic()
    patients = np.array([f"p{i % 29}" for i in range(y_c.size)])
    boot = mod.PatientBoot(patients, n_boot=20, seed=0)
    mask = np.ones(y_c.size, dtype=bool)
    block = mod.balanced(boot, pc == y_c, y_c, mask)
    ok = pc == y_c
    sens, spec = ok[y_c].mean(), ok[~y_c].mean()
    assert block["micro_accuracy"]["point"] == pytest.approx(ok.mean())
    assert block["balanced_accuracy"]["point"] == pytest.approx((sens + spec) / 2)
    assert block["balanced_accuracy"]["low"] <= block["balanced_accuracy"]["point"] <= block["balanced_accuracy"]["high"]
