"""Unit tests for bootstrap intervals and FDR correction."""

from __future__ import annotations

import numpy as np
import pytest

from modalens.probe import fit_layer_probes
from modalens.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    paired_bootstrap_diff_ci,
    resample_stability,
)


def test_bootstrap_ci_is_reproducible_and_reports_point_estimate():
    values = np.array([1.0, 2.0, 3.0, 4.0])

    first = bootstrap_ci(values, n_boot=500, seed=17)
    second = bootstrap_ci(values, n_boot=500, seed=17)

    assert first == second
    assert first.point == pytest.approx(2.5)
    assert first.low <= first.point <= first.high


def test_paired_bootstrap_preserves_constant_paired_difference():
    baseline = np.array([1.0, 3.0, 5.0, 7.0])
    candidate = baseline + 2.0

    result = paired_bootstrap_diff_ci(candidate, baseline, n_boot=200, seed=3)

    assert result.point == pytest.approx(2.0)
    assert result.low == pytest.approx(2.0)
    assert result.high == pytest.approx(2.0)


def test_benjamini_hochberg_matches_known_example():
    result = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.20]))

    np.testing.assert_allclose(result.adjusted_p, [0.04, 0.0533333333, 0.0533333333, 0.20])
    np.testing.assert_array_equal(result.rejected, [True, False, False, False])


@pytest.mark.parametrize(
    ("values", "kwargs"),
    [
        (np.array([]), {}),
        (np.ones((2, 2)), {}),
        (np.array([1.0, np.nan]), {}),
        (np.array([1.0]), {"n_boot": 0}),
        (np.array([1.0]), {"n_boot": 1.5}),
        (np.array([1.0]), {"alpha": 0.0}),
        (np.array([1.0]), {"alpha": 1.0}),
    ],
)
def test_bootstrap_rejects_invalid_inputs(values, kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci(values, **kwargs)


def test_paired_bootstrap_rejects_mismatched_or_nonfinite_pairs():
    with pytest.raises(ValueError, match="same shape"):
        paired_bootstrap_diff_ci(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_diff_ci(np.array([1.0]), np.array([np.inf]))


@pytest.mark.parametrize(
    "pvalues",
    [
        np.array([]),
        np.ones((2, 2)),
        np.array([-0.1, 0.2]),
        np.array([0.1, 1.1]),
        np.array([0.1, np.nan]),
    ],
)
def test_benjamini_hochberg_rejects_invalid_pvalues(pvalues):
    with pytest.raises(ValueError):
        benjamini_hochberg(pvalues)


def test_resample_stability_flags_sign_flipping_headline():
    """#85: a headline whose sign is stable across resamples is fine; one that flips is flagged."""
    # a stable positive effect -> sign_stable True, band around it, reproducible
    stable = resample_stability(lambda rng: 0.4 + 0.01 * rng.standard_normal(), n_resamples=200, seed=0)
    assert stable.sign_stable is True
    assert stable.low <= stable.point <= stable.high
    assert resample_stability(lambda rng: 0.4 + 0.01 * rng.standard_normal(), n_resamples=200, seed=0) == stable

    # a near-zero effect that flips sign seed-to-seed -> sign_stable False (the JAMBA lesson)
    flipping = resample_stability(lambda rng: rng.standard_normal(), n_resamples=200, seed=0)
    assert flipping.sign_stable is False


def test_resample_stability_wraps_the_probe_best_layer_accuracy():
    """The headline 'best-layer probe accuracy' gets a variance band by refitting on resamples."""
    n, layers, dim = 24, 3, 4
    X = np.zeros((n, layers, dim))
    X[:, 1, :] = np.arange(n)[:, None]            # layer 1 is separable -> best layer
    y = (np.arange(n) % 2)

    def best_layer_accuracy(rng):
        idx = rng.integers(0, n, size=n)          # bootstrap resample of the cases
        probes = fit_layer_probes(X[idx], y[idx], epochs=60)
        return float(probes.accuracy_curve(X[idx], y[idx]).max())

    band = resample_stability(best_layer_accuracy, n_resamples=25, seed=1)
    assert 0.0 <= band.low <= band.point <= band.high <= 1.0
    assert band.sign_stable is True               # accuracy is non-negative

    with pytest.raises(ValueError):
        resample_stability(best_layer_accuracy, n_resamples=0)
