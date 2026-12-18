"""Statistics: bootstrap CIs and multiple-comparison correction (ST-01).

- Percentile bootstrap confidence intervals for any per-case statistic (AURC, probe
  accuracy, commitment-layer summaries), and a paired version for method-vs-method deltas.
- Benjamini-Hochberg FDR correction, so the per-layer probe curve is not read as many
  uncorrected comparisons.

Pure numpy, deterministic per seed. Operates on the real per-case arrays the pipeline
produces; no synthetic data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def _validate_alpha(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and between 0 and 1")


def _validate_bootstrap_input(values: np.ndarray, n_boot: int, alpha: float) -> None:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("bootstrap values must be a non-empty 1-D array")
    if not np.isfinite(values).all():
        raise ValueError("bootstrap values must be finite")
    if not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    _validate_alpha(alpha)


@dataclass(frozen=True)
class CI:
    point: float
    low: float
    high: float
    alpha: float


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> CI:
    """Percentile bootstrap CI for ``statistic`` over per-case ``values``."""
    x = np.asarray(values, dtype=float)
    _validate_bootstrap_input(x, n_boot, alpha)
    rng = np.random.default_rng(seed)
    n = x.size
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = x[rng.integers(0, n, size=n)]
        boots[b] = statistic(sample)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return CI(point=float(statistic(x)), low=float(lo), high=float(hi), alpha=alpha)


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> CI:
    """Wilson score interval for a binomial proportion (e.g. flip rate k/n).

    Unlike ``bootstrap_ci`` (a percentile bootstrap, appropriate for arbitrary per-case
    statistics), this is a closed-form interval for a simple count-out-of-n proportion. It is
    an APPROXIMATE interval -- the score interval obtained by inverting the normal test -- not
    an exact one; the exact interval for a binomial proportion is Clopper-Pearson. What it buys
    over the naive Wald interval is behaviour at small n and at proportions near 0 or 1, where
    Wald degrades badly and can even leave [0, 1].

    It quantifies the uncertainty in ONE proportion. It is not a test of the difference
    between two: comparing two of these intervals by eye, and calling the rates distinguishable
    because they do not overlap, is not a valid test -- overlapping intervals routinely hide a
    significant difference, and the reverse also happens. For two rates on the same cases use a
    paired analysis (McNemar, or ``paired_bootstrap_diff_ci``); for independent groups test the
    difference directly rather than reading it off two marginal intervals.
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")
    if not isinstance(successes, (int, np.integer)) or not 0 <= successes <= n:
        raise ValueError("successes must be an integer in [0, n]")
    _validate_alpha(alpha)
    from math import sqrt
    from statistics import NormalDist

    z = NormalDist().inv_cdf(1 - alpha / 2)
    p_hat = successes / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    half_width = (z / denom) * sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
    return CI(point=float(p_hat), low=float(center - half_width), high=float(center + half_width), alpha=alpha)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for the 2x2 table ``[[a, b], [c, d]]``.

    Rows are two independent groups and columns are outcome / not-outcome counts, so
    ``fisher_exact(k1, n1 - k1, k2, n2 - k2)`` tests whether the proportions ``k1/n1`` and
    ``k2/n2`` differ. It is the test to name when the counts are small (PR #393 review: 1 of
    168 against 2 of 17): it conditions on both margins and sums the hypergeometric
    probability of every table at least as extreme as the observed one, "as extreme" meaning
    a probability no larger than the observed table's, the convention of R's ``fisher.test``
    and scipy's ``fisher_exact(alternative="two-sided")``. Reading two marginal Wilson
    intervals off each other is not a test of the difference (see ``wilson_ci``); this is.

    Pure ``math.comb``, so it needs no scipy and is exact at any count; the support is
    enumerated in full, which is linear in the smaller margin.
    """
    counts = (a, b, c, d)
    if any(not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < 0 for x in counts):
        raise ValueError("fisher_exact counts must be non-negative integers")
    n = int(sum(counts))
    if n == 0:
        raise ValueError("fisher_exact needs at least one observation")
    from math import comb

    row1, col1 = int(a + b), int(a + c)
    denominator = comb(n, col1)

    def pmf(x: int) -> float:
        return comb(row1, x) * comb(n - row1, col1 - x) / denominator

    observed = pmf(int(a))
    low, high = max(0, col1 - (n - row1)), min(row1, col1)
    # a table tied with the observed one up to floating-point noise is at least as extreme;
    # the 1e-7 relative slack is the one R's fisher.test uses
    p = sum(pmf(x) for x in range(low, high + 1) if pmf(x) <= observed * (1 + 1e-7))
    return float(min(p, 1.0))


def paired_bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> CI:
    """Bootstrap CI for ``statistic(a) - statistic(b)`` on paired per-case arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must be paired (same shape)")
    _validate_bootstrap_input(a, n_boot, alpha)
    if not np.isfinite(b).all():
        raise ValueError("bootstrap values must be finite")
    rng = np.random.default_rng(seed)
    n = a.size
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = statistic(a[idx]) - statistic(b[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return CI(point=float(statistic(a) - statistic(b)), low=float(lo), high=float(hi), alpha=alpha)


@dataclass(frozen=True)
class StabilityBand:
    point: float          # median across resamples
    low: float
    high: float
    sign_stable: bool     # did every resample agree on sign (a flip is the JAMBA lesson, EXP-M28)


def resample_stability(
    estimate: Callable[[np.random.Generator], float],
    n_resamples: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> StabilityBand:
    """EXP-M28 #85: variance band + sign-stability for a headline number over reseeds/subsamples.

    ``estimate(rng)`` recomputes one headline number under a fresh RNG -- e.g. refit the probe on a
    bootstrap resample of the cases and return the best-layer accuracy, take the median commitment
    layer of a subsample, or return the EV-01 z-statistic. It is called ``n_resamples`` times with
    independent RNGs spawned from ``seed`` (reproducible). Returns the median, a percentile band,
    and ``sign_stable``: whether every resample kept the same sign. A headline whose sign flips with
    the seed is flagged here rather than reported as a point estimate -- the JAMBA lesson, where a
    second seed reversed the sign of the effect.
    """
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    _validate_alpha(alpha)
    children = np.random.SeedSequence(seed).spawn(int(n_resamples))
    vals = np.array([float(estimate(np.random.default_rng(cs))) for cs in children], dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("estimate returned a non-finite value")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    sign_stable = bool((vals >= 0).all() or (vals <= 0).all())
    return StabilityBand(point=float(np.median(vals)), low=float(lo), high=float(hi), sign_stable=sign_stable)


@dataclass(frozen=True)
class BHResult:
    rejected: np.ndarray      # bool per test, True = significant after FDR control
    adjusted_p: np.ndarray    # BH-adjusted p-values
    alpha: float


def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> BHResult:
    """Benjamini-Hochberg FDR correction across a family of p-values."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("pvalues must be a non-empty 1-D array")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("pvalues must be finite and between 0 and 1")
    _validate_alpha(alpha)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    # monotone adjusted p-values
    adj_sorted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0, 1)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adj_sorted
    return BHResult(rejected=adjusted <= alpha, adjusted_p=adjusted, alpha=alpha)


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float | None:
    """Cohen's kappa for two binary raters, or ``None`` when it is undefined.

    Undefined means both raters were constant AND agreed: expected agreement is then 1.0 and kappa
    is 0/0. Returning 1.0 there scores two all-one-class raters as perfect agreement, which is the
    opposite of what the number is for. One constant rater against a varying one is *not*
    degenerate -- it scores 0, which is the honest reading of "no better than chance".
    """
    x, y = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of the same length")
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return None if pe >= 1.0 else (po - pe) / (1 - pe)
