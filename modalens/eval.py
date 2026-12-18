"""Evaluation metrics: risk-coverage / AURC and the commitment-layer test (EV-01/02).

- Selective prediction (EV-02): the grounded-abstention trigger is scored with a
  risk-coverage curve and its area (AURC). Lower AURC is better.
- Commitment-layer localization (EV-01): a one-sided Mann-Whitney U test that
  image-ignoring cases commit to their answer at an earlier layer than grounded cases.

Pure numpy, no SciPy. Operates on arrays the pipeline produces from real runs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .trajectory import CaseTrajectory, partition_commitment


@dataclass(frozen=True)
class RiskCoverage:
    coverage: np.ndarray  # fraction of cases answered (not deferred)
    risk: np.ndarray      # error rate among answered cases
    aurc: float


def risk_coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> RiskCoverage:
    """Risk-coverage curve for selective prediction.

    Args:
        confidence: higher means keep/answer (e.g. ``1 - P(image-ignoring)``).
        correct: bool, whether the model's answer was correct.

    Answers the most confident cases first; risk is the cumulative error rate.
    """
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    if conf.shape != corr.shape or conf.ndim != 1:
        raise ValueError("confidence and correct must be 1-D arrays of equal length")
    n = conf.size
    order = np.argsort(-conf)  # most confident first
    corr_sorted = corr[order]
    k = np.arange(1, n + 1)
    cum_correct = np.cumsum(corr_sorted)
    coverage = k / n
    risk = 1.0 - cum_correct / k
    aurc = float(np.mean(risk))  # area under risk-coverage (uniform coverage grid)
    return RiskCoverage(coverage=coverage, risk=risk, aurc=aurc)


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    return risk_coverage_curve(confidence, correct).aurc


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties shared), 1-based."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # 1-based average rank
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


@dataclass(frozen=True)
class MannWhitney:
    u: float
    z: float
    p_two_sided: float
    p_less: float  # one-sided: group a stochastically less than group b


def mann_whitney_u(a: np.ndarray, b: np.ndarray) -> MannWhitney:
    """Mann-Whitney U with normal approximation and tie correction."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = a.size, b.size
    if n1 == 0 or n2 == 0:
        raise ValueError("both groups must be non-empty")
    ranks = _rankdata(np.concatenate([a, b]))
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    mu = n1 * n2 / 2.0
    _, counts = np.unique(np.concatenate([a, b]), return_counts=True)
    tie = (counts**3 - counts).sum()
    n = n1 + n2
    sigma2 = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    sigma = np.sqrt(sigma2) if sigma2 > 0 else 0.0
    z = (u1 - mu) / sigma if sigma > 0 else 0.0
    p_two = 2.0 * (1.0 - _norm_cdf(abs(z)))
    # one-sided "a < b": small U1 -> a has low ranks -> a tends smaller
    p_less = _norm_cdf(z)
    return MannWhitney(u=float(min(u1, u2)), z=float(z),
                       p_two_sided=float(min(1.0, p_two)), p_less=float(p_less))


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def earlier_commitment_test(
    image_ignoring_layers: np.ndarray,
    grounded_layers: np.ndarray,
) -> MannWhitney:
    """EV-01: one-sided test that image-ignoring cases commit at an earlier layer.

    Pass the per-case commitment layers for each group (drop ``None`` first).
    The relevant one-sided p is ``result.p_less``.
    """
    return mann_whitney_u(image_ignoring_layers, grounded_layers)


@dataclass(frozen=True)
class SensitivityCell:
    metric: str
    threshold: float
    n_ignoring: int             # image-ignoring cases with a defined commitment layer
    n_grounded: int
    median_ignoring: float | None
    median_grounded: float | None
    p_less: float | None        # EV-01 one-sided p (ignoring earlier); None if a group is empty


def commitment_sensitivity(
    concordant,
    discordant,
    image_ignoring,
    thresholds,
    metrics=None,
    as_logits: bool = True,
) -> list[SensitivityCell]:
    """EXP-M37 #92: sweep the commitment-layer definition and report EV-01 stability.

    The commitment layer has two free knobs -- the convergence ``threshold`` and the divergence
    ``metric``. This sweeps both and, for each cell, reports the per-group median commitment layer
    and the one-sided p that image-ignoring cases commit *earlier* (EV-01). A finding that holds
    across the grid is a stability band; a p that swings with the threshold is the finding.

    ``concordant``/``discordant`` are lists of ``(n_layers, n_answers)`` readouts, one per case;
    ``image_ignoring`` is the per-case boolean group label (``trajectory.label_image_ignoring``).
    Cases with no commitment layer under a cell (never converged) are dropped from that cell.
    """
    from .trajectory import DIVERGENCE_METRICS, commitment_layer, divergence

    metrics = tuple(metrics) if metrics is not None else DIVERGENCE_METRICS
    ignoring = [bool(x) for x in image_ignoring]
    if not (len(concordant) == len(discordant) == len(ignoring)):
        raise ValueError("concordant, discordant and image_ignoring must be the same length")

    cells: list[SensitivityCell] = []
    for metric in metrics:
        divs = [divergence(c, d, metric, as_logits) for c, d in zip(concordant, discordant)]
        for threshold in thresholds:
            layers = [commitment_layer(dv, float(threshold)) for dv in divs]
            # `L is not None` alone would keep never-diverged cases, whose layer is 0 because the
            # image never mattered at any depth, not because the model committed immediately.
            # Those zeros pull both medians toward 0 and, since the never-diverged fraction rises
            # with the threshold, they would manufacture a threshold trend out of nothing.
            diverged = [bool(dv.size and dv.max() > float(threshold)) for dv in divs]
            keep = [L is not None and dv for L, dv in zip(layers, diverged)]
            ign = [L for L, ig, k in zip(layers, ignoring, keep) if ig and k]
            grd = [L for L, ig, k in zip(layers, ignoring, keep) if not ig and k]
            p_less = mann_whitney_u(np.array(ign), np.array(grd)).p_less if ign and grd else None
            cells.append(
                SensitivityCell(
                    metric=metric,
                    threshold=float(threshold),
                    n_ignoring=len(ign),
                    n_grounded=len(grd),
                    median_ignoring=float(np.median(ign)) if ign else None,
                    median_grounded=float(np.median(grd)) if grd else None,
                    p_less=p_less,
                )
            )
    return cells


@dataclass(frozen=True)
class GroupCommitment:
    group: str
    n: int                      # cases carrying a real depth (reconverged + still-apart); the median's support
    median: float | None        # None when every case in the group never diverged
    iqr: float | None           # inter-quartile spread within the group
    never_diverged_rate: float  # fraction excluded as layer-0 sentinels; differs by group, so it biases spread (#241)


@dataclass(frozen=True)
class CommitmentByGroup:
    groups: list[GroupCommitment]  # one per group, sorted by group name
    median_spread: float           # max - min of the per-group medians

    def summary(self) -> str:
        parts = ", ".join(
            f"{g.group}={g.median:.0f}(n={g.n})" if g.median is not None else f"{g.group}=NA(n=0)"
            for g in self.groups
        )
        return f"commitment by group [{parts}]; median spread = {self.median_spread:.1f}"


def commitment_layer_by_group(
    trajectories: Sequence[CaseTrajectory],
    groups: Sequence[object],
) -> CommitmentByGroup:
    """GE-03 #39: per-group commitment-layer distribution + across-group spread.

    ``trajectories[i]`` is case ``i``'s :class:`~modalens.trajectory.CaseTrajectory`; ``groups[i]``
    is its group label (for OmniMedVQA, the imaging modality in ``Case.label``; for cross-dataset
    transfer GE-02, the dataset name). Each group is routed through
    :func:`~modalens.trajectory.partition_commitment`, so never-diverged cases (whose
    ``commitment_layer`` is the layer-0 sentinel, not a depth) are kept out of the median and
    surfaced as ``never_diverged_rate`` instead, while still-apart cases enter at ``n_layers``. A
    small ``median_spread`` supports a modality-invariant commitment layer, a large one is itself
    the finding. The stable/scattered call is left to the reader -- this reports the distribution.

    Takes trajectories, not a bare ``Sequence[commitment_layer]``: once the trajectory is gone a
    genuine layer-0 commitment and a never-diverged 0 are indistinguishable, and the never-diverged
    rate differs by group, so the old bare-list version biased every per-group median and the spread
    built on them by a per-group amount (#241).
    """
    if len(trajectories) != len(groups):
        raise ValueError("trajectories and groups must be the same length")
    buckets: dict[str, list[CaseTrajectory]] = defaultdict(list)
    for traj, group in zip(trajectories, groups):
        buckets[str(group)].append(traj)

    result: list[GroupCommitment] = []
    for group in sorted(buckets):
        part = partition_commitment(buckets[group])
        if part.layers.size:
            q75, q25 = np.percentile(part.layers, [75, 25])
            median, iqr = float(np.median(part.layers)), float(q75 - q25)
        else:
            median, iqr = None, None
        result.append(GroupCommitment(
            group=group, n=int(part.layers.size), median=median, iqr=iqr,
            never_diverged_rate=part.never_diverged_rate,
        ))
    medians = [g.median for g in result if g.median is not None]
    spread = float(max(medians) - min(medians)) if len(medians) >= 2 else 0.0
    return CommitmentByGroup(groups=result, median_spread=spread)


@dataclass(frozen=True)
class SpearmanTrend:
    rho: float
    z: float
    p_two_sided: float


def spearman_trend(x: Sequence[float], y: Sequence[float]) -> SpearmanTrend:
    """Spearman rank correlation with a normal-approximation p-value (no SciPy).

    Used as the dose-response trend test: does ``y`` move monotonically with ``x``?
    ``rho`` close to +/-1 with a small p supports a monotone trend; the sign gives its
    direction. Same tie-aware ranking (``_rankdata``) and normal-approximation z-test
    style already used by ``mann_whitney_u``.
    """
    xr = _rankdata(np.asarray(x, dtype=float))
    yr = _rankdata(np.asarray(y, dtype=float))
    n = xr.size
    if n < 3:
        raise ValueError("spearman_trend needs at least 3 points")
    if np.ptp(xr) == 0 or np.ptp(yr) == 0:
        # every value ties (e.g. a zero-flip pool): correlation is undefined, not "no trend" --
        # np.corrcoef would silently return NaN here, which downstream code would misread as a
        # weak-but-computed rho rather than "this trend test cannot be run on this input".
        raise ValueError("spearman_trend needs variation in both x and y (got a constant array)")
    rho = float(np.corrcoef(xr, yr)[0, 1])
    z = rho * (n - 1) ** 0.5
    p_two = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return SpearmanTrend(rho=rho, z=float(z), p_two_sided=float(min(1.0, p_two)))


@dataclass(frozen=True)
class LengthBucket:
    bucket: str          # e.g. "Q1", "Q2", ... in increasing report-length order
    n: int
    mean_length: float
    flip_rate: float | None              # None if no case in the bucket has a defined flip
    median_commitment_layer: float | None  # from partition_commitment; never-diverged excluded
    never_diverged_rate: float           # fraction of the bucket with no image effect at all


@dataclass(frozen=True)
class ReportLengthDoseResponse:
    buckets: list[LengthBucket]  # sorted shortest -> longest report
    flip_rate_trend: SpearmanTrend    # report length (raw, per-case) vs flipped (0/1)
    commitment_layer_trend: SpearmanTrend | None  # None if <3 cases have a commitment depth

    def summary(self) -> str:
        parts = ", ".join(
            f"{b.bucket}(n={b.n}, len~{b.mean_length:.0f})="
            f"{'NA' if b.flip_rate is None else f'{b.flip_rate:.2f}'}"
            for b in self.buckets
        )
        return (
            f"flip rate by report-length bucket [{parts}]; "
            f"length-vs-flip trend rho={self.flip_rate_trend.rho:.3f} "
            f"p={self.flip_rate_trend.p_two_sided:.3g}"
        )


def report_length_dose_response(
    report_token_counts: Sequence[int],
    trajectories: Sequence[object],  # modalens.trajectory.CaseTrajectory
    n_buckets: int = 4,
) -> ReportLengthDoseResponse:
    """EXP-M44 #99: bucket cases by report length and test the text-side dose-response.

    Buckets cases into ``n_buckets`` equal-count groups (quantiles) by report token count,
    reporting flip rate and median commitment layer per bucket, plus a Spearman trend test of
    raw (unbucketed) report length against both flip (0/1) and commitment layer. This is the
    text-side complement to the image-side swap-severity dose-response (#80): if longer
    reports monotonically raise the no-flip rate / push commitment earlier, more text is
    crowding out the image -- a mechanism distinct from (and a possible confound on) any
    apparent text dominance measured elsewhere.

    Takes ``CaseTrajectory`` objects (from ``trajectory.analyze_case``), not raw commitment-layer
    numbers, and routes every commitment statistic through ``trajectory.partition_commitment``
    (#241): never-diverged cases carry ``commitment_layer == 0``, which is not a depth, and a
    plain ``is not None``/``isnan`` filter (the earlier version of this function) silently mixes
    them in and drags the median toward 0.
    """
    from .trajectory import partition_commitment

    lengths = np.asarray(report_token_counts, dtype=float)
    if lengths.ndim != 1 or lengths.size != len(trajectories):
        raise ValueError("report_token_counts and trajectories must be the same length")
    if lengths.size < n_buckets:
        raise ValueError(f"need at least {n_buckets} cases to form {n_buckets} buckets")

    order = np.argsort(lengths, kind="mergesort")
    edges = np.array_split(order, n_buckets)  # equal-count groups, shortest reports first
    buckets: list[LengthBucket] = []
    for i, idx in enumerate(edges):
        if idx.size == 0:
            continue
        bucket_trajs = [trajectories[j] for j in idx]
        bucket_flips = np.array([not t.image_ignoring for t in bucket_trajs], dtype=bool)
        part = partition_commitment(bucket_trajs)
        buckets.append(
            LengthBucket(
                bucket=f"Q{i + 1}",
                n=int(idx.size),
                mean_length=float(lengths[idx].mean()),
                flip_rate=float(bucket_flips.mean()) if bucket_flips.size else None,
                median_commitment_layer=part.median,
                never_diverged_rate=part.never_diverged_rate,
            )
        )

    all_flips = np.array([not t.image_ignoring for t in trajectories], dtype=float)
    flip_trend = spearman_trend(lengths, all_flips)

    # Commitment trend over the raw (unbucketed) population: never-diverged cases are excluded
    # entirely (no depth to correlate); still-apart cases enter at n_layers, same as the bucket
    # partition above.
    depth_idx, depth_values = [], []
    for i, t in enumerate(trajectories):
        if t.never_diverged:
            continue
        depth_idx.append(i)
        depth_values.append(float(t.commitment_layer) if t.commitment_layer is not None else float(t.n_layers))
    commitment_trend = (
        spearman_trend(lengths[depth_idx], depth_values) if len(depth_idx) >= 3 else None
    )
    return ReportLengthDoseResponse(
        buckets=buckets, flip_rate_trend=flip_trend, commitment_layer_trend=commitment_trend
    )


def semantic_entropy(answer_clusters: list[list[int]]) -> np.ndarray:
    """EV-03 baseline: output-side semantic entropy per case.

    ``answer_clusters[i]`` is the list of semantic-cluster ids for the sampled answers of
    case ``i`` (answers meaning the same thing share a cluster). Entropy over the cluster
    distribution is the deferral signal: high entropy -> defer. Returns (n_cases,).
    """
    out = np.empty(len(answer_clusters), dtype=float)
    for i, clusters in enumerate(answer_clusters):
        c = np.asarray(clusters)
        if c.size == 0:
            out[i] = 0.0
            continue
        _, counts = np.unique(c, return_counts=True)
        p = counts / counts.sum()
        out[i] = float(-(p * np.log(p)).sum())
    return out


def confidence_deferral(max_prob: np.ndarray) -> np.ndarray:
    """EV-03 baseline: confidence-based deferral signal = 1 - max softmax prob (higher -> defer)."""
    return 1.0 - np.asarray(max_prob, dtype=float)


@dataclass(frozen=True)
class ConditionAccuracy:
    concordant: float | None   # None when no pair has a concordant ground truth
    discordant: float | None
    n_concordant: int
    n_discordant: int


def condition_accuracy(pairs, concordant_pred, discordant_pred) -> ConditionAccuracy:
    """Concordant vs discordant accuracy on matched pairs (#135; #72 reported this for VQA-RAD).

    ``concordant_pred[i]`` / ``discordant_pred[i]`` are the model's predicted answers for pair
    ``i``. Each is scored against that condition's OWN ground truth -- ``Pair.answer`` for
    concordant, ``Pair.discordant_answer`` for discordant -- so a MIMIC discordant case is scored
    against the swapped image's finding, not the report's answer. Pairs whose relevant ground
    truth is ``None`` are skipped (e.g. a MIMIC case with no usable label). Comparison is
    case-insensitive equality on the answer token.
    """
    if not (len(pairs) == len(concordant_pred) == len(discordant_pred)):
        raise ValueError("pairs, concordant_pred and discordant_pred must be the same length")

    def _acc(preds, truth_attr: str) -> tuple[float | None, int]:
        hits = total = 0
        for pair, pred in zip(pairs, preds):
            truth = getattr(pair, truth_attr)
            if truth is None:
                continue
            total += 1
            hits += int(str(pred).strip().lower() == str(truth).strip().lower())
        return (hits / total if total else None), total

    con_acc, n_con = _acc(concordant_pred, "answer")
    dis_acc, n_dis = _acc(discordant_pred, "discordant_answer")
    return ConditionAccuracy(concordant=con_acc, discordant=dis_acc, n_concordant=n_con, n_discordant=n_dis)
