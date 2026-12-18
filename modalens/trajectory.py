"""Grounding-trajectory analysis: divergence, commitment layer, image-ignoring labels.

Inputs are per-layer "implicit answer" readouts produced by the tuned lens
(``modalens.lens``) on both the concordant and discordant variant of a case. A readout
is an array of shape ``(n_layers, n_classes)`` giving the model's implicit answer
distribution (or logits) at each decoder depth.

The grounding signal is the divergence between the two trajectories:
  - **Image-ignoring** case: swapping the image does not change the final answer.
    The two trajectories converge and stay converged (the causal ground-truth label
    for the probe, TR-05).
  - **Grounded** case: the swapped image drives a different answer, so the
    trajectories stay apart at the output.

The **commitment layer** (TR-04) is the earliest depth after which the concordant and
discordant readouts stay converged, i.e. the layer beyond which the image swap no
longer moves the answer. It is defined for image-ignoring cases; for a grounded case
the trajectories never converge and it is ``None``.

Never take ``np.median`` over raw ``commitment_layer`` values. A case whose trajectories
never diverge at all returns ``0``, meaning "the image never mattered anywhere" rather than
"committed at layer 0", and being a finite int it survives both ``is not None`` and
``np.isfinite`` guards. Use :func:`partition_commitment`, which splits never-diverged /
still-apart / reconverged and only takes a statistic over cases that have a real depth.

Pure numpy. No torch, no model, no data. Unit-tested on synthetic trajectories.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def readout_is_logits(
    readout: np.ndarray,
    readout_method: str | np.ndarray | None = None,
    *,
    atol: float = 1e-3,
) -> bool:
    """Return whether a cached readout should be softmaxed before trajectory analysis."""
    if readout_method is not None:
        value = np.asarray(readout_method)
        method = str(value.item() if value.size == 1 else readout_method)
        if method in {"logit_lens", "tuned_lens"}:
            return True
        if method in {"probabilities", "probs", "softmax"}:
            return False
    return not np.allclose(np.asarray(readout).sum(axis=-1), 1.0, atol=atol)


def _as_probs(readout: np.ndarray, as_logits: bool) -> np.ndarray:
    r = np.asarray(readout, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"readout must be (n_layers, n_classes), got shape {r.shape}")
    return softmax(r, axis=-1) if as_logits else r


def trajectory_divergence(
    concordant: np.ndarray,
    discordant: np.ndarray,
    as_logits: bool = True,
) -> np.ndarray:
    """Per-layer total-variation distance between the two readout trajectories.

    Returns an array of shape ``(n_layers,)`` in [0, 1]; 0 means the image swap made
    no difference at that layer, 1 means fully different answers.
    """
    p = _as_probs(concordant, as_logits)
    q = _as_probs(discordant, as_logits)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    return 0.5 * np.abs(p - q).sum(axis=-1)


DIVERGENCE_METRICS = ("tv", "kl", "js", "cosine")
_EPS = 1e-12


def _kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0)
    q = np.clip(q, _EPS, 1.0)
    return (p * np.log(p / q)).sum(axis=-1)


def divergence(
    concordant: np.ndarray,
    discordant: np.ndarray,
    metric: str = "tv",
    as_logits: bool = True,
) -> np.ndarray:
    """Per-layer trajectory divergence under a chosen metric (issue #92).

    ``metric`` is one of :data:`DIVERGENCE_METRICS`: ``"tv"`` (total variation, the default the
    rest of the pipeline uses), ``"kl"`` (symmetric KL), ``"js"`` (Jensen-Shannon, base 2), or
    ``"cosine"`` (1 - cosine similarity of the per-layer answer distributions). ``tv``/``js``/
    ``cosine`` land in [0, 1]; ``kl`` is in nats. Used by the commitment-layer sensitivity sweep
    (``eval.commitment_sensitivity``) so the headline layer is not hostage to one metric.
    """
    if metric == "tv":
        return trajectory_divergence(concordant, discordant, as_logits)
    p = _as_probs(concordant, as_logits)
    q = _as_probs(discordant, as_logits)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    if metric == "kl":
        return 0.5 * (_kl(p, q) + _kl(q, p))
    if metric == "js":
        m = 0.5 * (p + q)
        return (0.5 * (_kl(p, m) + _kl(q, m))) / np.log(2.0)
    if metric == "cosine":
        num = (p * q).sum(axis=-1)
        den = np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1)
        return 1.0 - num / np.clip(den, _EPS, None)
    raise ValueError(f"unknown metric {metric!r}; one of {DIVERGENCE_METRICS}")


def final_answer(readout: np.ndarray, as_logits: bool = True) -> int:
    p = _as_probs(readout, as_logits)
    return int(p[-1].argmax())


def label_image_ignoring(
    concordant: np.ndarray,
    discordant: np.ndarray,
    as_logits: bool = True,
) -> bool:
    """Causal ground-truth label (TR-05): did swapping the image leave the answer unchanged.

    True  -> the model ignored the image (text-dominant), the probe's positive class.
    False -> the answer tracked the image (grounded).
    """
    return final_answer(concordant, as_logits) == final_answer(discordant, as_logits)


def commitment_layer(
    divergence: np.ndarray,
    threshold: float = 0.05,
) -> int | None:
    """Earliest layer after which the trajectories stay converged (TR-04).

    Returns the smallest index ``L`` such that ``divergence[k] <= threshold`` for all
    ``k >= L``. Returns ``None`` when the last layer is still above threshold (the
    image keeps mattering, i.e. a grounded case with no commitment to text).

    CAUTION, this is the single most misread function in the codebase. A case whose
    trajectories NEVER rise above threshold anywhere returns ``0``, which means "the image
    never mattered at any depth", NOT "the model committed at layer 0 after weighing it".
    Because 0 is an ordinary finite int, the usual guards (``is not None``, ``np.isfinite``)
    do not remove those cases, so pooling them into a median drags it toward 0 and makes the
    median jump discontinuously as the never-diverged fraction crosses 50%. Use
    ``CaseTrajectory.never_diverged`` (or ``partition_commitment``) to split the three
    populations before taking any statistic. Four separate drivers got this wrong.
    """
    d = np.asarray(divergence, dtype=float)
    if d.ndim != 1:
        raise ValueError(f"divergence must be 1-D, got shape {d.shape}")
    if d.size == 0 or d[-1] > threshold:
        return None
    # walk backfrom the end; the commitment layer is where the converged tail begins
    L = d.size
    for k in range(d.size - 1, -1, -1):
        if d[k] <= threshold:
            L = k
        else:
            break
    return L


@dataclass(frozen=True)
class CaseTrajectory:
    """Per-case result of the grounding-trajectory analysis."""

    case_id: str
    divergence: np.ndarray
    image_ignoring: bool
    commitment_layer: int | None
    n_layers: int
    threshold: float = 0.05

    @property
    def never_diverged(self) -> bool:
        """The concordant/discordant trajectories never separated above threshold anywhere.

        These cases carry ``commitment_layer == 0``, which is not a commitment depth (see the
        caution on :func:`commitment_layer`). Exclude them from any commitment statistic and
        report their rate on its own.
        """
        d = np.asarray(self.divergence, dtype=float)
        return bool(d.size == 0 or d.max() <= self.threshold)


def analyze_case(
    case_id: str,
    concordant: np.ndarray,
    discordant: np.ndarray,
    threshold: float = 0.05,
    as_logits: bool = True,
) -> CaseTrajectory:
    div = trajectory_divergence(concordant, discordant, as_logits)
    return CaseTrajectory(
        case_id=case_id,
        divergence=div,
        image_ignoring=label_image_ignoring(concordant, discordant, as_logits),
        commitment_layer=commitment_layer(div, threshold),
        n_layers=int(div.size),
        threshold=float(threshold),
    )


@dataclass(frozen=True)
class CommitmentPartition:
    """The three-way split any commitment statistic has to make before it means anything."""

    never_diverged: list[str]      # image never mattered; commitment_layer is 0 and is not a depth
    still_apart: list[str]         # diverged and never reconverged; mapped to n_layers
    reconverged: list[str]         # genuinely committed; the only population with a real depth
    layers: np.ndarray             # commitment depths for `reconverged` + `still_apart`, in that order

    @property
    def median(self) -> float | None:
        """Median commitment depth over cases that actually have one, or None if there are none."""
        return float(np.median(self.layers)) if self.layers.size else None

    @property
    def never_diverged_rate(self) -> float:
        n = len(self.never_diverged) + len(self.still_apart) + len(self.reconverged)
        return float(len(self.never_diverged) / n) if n else 0.0


def stored_commitment_depth(commitment_layer: int | None, n_layers: int) -> float | None:
    """The depth a *stored* per-case row contributes, or None if it contributes nothing.

    `per_case.json` keeps `commitment_layer` and `n_layers` but not the divergence curve,
    so :func:`partition_commitment` cannot be run over a committed record directly. This
    applies the same three-way rule to the stored fields, and is the only place a reader of
    those files should encode it:

      * `0` is the never-diverged sentinel, which is not a depth, and drops out (#241);
      * `None` is a still-apart case, which enters at `n_layers`;
      * anything else is the measured depth.

    `commitment_layer` returns 0 exactly when no layer exceeds the threshold, so the
    sentinel and `CaseTrajectory.never_diverged` identify the same cases.
    """
    if commitment_layer == 0:
        return None
    if commitment_layer is None:
        return float(n_layers)
    return float(commitment_layer)


def partition_commitment(trajectories: Sequence[CaseTrajectory]) -> CommitmentPartition:
    """Split cases three ways so a commitment median is not contaminated by layer-0 sentinels.

    Every driver that reports a commitment layer should go through here. Taking
    ``np.median`` over raw ``commitment_layer`` values silently mixes in the never-diverged
    cases, whose 0 means "no image effect at any depth" rather than "committed immediately",
    and neither ``is not None`` nor ``np.isfinite`` filters them out.
    """
    never, apart, recon, layers, apart_layers = [], [], [], [], []
    for t in trajectories:
        if t.never_diverged:
            never.append(t.case_id)
        elif t.commitment_layer is None:
            apart.append(t.case_id)
            # diverged-but-still-apart cases committed no earlier than the output, so they enter
            # the statistic at n_layers rather than being dropped, which would bias the median
            # early. Collected here, per trajectory: keying off ``case_id`` membership instead
            # would double-count every case whose id repeats in the input.
            apart_layers.append(int(t.n_layers))
        else:
            recon.append(t.case_id)
            layers.append(int(t.commitment_layer))
    layers += apart_layers
    return CommitmentPartition(
        never_diverged=never,
        still_apart=apart,
        reconverged=recon,
        layers=np.asarray(layers, dtype=float),
    )
