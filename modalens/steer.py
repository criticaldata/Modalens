"""Layer-targeted grounding intervention (IV-01/02/04).

The "look at the image" direction is the difference of means between grounded and
image-ignoring residuals at the commitment layer. Adding a scaled version of it at that
layer only should push previously text-dominant cases back to the image-grounded answer.
We measure the flip rate against the scale, and the degradation on already-correct cases
(a good fix must not create new errors).

Pure numpy. The mapping from a (steered) residual to an answer is passed in as a
``decode_fn`` so this module has no model dependency and is unit-testable; on the GPU box
``decode_fn`` is the tuned-lens / model head at the target layer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

DecodeFn = Callable[[np.ndarray], np.ndarray]  # (n, dim) residuals -> (n,) answers


@dataclass(frozen=True)
class SteeringDirection:
    raw: np.ndarray   # mean(grounded) - mean(image_ignoring)
    unit: np.ndarray  # raw / ||raw||


def difference_of_means_direction(
    residuals: np.ndarray,
    image_ignoring: np.ndarray,
) -> SteeringDirection:
    """IV-01: "look at the image" = mean(grounded) - mean(image-ignoring) residual.

    Args:
        residuals: (n_cases, dim) residuals at the commitment layer.
        image_ignoring: (n_cases,) bool, True where the case ignored the image.
    """
    R = np.asarray(residuals, dtype=float)
    m = np.asarray(image_ignoring, dtype=bool)
    if m.all() or (~m).all():
        raise ValueError("need both grounded and image-ignoring cases to define a direction")
    raw = R[~m].mean(axis=0) - R[m].mean(axis=0)
    norm = np.linalg.norm(raw)
    unit = raw / norm if norm > 0 else raw
    return SteeringDirection(raw=raw, unit=unit)


def steer(residuals: np.ndarray, direction: SteeringDirection, scale: float) -> np.ndarray:
    """Add ``scale * unit_direction`` to each residual."""
    return np.asarray(residuals, dtype=float) + scale * direction.unit


def flip_rate(
    before: np.ndarray,
    after: np.ndarray,
    target: np.ndarray,
    subset: np.ndarray | None = None,
) -> float:
    """Fraction of ``subset`` that moved to the target answer (was != target, now ==)."""
    before, after, target = (np.asarray(a) for a in (before, after, target))
    mask = np.ones(len(before), dtype=bool) if subset is None else np.asarray(subset, dtype=bool)
    eligible = mask & (before != target)
    if eligible.sum() == 0:
        return 0.0
    return float((after[eligible] == target[eligible]).mean())


def degradation_rate(
    before_correct: np.ndarray,
    after_correct: np.ndarray,
) -> float:
    """IV-04: fraction of already-correct cases that the intervention broke."""
    bc = np.asarray(before_correct, dtype=bool)
    ac = np.asarray(after_correct, dtype=bool)
    if bc.sum() == 0:
        return 0.0
    return float((bc & ~ac).mean() / bc.mean())


@dataclass(frozen=True)
class SweepResult:
    scales: np.ndarray
    flip_rates: np.ndarray

    def best(self) -> tuple[float, float]:
        i = int(self.flip_rates.argmax())
        return float(self.scales[i]), float(self.flip_rates[i])


def scale_sweep(
    residuals: np.ndarray,
    direction: SteeringDirection,
    scales: np.ndarray,
    decode_fn: DecodeFn,
    target: np.ndarray,
    subset: np.ndarray | None = None,
) -> SweepResult:
    """IV-02: flip rate vs steering scale on ``subset`` (typically the image-ignoring cases)."""
    R = np.asarray(residuals, dtype=float)
    before = decode_fn(R)
    scales = np.asarray(scales, dtype=float)
    rates = np.array(
        [flip_rate(before, decode_fn(steer(R, direction, s)), target, subset) for s in scales]
    )
    return SweepResult(scales=scales, flip_rates=rates)


@dataclass(frozen=True)
class SteeringComparison:
    targeted_flip: float
    global_flip: float
    targeted_degradation: float
    global_degradation: float

    @property
    def flip_gain(self) -> float:
        """How much more the layer-targeted intervention flips than global steering."""
        return self.targeted_flip - self.global_flip

    @property
    def degradation_saved(self) -> float:
        """How much less collateral damage the targeted intervention causes."""
        return self.global_degradation - self.targeted_degradation


def compare_steering(
    targeted_flip: float,
    global_flip: float,
    targeted_degradation: float,
    global_degradation: float,
) -> SteeringComparison:
    """IV-03: side-by-side of layer-targeted vs global steering.

    The paper's claim is that steering at the commitment layer restores grounding with a
    higher flip rate and less degradation than steering all layers. This bundles the four
    measured numbers so the sign of ``flip_gain`` / ``degradation_saved`` reads directly.
    """
    return SteeringComparison(
        targeted_flip=float(targeted_flip),
        global_flip=float(global_flip),
        targeted_degradation=float(targeted_degradation),
        global_degradation=float(global_degradation),
    )
