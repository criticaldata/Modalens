"""Confound / null controls (CT-01).

Two null controls that must FAIL for the main results to be trustworthy:

1. **Random-direction steering.** Steering along a random unit direction should not flip
   answers the way the difference-of-means "look at the image" direction does. If a random
   direction flips just as many cases, the steering result is an artifact of scale, not of a
   meaningful grounding direction.
2. **Shuffled-label probe.** A probe trained on shuffled image-ignoring labels should sit at
   chance. If it does better than chance, the per-layer probe is reading dataset structure,
   not the grounding signal.

Pure numpy, deterministic per seed. These produce the null baselines the real runs compare
against; they use real residuals/labels, never synthetic stand-ins.
"""

from __future__ import annotations

import math

import numpy as np

from .steer import SteeringDirection


def random_unit_direction(dim: int, seed: int = 0) -> SteeringDirection:
    """A random unit steering direction, as the null for the diff-of-means direction."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=dim)
    norm = np.linalg.norm(raw)
    unit = raw / norm
    return SteeringDirection(raw=raw, unit=unit)


def shuffled_labels(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """Permuted labels for the null probe control (breaks the label<->residual link)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(labels).copy()
    rng.shuffle(y)
    return y


def control_gap(real_metric: float, null_metric: float) -> float:
    """Real minus null. Positive and large means the effect is not a null artifact."""
    return float(real_metric) - float(null_metric)


def passes_null_control(real_metric: float, null_metric: float, margin: float = 0.1) -> bool:
    """True when the real effect clears the null by at least ``margin`` (the sanity gate)."""
    gap = control_gap(real_metric, null_metric)
    return gap > margin or bool(np.isclose(gap, margin, rtol=1e-12, atol=1e-12))


NULL_MARGIN = 0.10
"""How far a real effect must clear its own null before the effect is reported at all.

SETTLED 2026-09-03 by the project owner, and named here because it was previously a default
argument in one place and a lane-prefixed constant in another, which is the same drift
``COLLAPSE_NEW_ERROR`` was created to remove.

0.10 rather than the MIMIC sweep's 0.05: it is ``passes_null_control``'s default and the only
null-control bar that has ever been on main, so every other null control in the repo already
answers to it. The 0.05 came from ``nonlinear_steering_direction.py``, which lives on the
unmerged #408 branch and therefore has no standing against a bar that is committed.

It costs the MIMIC lane nothing, which is why it was the easy direction to settle: at the 0.20
collapse bar that lane's margin is 0.1928 with a paired CI of [0.1363, 0.2551], clearing 0.10
on the point estimate and across the whole interval. Taking the stricter bar where it does not
change your own verdict is the direction to err, and it is the same reasoning @duckyquang used
adopting 0.20 against his own lane's headline."""


COLLAPSE_NEW_ERROR = 0.20
"""Above this share of already-correct answers broken, an injection has collapsed the forward
pass rather than steered it: flips and new errors both go to the ceiling and their difference
measures collapse asymmetry. Such cells are excluded from BOTH arms of the grid gate (#431).

0.20 rather than the 0.5 this started at, to match the MIMIC sweep (#407/#437), which scores
the identical quantity and had the better-argued bar. 0.5 admits cells that have already
broken a fifth to a half of the correct answers, and there flip-minus-degradation is measuring
collapse asymmetry -- the exact defect both harnesses were corrected for. The two lanes
described themselves as mirrors while gating at different values, which is how the OmniMedVQA
grid could report a headline cell that the MIMIC bar would have excluded outright."""


def selective_effect(cell: dict) -> float:
    """Flips among image-ignoring cases minus collateral breakage among the already-correct."""
    return float(cell["flip_rate_ignoring"]) - float(cell["new_error_rate_correct"])


def _selective_se(cell: dict, n_ignoring: int, n_correct: int) -> float:
    p, q = float(cell["flip_rate_ignoring"]), float(cell["new_error_rate_correct"])
    return math.sqrt(p * (1 - p) / n_ignoring + q * (1 - q) / n_correct)


def _cells(curve, scales, arm, drop_collapsed):
    for row in curve:
        for s in scales:
            cell = row[f"{arm}_x{s}"]
            if drop_collapsed and cell["new_error_rate_correct"] > COLLAPSE_NEW_ERROR:
                continue
            yield row["layer"], s, cell


def _compare_grid(curve, scales, n_ignoring, n_correct, drop_collapsed, margin):
    """Best dom cell against the MAX random cell, with a normal-approx CI on the margin.

    Max-to-max rather than same-cell: a same-cell null lets selection shop the dom grid's
    luckiest layer. The CI is conditional on the two selected cells, so it understates the
    spread if anything -- resampling over the maxima needs per-case data. Returns None when
    either arm has no usable cell left, which is what a wholly collapsed grid looks like.
    """
    dom = list(_cells(curve, scales, "dom", drop_collapsed))
    rnd = list(_cells(curve, scales, "random", drop_collapsed))
    if not dom or not rnd:
        return None
    dom = max(dom, key=lambda c: selective_effect(c[2]))
    rnd = max(rnd, key=lambda c: selective_effect(c[2]))
    gap = selective_effect(dom[2]) - selective_effect(rnd[2])
    se = math.sqrt(_selective_se(dom[2], n_ignoring, n_correct) ** 2
                   + _selective_se(rnd[2], n_ignoring, n_correct) ** 2)

    def named(c):
        return {"layer": c[0], "scale": c[1], "selective": round(selective_effect(c[2]), 4),
                "new_error_rate_correct": c[2]["new_error_rate_correct"]}

    return {"best_dom_cell": named(dom), "max_random_cell": named(rnd),
            "margin": round(gap, 4), "margin_se": round(se, 4),
            "margin_ci95": [round(gap - 1.96 * se, 4), round(gap + 1.96 * se, 4)],
            "null_margin": margin,
            "clears_null_margin": bool(passes_null_control(
                selective_effect(dom[2]), selective_effect(rnd[2]), margin=margin)),
            "ci_excludes_zero": bool(gap - 1.96 * se > 0)}


def _verdict(graded, raw, collapsed, margin, pinned_layer):
    if graded is None:
        return ("No gradeable cell: every cell of at least one arm collapsed the forward pass "
                f"(new_error_rate_correct > {COLLAPSE_NEW_ERROR}), so the grid carries no "
                "steering signal to judge. Re-run at sub-saturation scales.")
    d, g = graded["best_dom_cell"], graded["max_random_cell"]
    real = graded["clears_null_margin"] and graded["ci_excludes_zero"]
    parts = [(
        f"Best dom cell is layer {d['layer']} at x{d['scale']} (selective {d['selective']}) "
        f"against the MAX random cell across the grid, layer {g['layer']} at x{g['scale']} "
        f"({g['selective']}): margin {graded['margin']}, 95% CI {graded['margin_ci95']}. It "
        f"{'clears' if graded['clears_null_margin'] else 'does NOT clear'} the {margin} "
        f"null-control gate (passes_null_control) and the CI "
        f"{'excludes' if graded['ci_excludes_zero'] else 'includes'} zero, so this is "
        f"{'a steering result' if real else 'NOT a steering result'}.")]
    if collapsed:
        rg = raw["max_random_cell"]
        parts.append(
            f"Gate cells are restricted to non-collapsed cells (new_error_rate_correct <= "
            f"{COLLAPSE_NEW_ERROR}); with the {len(collapsed)} collapsed "
            f"cell{'' if len(collapsed) == 1 else 's'} left in, the gate is set instead by layer "
            f"{rg['layer']} x{rg['scale']} at {rg['selective']}, which "
            f"breaks {rg['new_error_rate_correct']} of correct answers and so measures collapse "
            f"asymmetry rather than a null steer, giving margin {raw['margin']} "
            f"{raw['margin_ci95']}.")
        agree = graded["ci_excludes_zero"] == raw["ci_excludes_zero"]
        parts.append(
            f"Both framings agree the CI {'excludes' if graded['ci_excludes_zero'] else 'includes'}"
            " zero." if agree else
            "The two framings disagree on whether the CI excludes zero, so neither is quotable "
            "without the other.")
    else:
        parts.append(f"No cell collapsed (all new_error_rate_correct <= {COLLAPSE_NEW_ERROR}), so "
                     "the graded and raw gates are the same comparison.")
    parts.append(f"The pinned commitment layer is {pinned_layer}.")
    return " ".join(parts)


def steering_grid_gate(curve, scales, n_ignoring, n_correct, pinned_layer, margin=0.1) -> dict:
    """Decide a per-layer steering sweep against its random arm.

    ``curve`` is the sweep's per-layer rows, each carrying ``dom_x<scale>`` / ``random_x<scale>``
    cells of ``flip_rate_ignoring`` and ``new_error_rate_correct``. Returns the graded gate
    (collapsed cells dropped), the raw one for comparison, and a verdict that states the margin
    at CI width rather than as a bare pass/fail.
    """
    graded = _compare_grid(curve, scales, n_ignoring, n_correct, True, margin)
    raw = _compare_grid(curve, scales, n_ignoring, n_correct, False, margin)
    collapsed = [{"arm": a, "layer": r["layer"], "scale": s,
                  "new_error_rate_correct": r[f"{a}_x{s}"]["new_error_rate_correct"],
                  "flip_rate_ignoring": r[f"{a}_x{s}"]["flip_rate_ignoring"]}
                 for r in curve for s in scales for a in ("dom", "random")
                 if r[f"{a}_x{s}"]["new_error_rate_correct"] > COLLAPSE_NEW_ERROR]
    return {"gate_rule": (
                "max dom cell vs MAX random cell over the whole grid, collapsed cells "
                f"(new_error_rate_correct > {COLLAPSE_NEW_ERROR}) excluded from both arms, "
                f"gated at margin {margin} via passes_null_control"),
            "graded": graded, "raw_including_collapsed": raw,
            "collapse_excluded_cells": collapsed,
            "verdict": _verdict(graded, raw, collapsed, margin, pinned_layer)}
