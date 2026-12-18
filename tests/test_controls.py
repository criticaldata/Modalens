"""Unit tests for the deterministic null-control helpers."""

from __future__ import annotations

import numpy as np
import pytest

from modalens.controls import (
    COLLAPSE_NEW_ERROR,
    control_gap,
    passes_null_control,
    random_unit_direction,
    shuffled_labels,
    steering_grid_gate,
)


def test_random_unit_direction_is_normalized_and_reproducible():
    first = random_unit_direction(8, seed=7)
    second = random_unit_direction(8, seed=7)

    np.testing.assert_array_equal(first.raw, second.raw)
    np.testing.assert_array_equal(first.unit, second.unit)
    assert np.linalg.norm(first.unit) == pytest.approx(1.0)


@pytest.mark.parametrize("dim", [0, -1])
def test_random_unit_direction_rejects_nonpositive_dimension(dim):
    with pytest.raises(ValueError, match="dim must be positive"):
        random_unit_direction(dim)


def test_shuffled_labels_is_reproducible_and_preserves_input():
    labels = np.arange(20)
    original = labels.copy()

    first = shuffled_labels(labels, seed=11)
    second = shuffled_labels(labels, seed=11)

    np.testing.assert_array_equal(labels, original)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(np.sort(first), labels)
    assert not np.array_equal(first, labels)


def test_control_margin_gate_includes_boundary():
    assert control_gap(0.7, 0.4) == pytest.approx(0.3)
    assert passes_null_control(0.7, 0.4, margin=0.3)
    assert not passes_null_control(0.69, 0.4, margin=0.3)


OK = COLLAPSE_NEW_ERROR / 2          # comfortably inside the usable regime
BROKEN = min(COLLAPSE_NEW_ERROR * 2, 0.9)   # comfortably collapsed, whatever the bar is


def _row(layer, dom, rnd, scale=0.25):
    """One sweep row: (flip_rate_ignoring, new_error_rate_correct) per arm.

    Degradations are written relative to ``COLLAPSE_NEW_ERROR`` rather than as literals, so
    moving the bar (0.5 -> 0.20 when the lanes were reconciled, #437) cannot silently turn a
    fixture into a different scenario than the one its name describes.
    """
    return {"layer": layer,
            f"dom_x{scale}": {"flip_rate_ignoring": dom[0], "new_error_rate_correct": dom[1]},
            f"random_x{scale}": {"flip_rate_ignoring": rnd[0], "new_error_rate_correct": rnd[1]}}


def test_grid_gate_drops_collapsed_cells_from_the_null_arm():
    """A collapsed random cell must not be allowed to set the gate.

    Layer 1's random arm breaks 76% of correct answers: flips and new errors are both near the
    ceiling, so its selective value is collapse asymmetry, not a null steer. The graded gate has
    to judge the dom cell against layer 0's real null instead.
    """
    curve = [_row(0, (0.32, OK), (0.10, OK / 2)), _row(1, (0.05, OK / 4), (0.85, BROKEN))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    assert gate["graded"]["max_random_cell"]["layer"] == 0
    assert gate["raw_including_collapsed"]["max_random_cell"]["layer"] == 1
    assert [c["layer"] for c in gate["collapse_excluded_cells"]] == [1]
    assert gate["graded"]["margin"] > gate["raw_including_collapsed"]["margin"]


def test_grid_gate_refuses_a_margin_inside_noise():
    """Clearing the null by a hair is not a steering result, and the verdict has to say so."""
    curve = [_row(0, (0.10 + OK, OK), (0.07 + OK, OK))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    # the property, not a literal: a margin under the bar, with a CI that still spans zero
    assert 0 < gate["graded"]["margin"] < 0.1
    assert not gate["graded"]["clears_null_margin"]
    assert not gate["graded"]["ci_excludes_zero"]
    assert "NOT a steering result" in gate["verdict"]
    lo, hi = gate["graded"]["margin_ci95"]
    assert lo < 0 < hi


def test_grid_gate_passes_a_real_effect():
    curve = [_row(0, (0.60, 0.05), (0.06, 0.05))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    assert gate["graded"]["clears_null_margin"]
    assert gate["graded"]["ci_excludes_zero"]
    assert "NOT a steering result" not in gate["verdict"]


def test_grid_gate_collapse_threshold_is_inclusive():
    """A cell exactly at the threshold is still usable; only cells above it are dropped."""
    curve = [_row(0, (0.30, 0.20), (0.60, COLLAPSE_NEW_ERROR))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    assert gate["collapse_excluded_cells"] == []
    assert gate["graded"]["max_random_cell"]["layer"] == 0


def test_grid_gate_does_not_claim_collapse_when_nothing_collapsed():
    """The collapse clause and the 'both framings agree' clause are conditional, not boilerplate."""
    curve = [_row(0, (0.60, 0.05), (0.06, 0.05))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    assert gate["collapse_excluded_cells"] == []
    assert "collapse asymmetry" not in gate["verdict"]
    assert "the graded and raw gates are the same comparison" in gate["verdict"]
    assert "agree the CI includes zero" not in gate["verdict"]


def test_grid_gate_verdict_tracks_the_side_the_ci_falls_on():
    # the collapsed cell's selective value outranks the real dom cell, which is exactly how a
    # broken forward pass wins a max-to-max gate it has no business winning
    curve = [_row(0, (0.30, 0.05), (0.03, 0.02)), _row(1, (0.05, 0.04), (0.90, BROKEN))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    assert gate["graded"]["ci_excludes_zero"]
    # the raw gate is set by the collapsed cell, which drags the margin back into noise
    assert not gate["raw_including_collapsed"]["ci_excludes_zero"]
    assert "the two framings disagree" in gate["verdict"].lower()
    assert "agree the CI" not in gate["verdict"]


def test_grid_gate_survives_a_wholly_collapsed_arm():
    """Every random cell collapsed (the 1x-2x regime): report it, do not raise on an empty max()."""
    curve = [_row(0, (0.30, OK), (0.90, BROKEN)), _row(1, (0.31, OK), (0.88, BROKEN))]
    gate = steering_grid_gate(curve, [0.25], n_ignoring=398, n_correct=246, pinned_layer=45)

    assert gate["graded"] is None
    assert len(gate["collapse_excluded_cells"]) == 2
    assert "No gradeable cell" in gate["verdict"]
    assert gate["raw_including_collapsed"] is not None

def test_the_two_steering_gate_bars_are_one_shared_named_pair():
    """Regression for #437 and #431 together.

    Both lanes score flip minus degradation and both used to gate it at their own bar: MIMIC at
    a lane-prefixed 0.05 margin, OmniMedVQA at ``passes_null_control``'s 0.1 default, with the
    collapse bar at 0.20 and 0.5 respectively. Two names for one quantity is the drift, so this
    pins that there is now one name and one value for each, and that the null margin is not left
    as an implicit default argument.
    """
    from modalens.controls import COLLAPSE_NEW_ERROR, NULL_MARGIN, passes_null_control

    assert NULL_MARGIN == 0.10
    assert COLLAPSE_NEW_ERROR == 0.20

    # the named bar and the function default must not be allowed to drift apart again
    assert passes_null_control(NULL_MARGIN, 0.0)
    assert not passes_null_control(NULL_MARGIN / 2, 0.0)


def test_the_settled_margin_does_not_change_the_mimic_verdict():
    """The decision was taken partly because it costs that lane nothing, which is checkable."""
    from modalens.controls import NULL_MARGIN

    mimic_margin, mimic_ci_low = 0.1928, 0.1363
    assert mimic_margin > NULL_MARGIN
    assert mimic_ci_low > NULL_MARGIN
