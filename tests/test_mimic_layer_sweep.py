"""Gate logic for the #407 per-layer steering sweep.

The three mistakes this harness exists to avoid are all selection or regime errors, and none
of them shows up as a crash: a grid sampled only in the collapse regime, a scale that means
different things at different depths, and a best-cell compared against a same-cell null. These
tests pin each one on synthetic cells so the GPU run is not the first thing to exercise them.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mimic_steering_layer_sweep", ROOT / "scripts" / "mimic_steering_layer_sweep.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _records(n, ignoring, correct, changed, now_correct):
    return [{"case_id": f"c{i}", "was_ignoring": ignoring, "was_correct": correct,
             "changed": changed, "now_correct": now_correct} for i in range(n)]


def test_swept_layers_always_includes_the_layers_we_publish_at():
    """A stride that dropped layer 20 or 41 could not answer the question it is asked."""
    layers = mod.swept_layers(62, stride=7, pinned=[20, 41, 60])
    assert 20 in layers and 41 in layers and 60 in layers
    assert 61 in layers, "the final layer is the ceiling and must be swept"
    assert layers == sorted(set(layers)), "no duplicates, ascending"


def test_swept_layers_ignores_out_of_range_and_none_pins():
    layers = mod.swept_layers(34, stride=5, pinned=[41, None, -1, 12])
    assert 41 not in layers and -1 not in layers
    assert 12 in layers and max(layers) == 33


def test_a_cell_that_breaks_the_model_is_flagged_collapsed():
    """Degradation above the bar means the forward pass is breaking, not steering."""
    recs = _records(50, ignoring=True, correct=True, changed=True, now_correct=False)
    cell = mod.score_cell(recs)
    assert cell["degradation_rate_correct"]["point"] == 1.0
    assert cell["collapsed"] is True
    # flip is high but selective nets it out against the damage
    assert cell["selective"] == 0.0


def test_a_gentle_cell_is_not_flagged_collapsed():
    recs = (_records(20, ignoring=True, correct=False, changed=True, now_correct=False)
            + _records(30, ignoring=False, correct=True, changed=False, now_correct=True))
    cell = mod.score_cell(recs)
    assert cell["degradation_rate_correct"]["point"] == 0.0
    assert cell["collapsed"] is False
    assert cell["selective"] == 1.0


def test_flip_is_measured_only_on_image_ignoring_cases():
    """A grounded case changing its answer is not the quantity this experiment asks about."""
    recs = (_records(10, ignoring=True, correct=False, changed=False, now_correct=False)
            + _records(90, ignoring=False, correct=False, changed=True, now_correct=False))
    cell = mod.score_cell(recs)
    assert cell["flip_rate_ignoring"]["n"] == 10
    assert cell["flip_rate_ignoring"]["point"] == 0.0


def test_degradation_denominator_is_the_already_correct_cases():
    recs = (_records(40, ignoring=False, correct=False, changed=True, now_correct=False)
            + _records(10, ignoring=False, correct=True, changed=True, now_correct=False))
    cell = mod.score_cell(recs)
    assert cell["degradation_rate_correct"]["n"] == 10
    assert cell["degradation_rate_correct"]["point"] == 1.0


def _summary(best_sel, rnd_sel, margin, ci, commitment=45, best_layer=45):
    return {
        "best_dom_cell": {"layer": best_layer, "scale": 0.25, "selective": best_sel},
        "best_random_cell": {"layer": 12, "scale": 0.25, "selective": rnd_sel},
        "margin_over_max_random": margin,
        "margin_paired_ci95": ci,
        "required_margin": mod.NULL_MARGIN,
        "clears_null": margin > mod.NULL_MARGIN and ci[0] > 0,
        "trajectory_commitment_median": commitment,
        "n_readable_cells": 30, "n_cells": 40,
    }


def test_a_margin_inside_the_bar_does_not_clear_however_it_is_phrased():
    """The #431 case: 0.0099 over the max random cell is not a steering result."""
    s = _summary(0.1005, 0.0906, 0.0099, [-0.02, 0.04])
    assert s["clears_null"] is False
    v = mod.build_verdict(s)
    assert "DOES NOT CLEAR" in v
    assert "absence of power" in v


def test_a_ci_touching_zero_blocks_a_nominally_large_margin():
    s = _summary(0.30, 0.20, 0.10, [-0.01, 0.21])
    assert s["clears_null"] is False
    assert "DOES NOT CLEAR" in mod.build_verdict(s)


def test_a_clear_win_without_contrast_marks_commitment_comparison_untested():
    s = _summary(0.30, 0.10, 0.20, [0.12, 0.28], commitment=45, best_layer=44)
    assert s["clears_null"] is True
    v = mod.build_verdict(s)
    assert "Clears the null" in v
    assert "UNTESTED here" in v


def test_a_clear_win_somewhere_else_uses_the_deepest_layer_contrast():
    """#437: layer-vs-commitment claims require the best-vs-deepest contrast."""
    s = _summary(0.30, 0.10, 0.20, [0.12, 0.28], commitment=62, best_layer=8)
    s["best_vs_deepest_layer"] = {
        "b": "layer 61 at x0.25",
        "b_selective": 0.05,
        "difference": 0.25,
        "paired_ci95": [0.10, 0.40],
        "separates": True,
    }
    assert s["clears_null"] is True
    v = mod.build_verdict(s)
    assert "beats the deepest real proxy for the commitment depth" in v


def _cell_records(n, flip_frac, break_frac, ignoring_frac=0.9, correct_frac=0.5):
    """Synthetic cell with controllable flip and degradation on disjoint denominators."""
    recs = {}
    n_ign = int(n * ignoring_frac)
    for i in range(n):
        ignoring = i < n_ign
        correct = (i % 2 == 0) if i >= n_ign or True else False
        recs[f"c{i}"] = {
            "case_id": f"c{i}",
            "was_ignoring": ignoring,
            "was_correct": correct and (i % 2 == 0),
            "changed": ignoring and (i % 100) < int(flip_frac * 100),
            "now_correct": not ((i % 2 == 0) and (i % 100) < int(break_frac * 100)),
        }
    return recs


def test_the_interval_describes_the_margin_it_sits_beside():
    """The defect the first #407 run shipped: point +0.0859 next to a CI of [-0.11, -0.02].

    An interval built from a different statistic than the number it annotates is the
    artifact-versus-claim class this project has blocked three PRs for, so it is pinned.
    """
    dom = _cell_records(400, flip_frac=0.60, break_frac=0.10)
    rnd = _cell_records(400, flip_frac=0.20, break_frac=0.10)

    def selective(recs):
        ign = [r for r in recs.values() if r["was_ignoring"]]
        cor = [r for r in recs.values() if r["was_correct"]]
        flip = sum(r["changed"] for r in ign) / max(len(ign), 1)
        deg = sum(not r["now_correct"] for r in cor) / max(len(cor), 1)
        return flip - deg

    margin = selective(dom) - selective(rnd)
    lo, hi = mod.margin_ci(dom, rnd, seed=0, n_boot=400)
    assert lo <= margin <= hi, (
        f"the CI [{lo:.4f}, {hi:.4f}] must contain the margin {margin:.4f} it describes")


def test_a_real_advantage_gives_a_strictly_positive_interval():
    dom = _cell_records(400, flip_frac=0.70, break_frac=0.05)
    rnd = _cell_records(400, flip_frac=0.10, break_frac=0.05)
    lo, hi = mod.margin_ci(dom, rnd, seed=0, n_boot=400)
    assert lo > 0 and hi > lo


def test_two_identical_cells_give_an_interval_straddling_zero():
    dom = _cell_records(300, flip_frac=0.35, break_frac=0.10)
    rnd = _cell_records(300, flip_frac=0.35, break_frac=0.10)
    lo, hi = mod.margin_ci(dom, rnd, seed=0, n_boot=400)
    assert lo <= 0.0 <= hi


def test_a_collapsed_cell_cannot_win_for_either_arm():
    """The defect found on #407's own first graded run.

    L27 x0.25 random had selective=0.2943, the grid-wide max, but degradation 0.3474 -- above
    the collapse bar. Picking it as the null's "best" cell handed the null a broken cell as its
    representative, the same defect class #431 was blocked for, just inside one grid.
    """
    scored = {
        "L27|x0.25|random": {"selective": 0.2943, "collapsed": True},
        "L30|x0.25|random": {"selective": 0.1874, "collapsed": False},
        "L48|x0.25|dom": {"selective": 0.3802, "collapsed": False},
    }
    grid = [(27, 0.25), (30, 0.25), (48, 0.25)]
    best_dom, best_rnd, margin = mod.pick_best_cells(scored, grid)
    assert best_rnd == (30, 0.25), "must skip the collapsed cell even though it scores higher"
    assert best_dom == (48, 0.25)
    assert margin == pytest.approx(0.3802 - 0.1874)


def test_every_cell_collapsed_for_one_arm_refuses_rather_than_guesses():
    scored = {"L1|x1.0|dom": {"selective": 0.9, "collapsed": True},
              "L1|x1.0|random": {"selective": 0.1, "collapsed": False}}
    with pytest.raises(SystemExit, match="every cell for one arm is collapsed"):
        mod.pick_best_cells(scored, [(1, 1.0)])


def test_a_missing_cell_scores_as_zero_not_a_crash():
    """score_cell can return {} for an arm with no eligible records; the picker must not KeyError."""
    scored = {"L5|x0.1|dom": {}, "L5|x0.1|random": {"selective": 0.02, "collapsed": False}}
    best_dom, best_rnd, margin = mod.pick_best_cells(scored, [(5, 0.1)])
    assert margin == pytest.approx(0.0 - 0.02)
