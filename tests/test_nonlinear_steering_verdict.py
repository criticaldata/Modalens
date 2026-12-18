"""Verdict logic for the #408 nonlinear-direction sweep.

The committed artifact once carried a verdict written by an earlier version of this logic that
conflated two separate failure conditions: it reported "does not clear the null" for a run whose
own recorded margin showed that it did. These tests pin the two conditions apart, and pin the
readable-sub-grid reading that keeps a collapse-regime number from standing in for an effect.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

# scripts/nonlinear_steering_direction.py imports torch at module level, so the whole file
# is skipped, not errored, on the CPU-only install (pip install -e ".[dev]").
pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "nonlinear_steering_direction", ROOT / "scripts" / "nonlinear_steering_direction.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

SCALES = [0.03125, 0.0625, 0.125, 0.25, 0.5]


def _cell(selective, degradation):
    return {"selective_flip": selective, "degradation_rate": {"point": degradation}}


def _arms(d3_by_scale, null_by_scale, d1_by_scale=None, degr=None):
    d1_by_scale = d1_by_scale or [0.0] * len(SCALES)
    degr = degr or {n: [0.0] * len(SCALES) for n in mod.ARM_NAMES}
    series = {"D1": d1_by_scale, "D2": [0.0] * len(SCALES), "D3": d3_by_scale,
              "null": null_by_scale}
    return {n: {str(s): _cell(series[n][i], degr[n][i]) for i, s in enumerate(SCALES)}
            for n in mod.ARM_NAMES}


def test_clearing_the_null_is_not_reported_as_failing_to_clear_it():
    """The exact contradiction found in the committed artifact."""
    # D3 clears the null by a wide margin but oscillates in sign: only the oscillation fired.
    arms = _arms(d3_by_scale=[-0.003, -0.022, 0.049, -0.232, 0.286],
                 null_by_scale=[0.002, 0.0, 0.010, 0.028, -0.264],
                 d1_by_scale=[0.006, 0.010, 0.016, 0.024, 0.028],
                 degr={"D1": [0.0] * 5, "D2": [0.0, 0.01, 0.005, 0.096, 0.476],
                       "D3": [0.005, 0.038, 0.005, 0.438, 0.510],
                       "null": [0.0, 0.0, 0.0, 0.0, 0.466]})
    null_check, verdict = mod.score_verdict(arms, {}, SCALES)

    assert null_check["beats_null"] is True
    assert null_check["sign_stable_across_scales"] is False
    assert verdict.startswith("NOT INTERPRETABLE")
    # the verdict must name the condition that actually fired, and only that one
    assert "oscillates in sign" in verdict
    assert "does not clear the" not in verdict.split("Scales")[0]


def test_collapse_scales_are_separated_from_readable_ones():
    arms = _arms(d3_by_scale=[-0.003, -0.022, 0.049, -0.232, 0.286],
                 null_by_scale=[0.002, 0.0, 0.010, 0.028, -0.264],
                 d1_by_scale=[0.006, 0.010, 0.016, 0.024, 0.028],
                 degr={"D1": [0.0] * 5, "D2": [0.0, 0.01, 0.005, 0.096, 0.476],
                       "D3": [0.005, 0.038, 0.005, 0.438, 0.510],
                       "null": [0.0, 0.0, 0.0, 0.0, 0.466]})
    null_check, verdict = mod.score_verdict(arms, {}, SCALES)

    assert null_check["collapse_scales"] == [0.25, 0.5]
    assert null_check["interpretable_scales"] == [0.03125, 0.0625, 0.125]
    # a partly-readable grid must NOT be told to re-run below saturation; it already is there
    assert "Re-run below saturation" not in verdict


def test_readable_subgrid_judges_against_the_null_not_against_d1():
    """D3 beating D1 below collapse is not D3 steering."""
    contrasts = {"0.125": {"separates": True, "D3_minus_D1": 0.036}}
    arms = _arms(d3_by_scale=[-0.003, -0.022, 0.049, -0.232, 0.286],
                 null_by_scale=[0.002, 0.0, 0.010, 0.028, -0.264],
                 d1_by_scale=[0.006, 0.010, 0.016, 0.024, 0.028],
                 degr={"D1": [0.0] * 5, "D2": [0.0, 0.01, 0.005, 0.096, 0.476],
                       "D3": [0.005, 0.038, 0.005, 0.438, 0.510],
                       "null": [0.0, 0.0, 0.0, 0.0, 0.466]})
    null_check, verdict = mod.score_verdict(arms, contrasts, SCALES)
    sub = null_check["readable_subgrid"]

    assert sub["best_D3_selective"] == pytest.approx(0.049)
    assert sub["best_null_selective"] == pytest.approx(0.010)
    assert sub["D3_clears_null"] is False           # 0.039 margin against a required 0.05
    assert sub["scales_where_D3_beats_D1"] == [0.125]
    # and the verdict must refuse to retire #93 on the strength of a D3-over-D1 separation
    assert "NOT retired" in verdict


def test_every_scale_collapsing_still_asks_for_a_lower_grid():
    arms = _arms(d3_by_scale=[0.30] * 5, null_by_scale=[0.28] * 5,
                 degr={n: [0.5] * 5 for n in mod.ARM_NAMES})
    null_check, verdict = mod.score_verdict(arms, {}, SCALES)

    assert null_check["interpretable_scales"] == []
    assert "Re-run below saturation" in verdict


def test_committed_artifact_matches_its_own_scoring():
    """The shipped summary must be re-derivable from the arms stored beside it."""
    path = ROOT / "results" / "mimic-cxr" / "408-nonlinear-direction" / "summary.json"
    summary = json.loads(path.read_text())
    null_check, verdict = mod.score_verdict(summary["arms_scored"],
                                            summary["contrasts_D3_vs_D1_selective"],
                                            summary["scales_relative"])
    assert summary["null_check"] == null_check
    assert summary["verdict"] == verdict
