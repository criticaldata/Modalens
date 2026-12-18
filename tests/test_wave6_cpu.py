"""Unit tests for Wave 6 pure-CPU clinical utility (G4) and subgroup stratification (G9)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_wave6_cpu_dca import (  # noqa: E402
    apply_hybrid_gate,
    asymmetric_expected_cost,
    break_even_prevalence,
    pareto_frontier_indices,
    prevalence_weighted_net_accuracy,
    sanitize_json,
    vickers_elkin_net_benefit,
    visual_contradiction_score,
)
from run_wave6_cpu_subgroups import (  # noqa: E402
    FINDINGS_13,
    TIER1_ACUTE,
    TIER2_SUBACUTE_CHRONIC,
    age_bracket,
    view_transition_group,
)


def test_prevalence_weighted_net_accuracy_bounds():
    assert prevalence_weighted_net_accuracy(0.90, 0.40, 0.0) == pytest.approx(0.90)
    assert prevalence_weighted_net_accuracy(0.90, 0.40, 1.0) == pytest.approx(0.40)
    assert prevalence_weighted_net_accuracy(0.90, 0.40, 0.20) == pytest.approx(0.80)


def test_break_even_prevalence_exact():
    # Ref: conc=0.90, chg=0.40; Arm: conc=0.85, chg=0.65
    # d_conc = 0.05, d_chg = 0.25 -> p* = 0.05 / 0.30 = 1/6
    p_star = break_even_prevalence(0.85, 0.65, 0.90, 0.40)
    assert p_star == pytest.approx(1.0 / 6.0)
    assert prevalence_weighted_net_accuracy(0.85, 0.65, p_star) == pytest.approx(
        prevalence_weighted_net_accuracy(0.90, 0.40, p_star)
    )
    # Strictly dominating arm has break-even = 0.0
    assert break_even_prevalence(0.92, 0.60, 0.90, 0.40) == 0.0
    # Strictly dominated arm has break-even = None
    assert break_even_prevalence(0.85, 0.35, 0.90, 0.40) is None


def test_asymmetric_expected_cost():
    # At ratio=1, symmetric: 0.8*0.10 + 0.2*(0.5*0.6 + 0.5*0.4) = 0.08 + 0.10 = 0.18
    c1 = asymmetric_expected_cost(0.10, 0.60, 0.40, 0.50, 0.20, 1.0)
    assert c1 == pytest.approx(0.18)
    # At ratio=5: 0.8*0.10 + 0.2*(0.5*5*0.6 + 0.5*0.4) = 0.08 + 0.2*(1.5 + 0.2) = 0.42
    c5 = asymmetric_expected_cost(0.10, 0.60, 0.40, 0.50, 0.20, 5.0)
    assert c5 == pytest.approx(0.42)


def test_vickers_elkin_net_benefit_identity():
    # At p_t = 0.50, odds = 1.0 -> NB = TP - FP
    nb50 = vickers_elkin_net_benefit(0.20, 0.05, 0.40, 0.10, p_change=0.25, p_t=0.50)
    tp_mix = 0.75 * 0.20 + 0.25 * 0.40
    fp_mix = 0.75 * 0.05 + 0.25 * 0.10
    assert nb50 == pytest.approx(tp_mix - fp_mix)
    # At p_t = 1/6 (5:1 miss ratio), odds = 0.20 -> NB = TP - 0.20 * FP
    nb_5to1 = vickers_elkin_net_benefit(0.20, 0.05, 0.40, 0.10, p_change=0.25, p_t=1.0 / 6.0)
    assert nb_5to1 == pytest.approx(tp_mix - 0.20 * fp_mix)


def test_visual_contradiction_and_hybrid_gate():
    pred_full = np.array([0, 0, 1, 1], dtype=np.int8)
    pred_fb = np.array([1, 0, 0, 1], dtype=np.int8)
    margin_vis = np.array([2.5, -1.0, -3.0, 4.0], dtype=np.float64)
    contra = visual_contradiction_score(pred_full, margin_vis)
    np.testing.assert_allclose(contra, [2.5, -1.0, 3.0, -4.0])

    # tau = 0.0 -> defers where contra > 0 (indices 0 and 2)
    pred0, def0 = apply_hybrid_gate(pred_full, pred_fb, contra, 0.0)
    np.testing.assert_array_equal(def0, [True, False, True, False])
    np.testing.assert_array_equal(pred0, [1, 0, 0, 1])

    # tau = 2.7 -> defers only index 2
    pred27, def27 = apply_hybrid_gate(pred_full, pred_fb, contra, 2.7)
    np.testing.assert_array_equal(def27, [False, False, True, False])
    np.testing.assert_array_equal(pred27, [0, 0, 0, 1])

    # tau = -inf -> always fallback; tau = +inf -> always full
    p_all, d_all = apply_hybrid_gate(pred_full, pred_fb, contra, -math.inf)
    assert bool(d_all.all())
    np.testing.assert_array_equal(p_all, pred_fb)
    p_none, d_none = apply_hybrid_gate(pred_full, pred_fb, contra, math.inf)
    assert not bool(d_none.any())
    np.testing.assert_array_equal(p_none, pred_full)


def test_pareto_frontier_indices():
    xs = [0.80, 0.85, 0.85, 0.90, 0.82]
    ys = [0.70, 0.65, 0.60, 0.50, 0.55]
    pf = pareto_frontier_indices(xs, ys)
    assert pf == [0, 1, 3]


def test_sanitize_json_strict_rfc8259():
    payload = sanitize_json(
        {"ok": np.float64(1.2345678), "nan": float("nan"), "inf": float("inf"), "i": np.int64(7), "b": True, "nb": np.bool_(False)}
    )
    txt = json.dumps(payload, allow_nan=False)
    parsed = json.loads(txt)
    assert parsed["ok"] == pytest.approx(1.234568)
    assert parsed["nan"] is None
    assert parsed["inf"] is None
    assert parsed["i"] == 7
    assert parsed["b"] is True
    assert parsed["nb"] is False


def test_subgroup_helpers_and_tiers():
    assert TIER1_ACUTE.isdisjoint(TIER2_SUBACUTE_CHRONIC)
    assert TIER1_ACUTE | TIER2_SUBACUTE_CHRONIC == set(FINDINGS_13)
    assert age_bracket(None) == "unknown"
    assert age_bracket(49) == "<50"
    assert age_bracket(50) == "50-64"
    assert age_bracket(65) == "65-79"
    assert age_bracket(80) == ">=80"
    assert view_transition_group("AP", "AP") == "AP->AP"
    assert view_transition_group("PA", "PA") == "PA->PA"
    assert view_transition_group("AP", "PA") == "cross_view_AP_PA"
    assert view_transition_group("PA", "AP") == "cross_view_AP_PA"
    assert view_transition_group("AP", "UNSPECIFIED") == "other_or_unspecified"
