"""Post-sweep selection of the SLAKE steering driver (#173 / #213).

The 2026-08-26 review of #213 found that selecting the best cell by net utility picks an
inert cell whenever every active scale is net-negative, so a direction that moved a quarter
of the answers while its magnitude-matched random null moved none reported
``beats_random_null: false``. The 2026-09-05 re-check found the corrected post-sweep block
calling ``control_gap`` without importing it, so the driver raised NameError after both
sweeps. These pin the corrected selection on the exact committed cells and run the whole
post-sweep path end to end on CPU through ``--resummarize``.

The driver imports torch and transformers at module level, so this file is skipped in a
torch-free environment like the other model-adjacent tests.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts" / "run_slake_steering.py"
RECORD = (ROOT / "results" / "slake"
          / "20260803T095200Z-slake-steering-l61-relative-hi-496893fb-seed0" / "metrics")

SPEC = importlib.util.spec_from_file_location("run_slake_steering", DRIVER)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _cell(scale, flip, toward, degrad, n=96, eligible=33, correct=63):
    return {"scale": scale, "n": n, "flip_rate": flip, "flip_toward_gold_rate": toward,
            "n_eligible_toward_gold": eligible, "degradation": degrad,
            "n_correct_before": correct}


# The committed L61 relative-grid cells (invalidated readout, but the selection bug is
# about the cells' shape): every active DOM scale is net-negative, the random arm never
# moves.
DOM = [_cell(608.5, 0.0, 0.0, 0.0), _cell(1216.9, 0.0, 0.0, 0.0),
       _cell(2433.8, 0.0, 0.0, 0.0), _cell(4867.7, 0.1146, 0.0606, 0.1429),
       _cell(9735.3, 0.25, 0.1515, 0.3016)]
RND = [_cell(c["scale"], 0.0, 0.0, 0.0) for c in DOM]


def test_selection_is_by_toward_gold_so_an_active_cell_wins_over_an_inert_one():
    out = mod.summarize_sweeps(DOM, RND, clamped_from_censored=False)
    assert out["dom_best_flip"]["scale"] == 9735.3
    assert out["beats_random_null"] is True
    assert out["verdict"] == "dom_beats_random_null_net_negative"
    assert out["dom_minus_random_best_toward_gold"] == pytest.approx(0.1515)
    assert out["dom_minus_random_best_net"] == pytest.approx(0.1515 - 0.3016)
    assert out["protocol_can_detect"] is True
    assert out["max_observed_flip_rate"] == 0.25


def test_net_utility_is_still_reported_as_the_harm_diagnostic():
    out = mod.summarize_sweeps(DOM, RND, clamped_from_censored=False)
    assert out["dom_best_net"] < 0.0
    assert out["random_best_net"] == 0.0


def test_a_grid_that_moves_nothing_is_below_threshold_not_a_null():
    inert = [_cell(c["scale"], 0.0, 0.0, 0.0) for c in DOM]
    out = mod.summarize_sweeps(inert, inert, clamped_from_censored=False)
    assert out["protocol_can_detect"] is False
    assert out["beats_random_null"] is False
    assert out["verdict"] == "inconclusive_protocol_below_threshold"


def test_a_clamped_layer_with_no_directional_effect_is_inconclusive():
    both = [_cell(c["scale"], 0.2, 0.05, 0.2) for c in DOM]
    out = mod.summarize_sweeps(both, both, clamped_from_censored=True)
    assert out["beats_random_null"] is False
    assert out["verdict"] == "inconclusive_right_censored_layer"


def test_ties_on_toward_gold_break_toward_lower_degradation():
    dom = [_cell(1.0, 0.2, 0.1, 0.3), _cell(2.0, 0.2, 0.1, 0.1)]
    rnd = [_cell(1.0, 0.0, 0.0, 0.0), _cell(2.0, 0.0, 0.0, 0.0)]
    out = mod.summarize_sweeps(dom, rnd, clamped_from_censored=False)
    assert out["dom_best_flip"]["scale"] == 2.0


def test_resummarize_runs_the_post_sweep_path_and_matches_the_committed_file(tmp_path):
    out = tmp_path / "resummarized.json"
    proc = subprocess.run(
        [sys.executable, str(DRIVER), "--resummarize", str(RECORD / "summary.json"),
         "--out", str(out)],
        capture_output=True, text=True, check=False, cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode == 0, proc.stderr
    got = json.loads(out.read_text())
    committed = json.loads((RECORD / "resummarized.json").read_text())
    for key in ("dom_best_flip", "random_best_flip", "beats_random_null", "verdict",
                "dom_minus_random_best_toward_gold", "dom_minus_random_best_net",
                "protocol_can_detect", "max_observed_flip_rate"):
        assert got[key] == committed[key], key
    assert got["steering_diff_of_means"] == committed["steering_diff_of_means"]
    assert got["null_random_direction"] == committed["null_random_direction"]
    assert got["resummarize"]["cells_unchanged"] is True
    assert got["resummarize"]["source_sha256"] == committed["resummarize"]["source_sha256"]
