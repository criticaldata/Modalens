"""Arm-C causal-arbitration verdict logic (EXP-M50 #405/#417).

A vs B separating does not by itself show WHICH LENS matters: arm C is a midpoint layer
chosen with no lens at all, so it has to be beaten too, or the effect is explained by layer
position rather than by the lens. This is the regression for #417's finding on the real
confirmatory run: arm C tracked arm B within 0.004 everywhere and overtook it at 0.5x, while
the committed verdict claimed the winning arm "identifies the causally load-bearing
instrument" on an A-vs-B contrast alone.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_SPEC = importlib.util.spec_from_file_location(
    "run_lens_arbitration_steering",
    Path(__file__).resolve().parents[1] / "scripts" / "run_lens_arbitration_steering.py")
steering = importlib.util.module_from_spec(_SPEC)
sys.modules["run_lens_arbitration_steering"] = steering
_SPEC.loader.exec_module(steering)


def _arms(scale: float, *, a_flip: list[bool], b_flip: list[bool],
          c_flip: list[bool], d_flip: list[bool] | None = None) -> dict:
    """One scale's worth of per-case records for arms A/B/C/D, all correct/not-degraded.

    ``c_flip`` may be shorter than ``a_flip``/``b_flip`` (arm C's midpoint layer is sometimes
    undefined, so it can legitimately have fewer scored cases, per the driver's ``lc is None``
    skip); the shared case_ids for C are just its first ``len(c_flip)`` cases.
    """
    n = len(a_flip)
    ids = [f"c{i}" for i in range(n)]
    arms = {arm: defaultdict(list) for arm in ("A", "B", "C", "D")}
    for arm, flips in (("A", a_flip), ("B", b_flip),
                       ("D", d_flip if d_flip is not None else [False] * n)):
        for cid, flipped in zip(ids, flips, strict=True):
            arms[arm][scale].append({
                "finding": "atelectasis", "case_id": cid, "layer": 30,
                "flipped": flipped, "was_correct": True, "now_correct": True,
            })
    for cid, flipped in zip(ids, c_flip, strict=False):
        arms["C"][scale].append({
            "finding": "atelectasis", "case_id": cid, "layer": 20,
            "flipped": flipped, "was_correct": True, "now_correct": True,
        })
    return arms


def test_separating_but_c_wins_does_not_claim_causal_lens(tmp_path):
    """The exact #417 shape: A vs B separates, but C matches/beats the winner B."""
    scale = 0.5
    b_flip = [True] * 30 + [False] * 10           # B flips 75%
    a_flip = [True] * 10 + [False] * 30            # A flips 25% -> B beats A, B is the "winner"
    c_flip = [True] * 32 + [False] * 8              # C flips 80%, at or above B: C is not beaten

    arms = _arms(scale, a_flip=a_flip, b_flip=b_flip, c_flip=c_flip)
    contrasts = steering.ab_contrast(arms, [scale])
    assert contrasts[str(scale)]["separates"], "fixture must actually separate A vs B"

    scored = {arm: {str(scale): steering.score_arm(arms[arm][scale])} for arm in ("A", "D")}
    c_contrasts, verdict = steering.arbitrate_verdict(arms, contrasts, scored, [scale])
    assert c_contrasts[str(scale)]["winner"] == "B"
    assert not c_contrasts[str(scale)]["winner_beats_c"]
    assert "does not establish which lens is causally load-bearing" in verdict
    assert "AND the leading arm beats arm C" not in verdict


def test_separating_and_c_beaten_reports_a_better_injection_point_not_a_causal_lens(tmp_path):
    """Beating arm C warrants a claim about WHERE to inject, not about which lens is causal.

    This test used to assert the verdict said the winner "identifies the causally load-bearing
    instrument". That wording was removed on #417: arm C is scored only where the two lens
    layers are 2 or more apart, so the winner-vs-C contrast runs on a lens-disagreement-selected
    subset while A-vs-B runs on everything, and a contrast between two populations cannot
    support a causal claim about the instrument. The verdict now points the reader at the
    restricted contrast instead.
    """
    scale = 0.5
    b_flip = [True] * 34 + [False] * 6              # B flips 85%
    a_flip = [True] * 6 + [False] * 34              # A flips 15%
    c_flip = [True] * 10 + [False] * 30             # C flips 25%, well below B

    arms = _arms(scale, a_flip=a_flip, b_flip=b_flip, c_flip=c_flip)
    contrasts = steering.ab_contrast(arms, [scale])
    assert contrasts[str(scale)]["separates"]

    scored = {arm: {str(scale): steering.score_arm(arms[arm][scale])} for arm in ("A", "D")}
    c_contrasts, verdict = steering.arbitrate_verdict(arms, contrasts, scored, [scale])
    assert c_contrasts[str(scale)]["winner"] == "B"
    assert c_contrasts[str(scale)]["winner_beats_c"]
    assert "identifies the causally load-bearing instrument" not in verdict
    assert "better injection point" in verdict
    assert "arm-C population" in verdict


def test_one_of_three_scales_does_not_survive_multiplicity(tmp_path):
    """A single scale clearing at nominal alpha out of three is not a result.

    Three scales tested at nominal 95% produce one "significant" cell about as often as not.
    The driver now runs Benjamini-Hochberg across the scale family and the verdict reads the
    corrected flag, so a nominal-only win lands in its own SUGGESTIVE ONLY branch rather than
    being folded into the strong one. Raised by @duckyquang on #417.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    scales = [0.125, 0.25, 0.5]
    n = 400
    arms = {arm: {} for arm in ("A", "B", "C", "D")}
    for i, scale in enumerate(scales):
        # B beats A everywhere so the A-vs-B contrast separates at all three scales,
        # but C tracks B closely, with only the middle scale nudged enough to clear nominally
        edge = 0.05 if i == 1 else 0.0
        a = list(rng.random(n) < 0.20)
        b = list(rng.random(n) < 0.60)
        c = list(rng.random(n) < (0.60 - edge))
        merged = _arms(scale, a_flip=a, b_flip=b, c_flip=c)
        for arm in ("A", "B", "C", "D"):
            arms[arm][scale] = merged[arm][scale]

    contrasts = steering.ab_contrast(arms, scales)
    scored = {arm: {str(s): steering.score_arm(arms[arm][s]) for s in scales}
              for arm in ("A", "D")}
    c_contrasts, verdict = steering.arbitrate_verdict(arms, contrasts, scored, scales)

    # every scale carries both the raw and the corrected p-value
    for s in scales:
        cell = c_contrasts[str(s)]
        assert "p_two_sided" in cell, "a p-value is needed before BH can be applied"
        assert "p_adjusted_bh" in cell, "the scale family must be corrected"
        assert cell["p_adjusted_bh"] >= cell["p_two_sided"], "BH cannot make a p-value smaller"
        assert "winner_beats_c_bh" in cell

    # and the verdict never claims the strong reading off an uncorrected single cell
    nominal = [s for s in scales if c_contrasts[str(s)]["winner_beats_c"]]
    corrected = [s for s in scales if c_contrasts[str(s)]["winner_beats_c_bh"]]
    assert set(corrected) <= set(nominal), "BH must only ever remove cells, never add them"
    if nominal and not corrected:
        assert "SUGGESTIVE ONLY" in verdict
        assert "not after benjamini-hochberg" in verdict.lower()


def test_too_few_paired_c_cases_is_reported_not_silently_dropped():
    """When C has almost no overlap with the winner, that must show up explicitly."""
    scale = 0.5
    arms = _arms(scale, a_flip=[False, True], b_flip=[True, True], c_flip=[True])
    contrasts = steering.ab_contrast(arms, [scale])
    c_contrasts, _ = steering.arbitrate_verdict(arms, contrasts, {"A": {}, "D": {}}, [scale])
    assert c_contrasts[str(scale)]["winner_beats_c"] is False
    assert c_contrasts[str(scale)]["note"] == "too few paired C cases"
