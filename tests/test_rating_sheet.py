"""Scorer + kappa contract for the #259 rating sheet.

The build half needs the box cache; the scoring half is pure and is where the failure modes that
would silently corrupt an agreement number live, so that is what is pinned here. Kappa itself now
lives in ``modalens.stats`` -- the proxy rater (#280 review) is a second caller.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from modalens.stats import cohens_kappa

_spec = importlib.util.spec_from_file_location(
    "vqarad_rating_sheet", Path(__file__).resolve().parents[1] / "scripts" / "vqarad_rating_sheet.py")
sheet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sheet)


def test_kappa_is_none_only_when_chance_agreement_is_total():
    # both raters constant on the same class -> pe == 1 -> kappa is 0/0. The old code returned 1.0,
    # scoring a rater who wrote "grounded" 52 times as perfect agreement.
    const = np.array([False, False, False, False])
    assert cohens_kappa(const, const) is None
    assert cohens_kappa(~const, ~const) is None
    # one side constant, the other not: pe < 1, so kappa is defined and is 0 (no lift over chance),
    # which must NOT be swallowed as undefined
    assert cohens_kappa(const, np.array([False, False, False, True])) == pytest.approx(0.0)


def test_kappa_matches_the_textbook_value():
    a = np.array([True, True, False, False, True, False])
    b = np.array([True, False, False, False, True, True])
    po = 4 / 6
    pe = (3 / 6) * (3 / 6) + (3 / 6) * (3 / 6)
    assert cohens_kappa(a, b) == pytest.approx((po - pe) / (1 - pe))
    assert cohens_kappa(a, a) == pytest.approx(1.0)


def test_label_parsing_is_strict():
    assert sheet._parse_label("grounded", 0) is False
    assert sheet._parse_label("  Image-Ignoring ", 1) is True
    assert sheet._parse_label("image ignoring", 2) is True
    # a typo must abort rather than silently count as grounded and deflate kappa
    for bad in ("ign", "yes", "1", "groundd"):
        with pytest.raises(SystemExit):
            sheet._parse_label(bad, 3)
