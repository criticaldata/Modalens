"""Integration tests on real artifacts (skipped until the data is on the box).

These exercise the pipeline end-to-end on real manifests and real cached readouts.
No synthetic data: if the real files are absent the tests skip. When one of these
surfaces a problem on real data, that is when to request a PR review.
"""

from __future__ import annotations

import numpy as np

from modalens.data import load_cases
from modalens.eval import risk_coverage_curve
from modalens.pairing import build_pairs
from modalens.schema import Condition
from modalens.trajectory import analyze_case


def test_pairing_on_real_manifest(real_manifest):
    cases = load_cases(real_manifest)
    assert len(cases) > 0
    pairs, report = build_pairs(cases, seed=0)
    assert report.n_paired > 0
    for p in pairs:
        assert p.discordant_image_id != p.concordant_image_id
        assert p.image_for(Condition.CONCORDANT) == p.concordant_image_id
        assert p.report  # report preserved across the swap


def test_trajectory_on_real_readouts(real_readouts):
    data = np.load(real_readouts, allow_pickle=True)
    con, dis, ids = data["concordant"], data["discordant"], data["case_ids"]
    assert con.shape == dis.shape and con.ndim == 3  # (n_cases, n_layers, n_classes)
    res = analyze_case(str(ids[0]), con[0], dis[0])
    assert res.n_layers == con.shape[1]
    assert res.divergence.shape == (con.shape[1],)


def test_abstention_aurc_on_real_scores(real_abstention):
    data = np.load(real_abstention)
    rc = risk_coverage_curve(data["confidence"], data["correct"].astype(bool))
    assert 0.0 <= rc.aurc <= 1.0
    assert rc.coverage[-1] == 1.0
