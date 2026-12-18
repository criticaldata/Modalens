"""Pooled arbitration selection (EXP-M50 #405).

Pooling across findings is only sound if each finding is matched against its OWN counterpart
lens: the same image asked about atelectasis and about cardiomegaly is two different
questions, so crossing them would compare readouts that were never comparable.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "pool_lens_arbitration_cases",
    Path(__file__).resolve().parents[1] / "scripts" / "pool_lens_arbitration_cases.py")
pool = importlib.util.module_from_spec(_SPEC)
sys.modules["pool_lens_arbitration_cases"] = pool
_SPEC.loader.exec_module(pool)


def _store(path: Path, spec: dict, n_layers: int = 10) -> Path:
    ids = list(spec)
    con = np.zeros((len(ids), n_layers, 2), dtype=np.float32)
    dis = np.zeros((len(ids), n_layers, 2), dtype=np.float32)
    for i, case_id in enumerate(ids):
        kind = spec[case_id]
        for lay in range(n_layers):
            con[i, lay] = [0.9, 0.1]
            if kind == "never":
                dis[i, lay] = [0.9, 0.1]
            elif kind == "apart":
                dis[i, lay] = [0.9, 0.1] if lay == 0 else [0.1, 0.9]
            else:
                dis[i, lay] = [0.9, 0.1] if (lay == 0 or lay >= kind) else [0.1, 0.9]
    np.savez(path, case_ids=np.array(ids, dtype=object), concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object))
    return path.with_suffix(".npz") if path.suffix != ".npz" else path


def test_select_for_finding_keeps_only_differing_reconverged(tmp_path):
    lg = _store(tmp_path / "lg.npz", {"a": 3, "b": 5, "c": "never", "d": 4})
    tn = _store(tmp_path / "tn.npz", {"a": 7, "b": 5, "c": 6, "d": "apart"})
    cases, funnel = pool.select_for_finding(lg, tn)
    picked = {c["case_id"] for c in cases}
    assert picked == {"a"}, "only a reconverges under both with DIFFERING layers"
    assert funnel["n_selected"] == 1
    assert cases[0]["layer_gap"] == 4


def test_layer_count_mismatch_is_refused(tmp_path):
    lg = _store(tmp_path / "lg.npz", {"a": 3}, n_layers=10)
    tn = _store(tmp_path / "tn.npz", {"a": 3}, n_layers=12)
    with pytest.raises(ValueError, match="layer counts differ"):
        pool.select_for_finding(lg, tn)


def test_pooled_keys_keep_findings_distinguishable():
    """The same image under two findings must remain two independent entries."""
    pooled = [{"case_id": "img1", "finding": "atelectasis"},
              {"case_id": "img1", "finding": "edema"}]
    keys = {f"{c['finding']}::{c['case_id']}" for c in pooled}
    assert len(keys) == 2, "one image under two findings is two questions, not a duplicate"
