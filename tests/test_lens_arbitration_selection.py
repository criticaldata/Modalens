"""Arbitration case selection (EXP-M50 #405).

The selector decides which cases get GPU time, so a silent error here spends the budget on
the wrong set. The specific bug this guards is the one that actually occurred: mapping
commitment layers by array position rather than by case identity.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "select_lens_arbitration_cases",
    Path(__file__).resolve().parents[1] / "scripts" / "select_lens_arbitration_cases.py")
select = importlib.util.module_from_spec(_SPEC)
sys.modules["select_lens_arbitration_cases"] = select
_SPEC.loader.exec_module(select)


def _store(tmp_path: Path, name: str, spec: dict, n_layers: int = 10) -> str:
    """spec maps case_id -> 'never' | 'apart' | int reconvergence layer."""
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
    path = tmp_path / name
    np.savez(path, case_ids=np.array(ids, dtype=object), concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object))
    return str(path if str(path).endswith(".npz") else path.with_suffix(".npz"))


def test_commitment_is_keyed_by_case_not_position(tmp_path):
    """Regression: partition.layers is reconverged-then-still-apart, not case order."""
    spec = {"c0": "never", "c1": 6, "c2": "apart", "c3": 3}
    depth, n_layers = select.commitment_by_case(_store(tmp_path, "s.npz", spec))
    assert n_layers == 10
    assert set(depth) == set(spec), "no case may be dropped by truncation"
    assert depth["c0"] is None, "never-diverged carries the layer-0 sentinel, not a depth"
    assert depth["c2"] is None, "still-apart is mapped to n_layers, not a measured depth"
    assert depth["c1"] == 6
    assert depth["c3"] == 3


def test_only_reconverged_cases_are_eligible(tmp_path):
    """A store where nothing reconverges yields no arbitration cases at all."""
    spec = {"c0": "never", "c1": "apart", "c2": "apart"}
    depth, _ = select.commitment_by_case(_store(tmp_path, "s.npz", spec))
    assert all(v is None for v in depth.values())
