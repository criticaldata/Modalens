"""Commitment definition sensitivity grid (EXP-M52 #406).

The grid decides whether a headline survives its own definitional choices, so the partition
arithmetic has to be right: a case that never crosses threshold carries no depth, and a case
that diverges but never reconverges is mapped to n_layers by convention rather than measured.
Conflating either with a real depth is the layer-0 sentinel trap that has already cost this
project once.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "commitment_definition_sensitivity",
    Path(__file__).resolve().parents[1] / "scripts" / "commitment_definition_sensitivity.py")
grid = importlib.util.module_from_spec(_SPEC)
sys.modules["commitment_definition_sensitivity"] = grid
_SPEC.loader.exec_module(grid)


def _case(kind: str, n_layers: int = 8):
    """(concordant, discordant) for one case of the given partition class."""
    con = np.tile(np.array([0.9, 0.1], dtype=np.float32), (n_layers, 1))
    dis = np.zeros_like(con)
    for lay in range(n_layers):
        if kind == "never":
            dis[lay] = [0.9, 0.1]                                  # never diverges
        elif kind == "apart":
            dis[lay] = [0.9, 0.1] if lay == 0 else [0.1, 0.9]      # diverges, never returns
        else:
            dis[lay] = [0.9, 0.1] if (lay == 0 or lay >= 4) else [0.1, 0.9]
    return con, dis


def _stack(kinds: list[str], n_layers: int = 8):
    pairs = [_case(k, n_layers) for k in kinds]
    return (np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]))


def test_partition_classes_are_counted_separately():
    con, dis = _stack(["never", "apart", "recon", "recon"])
    cell = grid.score_cell(con, dis, as_logits=False, metric="tv", threshold=0.05)
    assert cell["never_diverged_rate"] == 0.25, "a never-diverged case carries no depth"
    assert cell["still_apart_rate"] == 0.25, "still-apart is mapped, not measured"
    assert cell["reconverged_rate"] == 0.5
    # only the three that diverged contribute a depth; the never-diverged one must not
    assert cell["n_with_a_depth"] == 3


def test_all_never_diverged_yields_no_median():
    """With nothing above threshold there is no commitment layer to report at all."""
    con, dis = _stack(["never", "never"])
    cell = grid.score_cell(con, dis, as_logits=False, metric="tv", threshold=0.05)
    assert cell["median_commitment_layer"] is None
    assert cell["n_with_a_depth"] == 0
    assert cell["never_diverged_rate"] == 1.0


def test_all_still_apart_saturates_the_median():
    """The #410 failure mode: every case mapped to n_layers pins the median at the ceiling."""
    con, dis = _stack(["apart", "apart", "apart"], n_layers=8)
    cell = grid.score_cell(con, dis, as_logits=False, metric="tv", threshold=0.05)
    assert cell["median_commitment_layer"] == 8
    assert cell["median_saturated"] is True
    assert cell["still_apart_rate"] == 1.0


def test_raising_the_threshold_cannot_increase_divergent_cases():
    """Monotonicity: a stricter threshold can only move cases INTO never-diverged."""
    con, dis = _stack(["recon", "apart", "never", "recon"])
    low = grid.score_cell(con, dis, as_logits=False, metric="tv", threshold=0.01)
    high = grid.score_cell(con, dis, as_logits=False, metric="tv", threshold=0.9)
    assert high["never_diverged_rate"] >= low["never_diverged_rate"]


def test_every_metric_in_the_grid_has_a_threshold_range():
    """kl is unbounded in nats while tv/js/cosine are in [0,1], so a shared sweep is wrong."""
    from modalens.trajectory import DIVERGENCE_METRICS

    assert set(grid.THRESHOLD_GRID) == set(DIVERGENCE_METRICS)
    assert max(grid.THRESHOLD_GRID["kl"]) > max(grid.THRESHOLD_GRID["tv"])
