"""Tests for the #229 commitment-stability driver.

The bug these guard against is the one that actually happened while writing the driver: the
never-diverged cases were folded into the median as "committed at layer 0", which dragged the
atelectasis headline from 62 to 0 and would have reported the exact opposite of the paper's
claim. The partition, not the bootstrap, is the fragile part.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore

_SPEC = importlib.util.spec_from_file_location(
    "commitment_stability",
    Path(__file__).resolve().parents[1] / "scripts" / "commitment_stability.py",
)
commitment_stability = importlib.util.module_from_spec(_SPEC)
sys.modules["commitment_stability"] = commitment_stability
_SPEC.loader.exec_module(commitment_stability)


def _logits(pattern: list[tuple[float, float]]) -> np.ndarray:
    return np.array(pattern, dtype=float)


def _store(concordant: list[np.ndarray], discordant: list[np.ndarray]) -> ReadoutStore:
    return ReadoutStore(
        case_ids=[f"c{i}" for i in range(len(concordant))],
        concordant=np.stack(concordant),
        discordant=np.stack(discordant),
        answer_labels=["yes", "no"],
    )


def test_never_diverged_case_is_excluded_from_the_median_not_counted_as_layer_zero():
    """A case whose trajectories are identical everywhere must not vote 'commits at layer 0'.

    Two cases: one identical throughout (never diverged), one that diverges mid-network and
    reconverges at layer 3. The median over diverged cases must be 3, not 0 or 1.5.
    """
    flat = _logits([(2.0, 0.0)] * 5)
    diverges = _logits([(2.0, 0.0), (2.0, 0.0), (0.0, 2.0), (2.0, 0.0), (2.0, 0.0)])
    store = _store([flat, flat], [flat, diverges])

    commit, diverged, _ = commitment_stability.per_case(store, threshold=0.05, metric="tv")

    assert diverged.tolist() == [False, True]
    assert commit[diverged].tolist() == [3.0]
    assert float(np.median(commit[diverged])) == 3.0


def test_case_still_apart_at_the_output_is_mapped_to_n_layers():
    """commitment_layer returns None for a grounded case; the summarizer convention is n_layers."""
    flat = _logits([(2.0, 0.0)] * 5)
    apart = _logits([(2.0, 0.0), (2.0, 0.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0)])
    store = _store([flat], [apart])

    commit, diverged, ignoring = commitment_stability.per_case(store, threshold=0.05, metric="tv")

    assert diverged.tolist() == [True]
    assert commit.tolist() == [5.0]  # n_layers, i.e. never committed inside the decoder
    assert ignoring.tolist() == [False]  # the answer tracked the image


def test_image_ignoring_tracks_the_final_layer_only():
    """Mid-network divergence with a converged output is still image-ignoring."""
    flat = _logits([(2.0, 0.0)] * 4)
    detour = _logits([(2.0, 0.0), (0.0, 2.0), (0.0, 2.0), (2.0, 0.0)])
    store = _store([flat], [detour])

    _, diverged, ignoring = commitment_stability.per_case(store, threshold=0.05, metric="tv")

    assert diverged.tolist() == [True]
    assert ignoring.tolist() == [True]


def test_median_is_computed_over_diverged_cases_when_they_are_the_minority():
    """The regression case: 3 never-diverged, 1 diverged. Median must follow the diverged one.

    Pooling all four (the original bug) would give a median of 0. This asymmetry is exactly
    the real MIMIC situation, where ~62% of cases never diverge.
    """
    flat = _logits([(2.0, 0.0)] * 5)
    diverges = _logits([(2.0, 0.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0), (2.0, 0.0)])
    store = _store([flat] * 3 + [flat], [flat] * 3 + [diverges])

    commit, diverged, _ = commitment_stability.per_case(store, threshold=0.05, metric="tv")

    assert int(diverged.sum()) == 1
    assert float(np.median(commit[diverged])) == 4.0
    # The pooled median, which the driver must NOT report:
    assert float(np.median(commit)) == 0.0
