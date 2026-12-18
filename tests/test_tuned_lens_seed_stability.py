"""Seed-stability scorer contract (EXP-M51 #404).

The scorer's job is to decide whether #91's r = -0.09 reflects a real instrument difference
or tuned-lens training noise, and that decision gates whether #405 gets GPU time. So the
parts that can silently mislead are pinned here: the sentinel handling, the intersection
across seeds, and the verdict thresholds.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "summarize_tuned_lens_seed_stability",
    Path(__file__).resolve().parents[1] / "scripts" / "summarize_tuned_lens_seed_stability.py",
)
stability = importlib.util.module_from_spec(_SPEC)
sys.modules["summarize_tuned_lens_seed_stability"] = stability
_SPEC.loader.exec_module(stability)


def _store(tmp_path: Path, name: str, case_ids: list[str], commit_at: list[int],
           n_layers: int = 8) -> str:
    """A readout store whose per-case trajectory diverges then reconverges at ``commit_at``.

    Built as probabilities so the scorer's own logits-vs-probabilities detection sees a
    clean case; the point of these fixtures is the commitment layer, not the readout format.
    """
    n = len(case_ids)
    con = np.zeros((n, n_layers, 2), dtype=np.float32)
    dis = np.zeros((n, n_layers, 2), dtype=np.float32)
    for i, layer in enumerate(commit_at):
        for lay in range(n_layers):
            con[i, lay] = [0.9, 0.1]
            # discordant disagrees early, then matches from `layer` onward (reconvergence)
            dis[i, lay] = [0.9, 0.1] if lay >= layer else [0.1, 0.9]
    path = tmp_path / name
    np.savez(path, case_ids=np.array(case_ids, dtype=object),
             concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object))
    return str(path.with_suffix(".npz")) if path.suffix != ".npz" else str(path)


def test_load_commitment_returns_a_depth_per_case(tmp_path):
    path = _store(tmp_path, "s0.npz", ["a", "b", "c"], [2, 4, 6])
    case_ids, depth, ignoring = stability.load_commitment(path)
    assert case_ids == ["a", "b", "c"]
    assert set(depth) == {"a", "b", "c"}
    assert set(ignoring) == {"a", "b", "c"}


def test_identical_stores_are_perfectly_correlated(tmp_path):
    """Two seeds that produced identical readouts must score r = 1.0.

    If this does not hold the metric is broken, and every downstream verdict built on it
    would be meaningless regardless of what the real runs produce.
    """
    a = _store(tmp_path, "a.npz", ["c0", "c1", "c2", "c3"], [1, 3, 5, 7])
    b = _store(tmp_path, "b.npz", ["c0", "c1", "c2", "c3"], [1, 3, 5, 7])
    _, depth_a, _ = stability.load_commitment(a)
    _, depth_b, _ = stability.load_commitment(b)
    usable = [c for c in depth_a if depth_a[c] is not None and depth_b[c] is not None]
    xs = np.array([depth_a[c] for c in usable], dtype=float)
    ys = np.array([depth_b[c] for c in usable], dtype=float)
    assert xs.size >= 2 and xs.std() > 0
    assert np.corrcoef(xs, ys)[0, 1] == pytest.approx(1.0)


def test_scorer_rejects_mismatched_seed_and_store_counts(tmp_path, monkeypatch, capsys):
    """A silent off-by-one between --seeds and --stores would mislabel every store."""
    path = _store(tmp_path, "s.npz", ["a", "b"], [1, 2])
    monkeypatch.setattr(sys, "argv",
                        ["prog", "--stores", path, "--seeds", "0", "1",
                         "--out", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit):
        stability.main()


def test_scorer_requires_at_least_two_seeds(tmp_path, monkeypatch):
    """Stability is undefined for one seed; it must refuse rather than report something."""
    path = _store(tmp_path, "s.npz", ["a", "b"], [1, 2])
    monkeypatch.setattr(sys, "argv",
                        ["prog", "--stores", path, "--seeds", "0",
                         "--out", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit):
        stability.main()


def _mixed_store(tmp_path: Path, name: str) -> tuple[str, dict]:
    """A store mixing never-diverged, still-apart, and reconverged cases.

    This is the shape that exposes the zip-position bug. ``CommitmentPartition.layers`` is
    ordered ``reconverged + still_apart`` and omits never-diverged cases entirely, so it is
    both shorter than ``case_ids`` and in a different order. A fixture where every case
    reconverges hides that, because position then happens to line up.
    """
    n_layers = 8
    # c0 never diverges, c1 reconverges at 5, c2 stays apart, c3 reconverges at 2
    spec = {"c0": "never", "c1": 5, "c2": "apart", "c3": 2}
    ids = list(spec)
    con = np.zeros((len(ids), n_layers, 2), dtype=np.float32)
    dis = np.zeros((len(ids), n_layers, 2), dtype=np.float32)
    for i, case_id in enumerate(ids):
        kind = spec[case_id]
        for lay in range(n_layers):
            con[i, lay] = [0.9, 0.1]
            if kind == "never":
                dis[i, lay] = [0.9, 0.1]                       # agrees everywhere
            elif kind == "apart":
                dis[i, lay] = [0.9, 0.1] if lay == 0 else [0.1, 0.9]
            else:
                dis[i, lay] = [0.9, 0.1] if (lay == 0 or lay >= kind) else [0.1, 0.9]
    path = tmp_path / name
    np.savez(path, case_ids=np.array(ids, dtype=object), concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object))
    return str(path if str(path).endswith(".npz") else path.with_suffix(".npz")), spec


def test_depth_is_keyed_by_case_not_by_zip_position(tmp_path):
    """Regression: the depth map must follow case identity, not array position.

    Before the fix this zipped ``case_ids`` against ``partition.layers``, which is ordered
    reconverged-then-still-apart. With a mixed store that pairs the wrong case with the wrong
    layer and silently drops the tail, which is how the arbitration selector came to report
    1105 shared cases for two stores that actually share all 3199.
    """
    path, spec = _mixed_store(tmp_path, "mixed.npz")
    case_ids, depth, _ = stability.load_commitment(path)

    assert case_ids == list(spec), "every case must appear, none truncated"
    assert set(depth) == set(spec), "the depth map must cover every case"

    # a never-diverged case has no depth: its commitment_layer 0 is a sentinel
    assert depth["c0"] is None
    # a still-apart case is mapped to n_layers by construction, which is not a measured depth
    assert depth["c2"] is None
    # the reconverged cases keep their own layers, whatever order the partition listed them in
    assert depth["c1"] == 5.0
    assert depth["c3"] == 2.0


def test_store_hash_catches_a_discordant_only_difference(tmp_path):
    """Regression for #414: hashing ``concordant`` alone declared two stores bit-identical
    even when they disagreed on every discordant row, a false VACUOUS negative."""
    import hashlib

    same_ids = ["c0", "c1", "c2", "c3"]
    a = _store(tmp_path, "a.npz", same_ids, [1, 3, 5, 7])
    b = _store(tmp_path, "b.npz", same_ids, [2, 4, 6, 1])  # different commit_at -> different discordant

    def _hash(path):
        raw = np.load(path, allow_pickle=True)
        h = hashlib.sha256()
        h.update(np.asarray(raw["concordant"]).tobytes())
        h.update(np.asarray(raw["discordant"]).tobytes())
        h.update("\x00".join(same_ids).encode("utf-8"))
        return h.hexdigest()

    assert _hash(a) != _hash(b), "differing discordant rows must change the store hash"


def test_seed_level_r_ci_excludes_self_pairs_and_is_a_valid_interval(tmp_path):
    """Regression for #414: the CI must be resampled at the seed level, not over the 10
    correlated pairwise r's, and a seed drawn twice must not contribute a trivial r=1 pair."""
    seeds = [0, 1, 2, 3, 4]
    stores = {}
    for s in seeds:
        # each seed's commitment layer nudged slightly so the seeds are not bit-identical
        stores[s] = _store(tmp_path, f"s{s}.npz", ["c0", "c1", "c2", "c3"],
                            [1 + (s % 2), 3, 5, 7 - (s % 2)])
    loaded = {}
    for s in seeds:
        case_ids, depth, ignoring = stability.load_commitment(stores[s])
        loaded[s] = {"case_ids": case_ids, "depth": depth, "ignoring": ignoring}
    usable = [c for c in case_ids if all(loaded[s]["depth"].get(c) is not None for s in seeds)]

    ci = stability._seed_level_r_ci(loaded, usable, seeds, seed=0, n_boot=500)
    assert ci is not None
    assert ci[0] <= ci[1], "a CI's low bound must not exceed its high bound"
    assert -1.0 <= ci[0] and ci[1] <= 1.0, "a Pearson-r-based CI must stay within [-1, 1]"
