"""Shard merging must refuse to fabricate a cohort (EXP-M57 #411)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from modalens.cache import ReadoutStore

_SPEC = importlib.util.spec_from_file_location(
    "merge_readout_shards",
    Path(__file__).resolve().parents[1] / "scripts" / "merge_readout_shards.py")
merge = importlib.util.module_from_spec(_SPEC)
sys.modules["merge_readout_shards"] = merge
_SPEC.loader.exec_module(merge)


def _shard(tmp_path: Path, name: str, ids: list[str], *, revision: str = "rev0") -> str:
    n = len(ids)
    store = ReadoutStore(
        case_ids=ids,
        concordant=np.zeros((n, 4, 2), dtype=np.float32),
        discordant=np.zeros((n, 4, 2), dtype=np.float32),
        read_layer=41,
        answer_labels=["yes", "no"],
        readout_method="logit_lens",
        model_name="google/gemma-3-27b-it",
        model_revision=revision,
        prompt_version="v1",
    )
    return str(store.save(tmp_path / name))


def test_merge_concatenates_all_cases(tmp_path):
    a = _shard(tmp_path, "a.npz", ["c0", "c1"])
    b = _shard(tmp_path, "b.npz", ["c2", "c3", "c4"])
    merged = merge.merge_stores([a, b])
    assert merged.case_ids == ["c0", "c1", "c2", "c3", "c4"]
    assert merged.concordant.shape[0] == 5


def test_merge_rejects_overlapping_shards(tmp_path):
    """An overlap would double-count those cases in every downstream rate."""
    a = _shard(tmp_path, "a.npz", ["c0", "c1"])
    b = _shard(tmp_path, "b.npz", ["c1", "c2"])
    with pytest.raises(ValueError, match="more than one shard"):
        merge.merge_stores([a, b])


def test_merge_rejects_mismatched_model_revision(tmp_path):
    """Two revisions merged under one name would average two models silently."""
    a = _shard(tmp_path, "a.npz", ["c0"], revision="rev0")
    b = _shard(tmp_path, "b.npz", ["c1"], revision="rev-different")
    with pytest.raises(ValueError, match="provenance differs"):
        merge.merge_stores([a, b])


def test_merge_preserves_provenance(tmp_path):
    a = _shard(tmp_path, "a.npz", ["c0"])
    b = _shard(tmp_path, "b.npz", ["c1"])
    merged = merge.merge_stores([a, b])
    assert merged.model_name == "google/gemma-3-27b-it"
    assert merged.read_layer == 41
