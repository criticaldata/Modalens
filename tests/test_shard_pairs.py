"""Pair sharding must partition exactly (EXP-M57 #411).

A shard that drops or duplicates pairs would change the cohort without changing its name,
which is the failure mode #391 documented for rendering conventions. Cheap to pin, so pin it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "shard_pairs", Path(__file__).resolve().parents[1] / "scripts" / "shard_pairs.py")
shard_pairs = importlib.util.module_from_spec(_SPEC)
sys.modules["shard_pairs"] = shard_pairs
_SPEC.loader.exec_module(shard_pairs)


@pytest.mark.parametrize("n_pairs,n_shards", [(3199, 2), (3199, 3), (10, 5), (7, 2), (1, 1)])
def test_shards_partition_exactly(n_pairs, n_shards):
    """Every pair appears exactly once, and concatenation rebuilds the original."""
    pairs = [{"case_id": f"c{i}"} for i in range(n_pairs)]
    shards = shard_pairs.shard_pairs(pairs, n_shards)
    assert len(shards) == n_shards
    flat = [p for shard in shards for p in shard]
    assert flat == pairs, "concatenating shards in order must reproduce the input"
    assert len({p["case_id"] for p in flat}) == n_pairs, "no duplicates"


def test_rejects_more_shards_than_pairs():
    """Silently emitting empty shards would launch GPU jobs with nothing to do."""
    with pytest.raises(ValueError):
        shard_pairs.shard_pairs([{"case_id": "c0"}], 5)


def test_rejects_nonpositive_shard_count():
    with pytest.raises(ValueError):
        shard_pairs.shard_pairs([{"case_id": "c0"}], 0)
