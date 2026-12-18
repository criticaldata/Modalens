"""#412: a sharded run and a single run must reach the same numbers.

The 600-case run is the only GPU work on our lane that a reviewer question can force back onto
the cluster, and as one job it uses one of the six GPUs available. Sharding it is only worth
anything if the merged aggregate is identical to the unsharded one, so that is what these tests
pin, on synthetic trajectories rather than on a description of them.

The failure this guards against is the tempting one: each shard aggregating its own slice and
someone averaging the averages. A median of medians is not the median, and an AUROC of AUROCs is
not an AUROC, so the merge re-aggregates over the union of per-case records instead.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "mimic_multilabel_commitment_412", ROOT / "scripts" / "mimic_multilabel_commitment_412.py")
mod = importlib.util.module_from_spec(SPEC)
try:
    SPEC.loader.exec_module(mod)
except Exception as exc:                                        # noqa: BLE001
    pytest.skip(f"driver import needs the model stack: {exc}", allow_module_level=True)


def test_shards_partition_the_cohort_exactly():
    items = list(range(7))
    shards = [mod.shard_of(items, i, 3) for i in range(3)]
    assert sorted(x for s in shards for x in s) == items
    assert sum(len(s) for s in shards) == len(items)
    assert all(len(set(s)) == len(s) for s in shards)
    # a stride, not a block: no shard gets a contiguous run of the ordered cohort
    assert shards[0] == [0, 3, 6]


def test_one_shard_is_the_whole_cohort():
    items = list(range(5))
    assert mod.shard_of(items, 0, 1) == items


def _case(cid: str, div: list[int]) -> dict:
    return {"case_id": cid, "flipped": bool(div[-1] == 1),
            "ml_mean_divergence": float(np.mean(div[:-1])), "divergence": div}


def test_trajectories_rebuild_exactly_from_the_committed_vectors():
    div = [0, 0, 1, 1, 0]
    rebuilt = mod.trajectories_from_per_case({mod.ALL_FINDINGS[0]: [_case("a", div)]})
    traj = rebuilt[mod.ALL_FINDINGS[0]][0]
    assert traj.n_layers == len(div)
    assert list(traj.divergence) == [float(v) for v in div]
    assert traj.commitment_layer == mod.commitment_layer(np.array(div, dtype=float), threshold=0.5)
    assert traj.image_ignoring is True          # last layer agrees, so the answer did not track
    assert traj.case_id.endswith(f"::{mod.ALL_FINDINGS[0]}")


def test_a_record_without_a_trajectory_is_refused_rather_than_guessed():
    with pytest.raises(SystemExit, match="predates the trajectory dump"):
        mod.trajectories_from_per_case(
            {mod.ALL_FINDINGS[0]: [{"case_id": "a", "flipped": True,
                                    "ml_mean_divergence": 0.5}]})


def test_merging_a_case_twice_is_refused(tmp_path):
    rows = {f: [_case("dup", [0, 1, 1])] for f in mod.ALL_FINDINGS}
    a = tmp_path / "x_shard0of2_per_case.json"
    b = tmp_path / "x_shard1of2_per_case.json"
    a.write_text(json.dumps(rows))
    b.write_text(json.dumps(rows))

    class Args:
        from_per_case = [a, b]
        out = tmp_path / "merged.json"
    with pytest.raises(SystemExit, match="already came from another shard"):
        mod.merge_shards(Args())


def _args(tmp_path, **over):
    import argparse
    base = dict(stores_dir=tmp_path / "stores", split="test", variant="27b", sample=6, seed=0,
                max_new_tokens=96, limit=None, model="m", revision="r",
                out=tmp_path / "single.json", shard=0, num_shards=1, from_per_case=None)
    base.update(over)
    return argparse.Namespace(**base)


def test_the_merged_aggregate_equals_the_unsharded_one(tmp_path):
    """The whole point of sharding: same cohort, same numbers, whatever the split."""
    vectors = [[0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 1], [0, 1, 0, 0]]
    rows = {f: [_case(f"c{i}", v) for i, v in enumerate(vectors)] for f in mod.ALL_FINDINGS}

    single = mod.aggregate(mod.trajectories_from_per_case(rows), rows,
                           _args(tmp_path), len(vectors), 0)

    # the same cases, split the way shard_of would split them
    shard_files = []
    for i in range(2):
        part = {f: mod.shard_of(rows[f], i, 2) for f in mod.ALL_FINDINGS}
        path = tmp_path / f"s_shard{i}of2_per_case.json"
        path.write_text(json.dumps(part))
        (tmp_path / f"s_shard{i}of2_meta.json").write_text(json.dumps(
            {"shard": i, "num_shards": 2, "n_sampled": len(part[mod.ALL_FINDINGS[0]]),
             "n_scored": len(part[mod.ALL_FINDINGS[0]]), "n_skipped": 0}))
        shard_files.append(path)

    mod.merge_shards(_args(tmp_path, from_per_case=shard_files, out=tmp_path / "merged.json"))
    merged = json.loads((tmp_path / "merged.json").read_text())

    merged.pop("merged_from")
    # compare after a JSON round trip on both sides: the only difference otherwise is that the
    # in-memory summary holds ALL_FINDINGS as a tuple and the written one as a list
    single = json.loads(json.dumps(single))
    assert merged["n_sampled"] == single["n_sampled"] == len(vectors)
    assert merged["per_finding"] == single["per_finding"]
    assert merged["verdict"] == single["verdict"]
    assert merged == single


def test_a_lost_shard_is_visible_in_the_counts(tmp_path):
    """Merging fewer shards than were launched must not look like a complete run."""
    vectors = [[0, 0, 1, 1], [0, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0]]
    rows = {f: [_case(f"c{i}", v) for i, v in enumerate(vectors)] for f in mod.ALL_FINDINGS}
    part = {f: mod.shard_of(rows[f], 0, 2) for f in mod.ALL_FINDINGS}
    path = tmp_path / "s_shard0of2_per_case.json"
    path.write_text(json.dumps(part))
    (tmp_path / "s_shard0of2_meta.json").write_text(json.dumps(
        {"shard": 0, "num_shards": 2, "n_sampled": 2, "n_scored": 2, "n_skipped": 0}))

    mod.merge_shards(_args(tmp_path, from_per_case=[path], out=tmp_path / "partial.json"))
    partial = json.loads((tmp_path / "partial.json").read_text())
    assert partial["n_sampled"] == 2
    assert partial["per_finding"][mod.ALL_FINDINGS[0]]["n_cases"] == 2
