"""The #404 record has to describe the cohort it actually ran on.

Five provenance defects, none of which changed a measurement, and all of which made the record
say something untrue about the run. The one worth naming is the cohort hashes: they were
`mimic_test.csv` and `mimic_test.json`, the whole MIMIC test split, while the run used the
3199-case atelectasis cohort. Both records in this stack now agree, and #403 is the cross-check.

Caught by @maximinl on #414. Pure `json` and `hashlib`, no torch and no stores.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "mimic-cxr" / "404-tuned-lens-seed-stability"
SIBLING = ROOT / "results" / "mimic-cxr" / "403-residual-overflow-audit" / "run.json"

# Recomputed from the files on 2026-09-03, not copied from another record:
#   manifests/mimic_test_atelectasis.csv -> 073590c2...   (the 3199-case cohort)
#   pairs/mimic_test_atelectasis.json    -> e5b6b6c4...
#   manifests/mimic_test.csv             -> c8faf48d...   (the WHOLE test split)
#   pairs/mimic_test.json                -> 35a7fd76...
COHORT_MANIFEST = "073590c2edef8e2f006b2da355bceecdeebdbc2ff3fbf69ba8c40b15f3ca77b2"
COHORT_PAIRS = "e5b6b6c4cd6f3ed5e9bb3eed4eb5872beb35d2bbb732aa8ec96d336f07efd1b5"
WHOLE_SPLIT = ("c8faf48d38e2c62b7ac631d4022ce4c1103b7a5bd240eabc4ef6d6861fdb1885",
               "35a7fd765eb810a33817d00d43c032a717be6906c701e643ef2d990785a010d8")


@pytest.fixture(scope="module")
def record():
    path = BUNDLE / "run.json"
    if not path.is_file():
        pytest.skip(f"{path} is not checked out here")
    return json.loads(path.read_text())


def test_the_cohort_hashes_are_the_cohort_and_not_the_whole_split(record):
    assert record["dataset"]["manifest_sha256"] == COHORT_MANIFEST
    assert record["dataset"]["pairs_sha256"] == COHORT_PAIRS
    for wrong in WHOLE_SPLIT:
        assert wrong not in json.dumps(record["dataset"])


def test_the_sibling_record_in_this_stack_agrees(record):
    """Two records describing one cohort with different hashes is the failure to prevent."""
    if not SIBLING.is_file():
        pytest.skip("#403's record is not checked out here")
    sibling = json.loads(SIBLING.read_text())["dataset"]
    assert sibling["manifest_sha256"] == record["dataset"]["manifest_sha256"]
    assert sibling["pairs_sha256"] == record["dataset"]["pairs_sha256"]
    assert sibling["n_cases"] == record["dataset"]["n_cases"]


def test_the_dataset_block_validates_against_the_committed_schema(record):
    """`n_cases_with_depth_every_seed` lived here, and the schema forbids extra keys."""
    schema = json.loads((ROOT / "schemas" / "run.schema.json").read_text())
    spec = schema["properties"]["dataset"]
    assert spec["additionalProperties"] is False
    assert not set(record["dataset"]) - set(spec["properties"])
    assert not [k for k in spec["required"] if k not in record["dataset"]]


def test_the_depth_denominator_kept_a_home(record):
    """Removing it from `dataset` must not lose it; 1531 is a reported denominator."""
    assert record["metrics"]["n_cases_with_depth_every_seed"] == 1531
    assert "1531" in record["dataset"]["split_policy"]


def test_the_command_is_runnable_rather_than_abbreviated(record):
    """It carried a literal '...' in place of three store paths."""
    command = record["command"]
    assert "..." not in command
    stores = [c for c in command if c.endswith(".npz")]
    assert len(stores) == 5, stores
    assert len({Path(s).name for s in stores}) == 5


def test_the_job_ids_are_in_the_record_not_only_in_a_commit_message(record):
    # #467 moved the ids out of environment.slurm_job_ids because the schema closes the
    # environment object; they live in the hardware string now. The invariant this test
    # exists for is that both ids are IN the record, wherever the schema lets them sit.
    blob = json.dumps(record["environment"])
    assert "19759078" in blob and "19759273" in blob


def test_every_artifact_hash_matches_the_file_and_the_checksum_file(record):
    checks = {}
    for line in (BUNDLE / "checksums.sha256").read_text().splitlines():
        digest, _, name = line.partition("  ")
        checks[name] = digest
    for artifact in record["artifacts"]:
        path = BUNDLE / Path(artifact["path"]).name
        if not path.is_file():
            continue
        blob = path.read_bytes()
        assert artifact["sha256"] == hashlib.sha256(blob).hexdigest(), artifact["name"]
        assert artifact["size_bytes"] == len(blob), artifact["name"]
        assert checks.get(path.name) == artifact["sha256"], artifact["name"]
