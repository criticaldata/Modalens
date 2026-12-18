"""The enforcing check behind ``schemas/run.schema.json``.

CONTRIBUTING states every ``run.json`` must validate against the schema, and nothing enforced
it, so 1 of 24 committed records actually did. These tests pin the validator, and pin that our
own bundles pass it, so the convention cannot drift back to zero silently.

The validator is the schema itself now, so these assertions name the field and the rule
rather than the wording of a message this repo no longer writes.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "make_run_bundle", ROOT / "scripts" / "make_run_bundle.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

import runrecord

SHA = "a" * 64
def own_bundles():
    """Every bundle written by ``make_run_bundle.py``, discovered rather than listed.

    Found by the marker line the generator writes into ``environment.txt``. A contributor
    bundle happens to carry a schema-conformant ``run_id`` too, so matching on that would
    pull in records written long before this enforcement existed. Discovery also keeps this
    test from conflicting across the stacked branches, each of which adds a bundle.
    """
    found = []
    for env in sorted((ROOT / "results").rglob("environment.txt")):
        if mod.GENERATOR_MARKER in env.read_text() and (env.parent / "run.json").is_file():
            found.append(env.parent / "run.json")
    return found


def _valid_record():
    return {
        "schema_version": 1,
        "run_id": "20260811T105315Z-mimic-nonlinear-direction-4cadae9c-seed0",
        "status": "completed",
        "task": "t",
        "started_at": "2026-08-11T06:53:15-04:00",
        "finished_at": None,
        "git_commit": "4cadae9c8781040e0844556599907f28a4c4b2cf",
        "command": ["python3", "x.py"],
        "model": {"name": "m", "revision": "2d3e00e"},
        "method": {"readout": "logits", "lens_checkpoint": None,
                   "lens_checkpoint_sha256": None, "prompt_version": "v1",
                   "answer_labels": ["yes", "no"]},
        "dataset": {"name": "d", "source": "s", "manifest_sha256": SHA, "pairs_sha256": SHA,
                    "n_cases": 1, "seed": 0, "split_policy": "p"},
        "environment": {"hardware": "h", "gpu_ids": [0], "capture_file": "environment.txt",
                        "capture_sha256": SHA},
        "artifacts": [{"name": "a.json", "path": "a.json", "sha256": SHA, "size_bytes": 1,
                       "committed": True}],
        "metrics": {"x": 1.0, "ok": True},
        "limitations": ["one"],
    }


def test_a_well_formed_record_validates():
    assert mod.validate_run_record(_valid_record()) == []


def test_dataset_split_is_a_schema_legal_provenance_field():
    rec = _valid_record()
    rec["dataset"]["split"] = "test"
    assert mod.validate_run_record(rec) == []


def test_a_validated_signoff_is_refused_unless_the_record_clears_the_gate():
    rec = _valid_record()
    rec["metrics"] = {"confirmatory_eligibility": "validated"}
    with pytest.raises(SystemExit, match="dataset.split is missing"):
        mod.refuse_unearned_signoff(rec)
    rec["dataset"]["split"] = "test"
    mod.refuse_unearned_signoff(rec)
    rec["limitations"] = ["DO NOT QUOTE: single seed"]
    with pytest.raises(SystemExit, match="do not quote"):
        mod.refuse_unearned_signoff(rec)


def test_a_record_without_the_signoff_is_not_gated_at_bundle_time():
    mod.refuse_unearned_signoff(_valid_record())


def _rejects(rec, where: str, rule: str) -> bool:
    """One violation, named by where it is and which schema rule it broke."""
    return f"{where}:{rule}" in runrecord.violation_keys(rec)


def test_a_friendly_extra_key_is_rejected():
    """The failure mode that makes 23 of 24 committed records invalid."""
    rec = _valid_record()
    rec["headline"] = "a nice summary"
    assert _rejects(rec, "<root>", "additionalProperties")


def test_nested_metrics_are_rejected():
    rec = _valid_record()
    rec["metrics"]["nested"] = {"point": 0.5}
    assert _rejects(rec, "metrics.nested", "type")


def test_method_cannot_carry_free_form_keys():
    rec = _valid_record()
    rec["method"]["pool_builder"] = "scripts/x.py"
    assert _rejects(rec, "method", "additionalProperties")


def test_short_git_commit_is_rejected():
    rec = _valid_record()
    rec["git_commit"] = "4cadae9"
    assert _rejects(rec, "git_commit", "pattern")


def test_run_id_must_match_the_schema_pattern():
    rec = _valid_record()
    rec["run_id"] = "20260811-nonlinear"
    assert _rejects(rec, "run_id", "pattern")


def test_a_malformed_timestamp_is_rejected():
    """`format` is an annotation unless a checker is wired in, and that checker can only
    read date-time when rfc3339-validator is installed. Both halves fail open."""
    rec = _valid_record()
    rec["started_at"] = "soon"
    assert _rejects(rec, "started_at", "format")


def test_a_missing_timestamp_is_rejected():
    """What the bundle wrote with no --jobs and no --started-at."""
    rec = _valid_record()
    rec["started_at"] = None
    assert _rejects(rec, "started_at", "type")


def test_a_commit_authored_after_the_run_postdates_it():
    """The 9f9bda0f case (#457): run finished 2026-08-06, commit authored 2026-08-19."""
    finished = "2026-08-06T05:15:17-04:00"
    authored_aug_19 = 1787140966  # 2026-08-19T12:02:46Z
    assert mod.commit_postdates_run(authored_aug_19, finished)


def test_a_commit_authored_before_the_run_does_not_postdate_it():
    """Author date survives rebase, so a pre-run commit merged late must stay legal."""
    finished = "2026-08-06T05:15:17-04:00"
    authored_aug_05 = 1785920400  # 2026-08-05T09:00:00Z
    assert not mod.commit_postdates_run(authored_aug_05, finished)


def test_postdating_respects_the_finished_at_utc_offset():
    """05:15 at -04:00 is 09:15Z; a commit at 09:00Z the same day is still before it."""
    finished = "2026-08-06T05:15:17-04:00"
    same_day_0900z = 1786006800  # 2026-08-06T09:00:00Z
    same_day_0930z = 1786008600  # 2026-08-06T09:30:00Z
    assert not mod.commit_postdates_run(same_day_0900z, finished)
    assert mod.commit_postdates_run(same_day_0930z, finished)


def test_missing_one_required_field_is_not_the_same_debt_as_missing_two():
    """`required` fires at the parent's path (`model`, not `model.name`), so a record
    missing only `model.name` and one missing both `model.name` and `model.revision`
    reported identically as `model:required`. A baseline entry for the first would then
    silently grandfather the second too, since the ratchet compares these key sets."""
    one_missing = _valid_record()
    del one_missing["model"]["name"]
    two_missing = _valid_record()
    two_missing["model"] = {}
    assert runrecord.violation_keys(one_missing) == ["model.name:required"]
    assert runrecord.violation_keys(two_missing) == [
        "model.name:required", "model.revision:required"]


def _record_with_bad_artifacts(n: int, bad_at: set[int]):
    rec = _valid_record()
    rec["artifacts"] = [dict(rec["artifacts"][0], name=f"a{i}",
                             sha256="not-a-sha" if i in bad_at else SHA)
                        for i in range(n)]
    return rec


def test_one_bad_artifact_and_three_bad_artifacts_are_not_the_same_debt():
    """Array indices are dropped so `artifacts.0`/`artifacts.1` collapse to one path, and a
    plain set collapsed that further: one bad sha256 and three bad ones both fingerprinted
    as `artifacts.sha256:pattern`, so a grandfathered record could pick up more of the same
    violation with the ratchet reporting no change."""
    one = runrecord.violation_keys(_record_with_bad_artifacts(1, {0}))
    three = runrecord.violation_keys(_record_with_bad_artifacts(3, {0, 1, 2}))
    assert one == ["artifacts.sha256:pattern"]
    assert three == ["artifacts.sha256:pattern×3"]
    assert one != three


def test_reordering_which_artifact_is_bad_does_not_change_the_fingerprint():
    """The count is what matters, not which index broke; index is already dropped."""
    first_bad = runrecord.violation_keys(_record_with_bad_artifacts(3, {0, 1}))
    last_bad = runrecord.violation_keys(_record_with_bad_artifacts(3, {1, 2}))
    assert first_bad == last_bad == ["artifacts.sha256:pattern×2"]


def test_a_numeric_looking_metrics_key_is_not_mistaken_for_an_array_index():
    """`metrics` keys are arbitrary strings, not array positions: a key of `"0"` must stay
    as distinguishable as `"accuracy"` does, not collapse with every other numbered metric
    the way `artifacts.0`/`artifacts.1` are meant to."""
    rec = _valid_record()
    rec["metrics"] = {"0": {"nested": True}, "1": {"nested": True}}
    assert runrecord.violation_keys(rec) == ["metrics.0:type", "metrics.1:type"]


def test_constraints_the_hand_written_validator_never_checked():
    """Duplicate answer labels, a truncated model revision, an empty case count."""
    rec = _valid_record()
    rec["method"]["answer_labels"] = ["yes", "yes"]
    rec["model"]["revision"] = "2d3e"
    rec["dataset"]["n_cases"] = 0
    assert _rejects(rec, "method.answer_labels", "uniqueItems")
    assert _rejects(rec, "model.revision", "minLength")
    assert _rejects(rec, "dataset.n_cases", "minimum")


def test_a_bundle_with_no_job_and_no_start_time_refuses_to_write(tmp_path):
    """sacct has no window without job ids, so the record was written with `started_at`
    of null and a run_id stamped 00000000T000000Z, past a check that never read either."""
    (tmp_path / "manifest.csv").write_text("case_id\n1\n")
    (tmp_path / "pairs.json").write_text("[]\n")
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_run_bundle.py"),
         "--dir", str(tmp_path), "--slug", "smoke-run", "--task", "t",
         "--model", "m", "--revision", "2d3e00e", "--readout", "logit_lens",
         "--prompt-version", "v1", "--answer-labels", "yes", "no",
         "--dataset-name", "d", "--dataset-source", "s",
         "--manifest", str(tmp_path / "manifest.csv"), "--pairs", str(tmp_path / "pairs.json"),
         "--n-cases", "1", "--split-policy", "p", "--command", "python x.py",
         "--limitation", "one"],
        capture_output=True, text=True, check=False)
    assert out.returncode != 0
    assert "--started-at" in out.stderr
    assert not (tmp_path / "run.json").exists()


def test_our_own_committed_bundles_validate():
    bundles = own_bundles()
    if not bundles:
        pytest.skip("no bundles written by make_run_bundle.py on this branch yet")
    for path in bundles:
        errors = mod.validate_run_record(json.loads(path.read_text()))
        assert errors == [], f"{path} is not schema-valid: {errors}"


def test_checksums_match_the_files_on_disk():
    for path in own_bundles():
        d = path.parent
        for line in (d / "checksums.sha256").read_text().strip().splitlines():
            digest, name = line.split("  ", 1)
            assert mod.sha256_file(d / name) == digest, f"{name} does not match its checksum"
