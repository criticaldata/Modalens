"""The repo-wide half of the schema gate (#242).

`test_run_bundle.py` proves the validator is right and that bundles written by
`make_run_bundle.py` pass it. It does not look at the other 100+ committed records, which
is where the drift lives: 2 of 114 validate. These tests pin the ratchet that stops the
number getting worse, and pin that the baseline can only shrink.

Shape tests only, per CONTRIBUTING §3. The corpus assertions run against real records.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_run_records", ROOT / "scripts" / "check_run_records.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

VALID = {
    "schema_version": 1,
    "run_id": "20260811T105315Z-mimic-nonlinear-direction-4cadae9c-seed0",
    "status": "completed",
    "task": "t",
    "started_at": "2026-08-11T06:53:15-04:00",
    "finished_at": None,
    "git_commit": "4cadae9c8781040e0844556599907f28a4c4b2cf",
    "command": ["python3", "x.py"],
    "model": {"name": "m", "revision": "2d3e00e"},
    "method": {"readout": "logits", "lens_checkpoint": None, "lens_checkpoint_sha256": None,
               "prompt_version": "v1", "answer_labels": ["yes", "no"]},
    "dataset": {"name": "d", "source": "s", "manifest_sha256": "a" * 64,
                "pairs_sha256": "a" * 64, "n_cases": 1, "seed": 0, "split_policy": "p"},
    "environment": {"hardware": "h", "gpu_ids": [0], "capture_file": "environment.txt",
                    "capture_sha256": "a" * 64},
    "artifacts": [{"name": "a.json", "path": "a.json", "sha256": "a" * 64,
                   "size_bytes": 1, "committed": True}],
    "metrics": {"x": 1.0},
    "limitations": ["one"],
}


def test_the_corpus_is_at_or_better_than_the_baseline():
    """The gate itself: no committed record fails the schema unless it is grandfathered."""
    result = mod.audit()
    assert result["regressions"] == [], (
        "these run records are not schema-valid and are not grandfathered; write them "
        "with scripts/make_run_bundle.py: " + ", ".join(result["regressions"]))


def test_the_baseline_only_shrinks():
    """A record that has been fixed must leave the list, or the gate keeps excusing it."""
    result = mod.audit()
    assert result["now_valid"] == [], (
        "these baseline entries now validate and must be delisted: "
        + ", ".join(result["now_valid"]))
    assert result["stale"] == [], (
        "these baseline entries name records that are no longer committed: "
        + ", ".join(result["stale"]))


def test_every_baseline_entry_is_a_run_record_under_results():
    for name in mod.read_baseline():
        assert name.startswith("results/") and name.endswith("/run.json"), name


def test_a_new_invalid_record_is_a_regression(tmp_path):
    """The failure #242 asked for: grandfathering the old ones must not excuse a new one."""
    record = dict(VALID)
    del record["git_commit"]
    _write(tmp_path, "results/d/new/run.json", record)
    _write(tmp_path, "results/d/old/run.json", {"schema_version": 1})
    baseline = _grandfather(tmp_path, "results/d/old/run.json")

    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["regressions"] == ["results/d/new/run.json"]
    assert result["now_valid"] == [] and result["stale"] == []
    assert result["worsened"] == []


def test_a_grandfathered_record_may_not_break_a_new_rule(tmp_path):
    """A path-only baseline froze nothing: a listed record could pick up any number of
    further violations and the gate stayed green."""
    _write(tmp_path, "results/d/old/run.json", dict(VALID, model={}))
    baseline = _grandfather(tmp_path, "results/d/old/run.json")
    _write(tmp_path, "results/d/old/run.json", dict(VALID, model={}, git_commit="4cadae9"))

    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["worsened"] == ["results/d/old/run.json"]
    assert _run(tmp_path, baseline) == 1
    assert _run(tmp_path, baseline, "--update-baseline") == 1


def test_more_of_the_same_violation_is_worsened_not_unchanged(tmp_path):
    """The gap #442 review found: array indices are dropped so multiplicity was too, and
    one bad artifact vs three both fingerprinted identically. Reordering which artifact is
    bad, with the count unchanged, must stay stable rather than false-flagging."""
    def with_bad_artifacts(bad_at: set[int]):
        rec = dict(VALID)
        rec["artifacts"] = [dict(VALID["artifacts"][0], name=f"a{i}",
                                 sha256="not-a-sha" if i in bad_at else "a" * 64)
                            for i in range(3)]
        return rec

    _write(tmp_path, "results/d/old/run.json", with_bad_artifacts({0}))
    baseline = _grandfather(tmp_path, "results/d/old/run.json")

    _write(tmp_path, "results/d/old/run.json", with_bad_artifacts({1}))
    assert mod.audit(root=tmp_path, baseline_path=baseline)["worsened"] == []

    _write(tmp_path, "results/d/old/run.json", with_bad_artifacts({0, 1, 2}))
    assert mod.audit(root=tmp_path, baseline_path=baseline)["worsened"] == [
        "results/d/old/run.json"]


def test_fewer_of_the_same_violation_is_improved_not_worsened(tmp_path):
    """`foo` and `foo×3` are unrelated strings to a plain set, so dropping from three bad
    artifacts to two swapped one unrecognized key for another and was flagged worsened
    even though it is progress on the same debt."""
    def with_bad_artifacts(bad_at: set[int]):
        rec = dict(VALID)
        rec["artifacts"] = [dict(VALID["artifacts"][0], name=f"a{i}",
                                 sha256="not-a-sha" if i in bad_at else "a" * 64)
                            for i in range(3)]
        return rec

    _write(tmp_path, "results/d/old/run.json", with_bad_artifacts({0, 1, 2}))
    baseline = _grandfather(tmp_path, "results/d/old/run.json")

    _write(tmp_path, "results/d/old/run.json", with_bad_artifacts({0, 1}))
    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["improved"] == ["results/d/old/run.json"]
    assert result["worsened"] == []
    assert _run(tmp_path, baseline) == 0


def test_a_grandfathered_record_breaking_fewer_rules_is_not_a_failure(tmp_path):
    """Progress on old debt is reported so the entry can be refreshed, not punished."""
    _write(tmp_path, "results/d/old/run.json", dict(VALID, model={}, git_commit="4cadae9"))
    baseline = _grandfather(tmp_path, "results/d/old/run.json")
    _write(tmp_path, "results/d/old/run.json", dict(VALID, model={}))

    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["improved"] == ["results/d/old/run.json"]
    assert result["worsened"] == [] and result["now_valid"] == []
    assert _run(tmp_path, baseline) == 0


def test_worsening_from_one_missing_field_to_two_is_caught(tmp_path):
    """The exact regression #442 review flagged: `required` reports at the object's path,
    not the property's, so a record missing only `model.name` and one missing both
    `model.name` and `model.revision` both read as `model:required` unless the property
    name is folded into the key."""
    one_missing = dict(VALID, model={"revision": VALID["model"]["revision"]})
    _write(tmp_path, "results/d/old/run.json", one_missing)
    baseline = _grandfather(tmp_path, "results/d/old/run.json")
    _write(tmp_path, "results/d/old/run.json", dict(VALID, model={}))

    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["worsened"] == ["results/d/old/run.json"]


def test_a_fixed_record_must_be_delisted(tmp_path):
    _write(tmp_path, "results/d/fixed/run.json", {"schema_version": 1})
    baseline = _grandfather(tmp_path, "results/d/fixed/run.json")
    _write(tmp_path, "results/d/fixed/run.json", VALID)

    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["now_valid"] == ["results/d/fixed/run.json"]


def test_a_deleted_record_must_be_delisted(tmp_path):
    _write(tmp_path, "results/d/kept/run.json", VALID)
    baseline = tmp_path / "baseline.txt"
    mod.write_baseline({"results/d/gone/run.json": {"<root>:required"}}, baseline)

    result = mod.audit(root=tmp_path, baseline_path=baseline)
    assert result["stale"] == ["results/d/gone/run.json"]


def test_update_baseline_refuses_to_grandfather_a_new_failing_record(tmp_path):
    """The laundering path: without this, the remediation advice printed on failure is
    "run --update-baseline", which excuses exactly the record the gate just caught."""
    record = dict(VALID)
    del record["git_commit"]
    _write(tmp_path, "results/d/new/run.json", record)
    baseline = tmp_path / "baseline.txt"
    mod.write_baseline({}, baseline)

    assert _run(tmp_path, baseline, "--update-baseline") == 1
    assert mod.read_baseline(baseline) == {}


def test_update_baseline_shrinks_once_the_record_is_fixed(tmp_path):
    _write(tmp_path, "results/d/fixed/run.json", {"schema_version": 1})
    baseline = _grandfather(tmp_path, "results/d/fixed/run.json")
    _write(tmp_path, "results/d/fixed/run.json", VALID)

    assert _run(tmp_path, baseline, "--update-baseline") == 0
    assert mod.read_baseline(baseline) == {}


def test_bootstrap_only_writes_when_no_baseline_exists(tmp_path):
    _write(tmp_path, "results/d/old/run.json", {"schema_version": 1})
    baseline = tmp_path / "baseline.txt"

    assert _run(tmp_path, baseline, "--bootstrap") == 0
    assert list(mod.read_baseline(baseline)) == ["results/d/old/run.json"]
    assert _run(tmp_path, baseline, "--bootstrap") == 1


def test_a_comment_line_is_not_read_as_a_record(tmp_path):
    """An indented note in a hand-edited baseline would otherwise become a phantom entry
    and fail the gate as a record that is no longer committed."""
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("# a note\n  # an indented note\n\nresults/d/a/run.json  <root>:required\n")
    assert mod.read_baseline(baseline) == {"results/d/a/run.json": {"<root>:required"}}


def test_the_gate_validates_against_the_committed_schema_not_a_reimplementation():
    """A record with an empty `model` satisfies a keys-only check and violates the schema,
    which requires name and revision."""
    record = dict(VALID, model={})
    assert any("model" in e for e in mod.schema_errors(record))
    assert mod.schema_errors(VALID) == []


def test_an_unreadable_record_counts_as_invalid_not_as_absent(tmp_path):
    """A record that cannot be parsed must fail loudly; skipping it is how a corrupt
    record passes a gate that only checks what it can read."""
    _init_repo(tmp_path)
    path = tmp_path / "results" / "d" / "broken" / "run.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    _git(tmp_path, "add", "-A")

    assert mod.validate(Path("results/d/broken/run.json"), tmp_path)
    assert mod.audit(root=tmp_path, baseline_path=tmp_path / "none.txt")["regressions"] == [
        "results/d/broken/run.json"]


def _grandfather(root: Path, *names: str) -> Path:
    """Baseline these records with exactly the rules they break right now."""
    baseline = root / "baseline.txt"
    mod.write_baseline({n: set(mod.broken_rules(Path(n), root)) for n in names}, baseline)
    return baseline


def _write(root: Path, relative: str, record: dict) -> None:
    if not (root / ".git").exists():
        _init_repo(root)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    _git(root, "add", "-A")


def _init_repo(root: Path) -> None:
    _git(root, "init", "-q")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def _run(root: Path, baseline: Path, *args: str) -> int:
    """Invoke the gate exactly as CI does, against a throwaway repo."""
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_run_records.py"), *args,
         "--root", str(root), "--baseline", str(baseline)],
        capture_output=True, text=True, check=False).returncode
