"""IN-03 #54: runner config/resume contract tests (run anywhere, locally, no GPU).

Pins the resume-detection logic (both the artifact AND the flag must be present to skip a
stage) and the stage-chain invalidation rule (a stage that reruns invalidates resume for
every stage after it, so a later stage never scores stale output against fresh upstream
input). The GPU-dependent stages (cache/probe/eval) are exercised for real on a small
subset via ``slurm/46-run-in03-smoke.sh``, not here -- this project's own testing policy
(CONTRIBUTING.md Sec.3) keeps behavioral/real-data validation out of the tests that must run
anywhere.
"""

from __future__ import annotations

import pytest

yaml = pytest.importorskip("yaml")

from modalens.runner import (  # noqa: E402
    STAGE_RUNNERS,
    _mark_done,
    _stage_flag,
    _stage_ready,
    load_config,
    run_pipeline,
)


def test_load_config_round_trips(tmp_path):
    payload = {"seed": 0, "work_dir": str(tmp_path), "stages": {"pair": {"out": "p.json"}}}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload))
    loaded = load_config(config_path)
    assert loaded == payload


def test_stage_ready_needs_both_flag_and_artifact(tmp_path):
    artifact = tmp_path / "out.json"
    assert not _stage_ready(tmp_path, "pair", artifact)

    artifact.write_text("{}")
    assert not _stage_ready(tmp_path, "pair", artifact)  # flag still missing

    _mark_done(tmp_path, "pair")
    assert _stage_ready(tmp_path, "pair", artifact)

    artifact.unlink()
    assert not _stage_ready(tmp_path, "pair", artifact)  # flag alone is not enough


def test_mark_done_creates_flag_file(tmp_path):
    flag = _stage_flag(tmp_path, "cache")
    assert not flag.exists()
    _mark_done(tmp_path, "cache")
    assert flag.exists()


def test_run_pipeline_rejects_unknown_stage(tmp_path):
    config = {"work_dir": str(tmp_path), "run_stages": ["not-a-real-stage"], "stages": {}}
    with pytest.raises(ValueError, match="unknown stage"):
        run_pipeline(config)


def test_run_pipeline_invalidates_resume_for_downstream_stages(tmp_path, monkeypatch):
    """A stage that reruns (resumed=False) forces every LATER stage to also rerun, even if
    that later stage's own artifact+flag already exist -- otherwise a changed upstream
    input could silently score against stale downstream output.
    """
    calls = []

    def fake_stage(name):
        def _runner(config, work_dir, resume):
            calls.append((name, resume))
            return {"stage": name, "resumed": False}
        return _runner

    monkeypatch.setitem(STAGE_RUNNERS, "pair", fake_stage("pair"))
    monkeypatch.setitem(STAGE_RUNNERS, "cache", fake_stage("cache"))

    config = {
        "work_dir": str(tmp_path),
        "run_stages": ["pair", "cache"],
        "stages": {"pair": {}, "cache": {}},
    }
    run_pipeline(config, resume=True)

    assert calls[0] == ("pair", True)   # first stage may still try to resume
    assert calls[1] == ("cache", False)  # pair didn't resume, so cache must rerun too


def test_run_pipeline_writes_flags_directory(tmp_path, monkeypatch):
    def fake_pair(config, work_dir, resume):
        _mark_done(work_dir, "pair")
        return {"stage": "pair", "resumed": False}

    monkeypatch.setitem(STAGE_RUNNERS, "pair", fake_pair)
    config = {"work_dir": str(tmp_path), "run_stages": ["pair"], "stages": {"pair": {}}}
    results = run_pipeline(config)
    assert results["pair"]["resumed"] is False
    assert (tmp_path / "flags" / "pair.done").exists()
