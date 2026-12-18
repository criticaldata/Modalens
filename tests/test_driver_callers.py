"""Every committed driver has a committed caller (#458).

Nine of the MIMIC control-matrix drivers under ``scripts/`` were run by hand and had no
launcher, test or other script invoking them, so nothing in CI would notice if one stopped
parsing or importing. This gives each of them a caller. It asserts only that the committed
form starts and describes itself; it does not claim to regenerate the bundles those drivers
produced, which is the other half of #458 and needs the stores on the cluster.

The four VQA-RAD drivers folded into #458 from #435 get the stronger check. Each has a
committed record whose invocation is known (the record's ``command`` field, or its
``method``/``environment`` entry plus the driver's own defaults), so these tests drive every
driver with exactly that recorded flag set and pin the launcher that reproduces it,
``slurm/68-vqarad-uncalled-drivers-458.sh``. The paths point at an empty temporary
directory: the driver must accept the flags and fail on the missing input, never on the
argument parser. A renamed flag fails here instead of quietly orphaning the record.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

UNCALLED_DRIVERS = [
    "combine_modality_ablation",
    "mimic_human_validation_sheet",
    "run_condition_accuracy_tiers",
    "summarize_binary_vs_multilabel",
    "summarize_equity_subgroups",
    "summarize_full_pool_cis",
    "summarize_lens_agreement",
    "summarize_swap_source_comparison",
    "summarize_view_position_robustness",
]

VQARAD_DRIVERS = [
    "vqarad_lane",
    "vqarad_pool_comparison",
    "vqarad_pool_relaxation",
    "vqarad_relaxed_pool",
]

CPU_LAUNCHER = REPO / "slurm" / "68-vqarad-uncalled-drivers-458.sh"
STORE_LAUNCHER = REPO / "slurm" / "69-vqarad-cache-stores-458.sh"

# The recorded invocation per VQA-RAD driver. ``args`` and ``env`` are what the record ran
# with, ``{tmp}`` standing in for the paths that lived on the brev box; ``tokens`` must all sit
# on the launcher line that calls the driver, so the launcher cannot drift from the record.
RECORDED_INVOCATIONS = {
    "vqarad_lane": {
        # 20260812T045156Z-vqarad-tunedlens-headline-252-seed0: VQARAD_CACHE=<store> vqarad_lane.py
        # 20260803T141504Z-vqarad-lane-cache-analyses-seed0: bare, the default store path
        "args": [],
        "env": {"VQARAD_CACHE": "{tmp}/vqarad_logit_full.npz"},
        "tokens": ["VQARAD_CACHE=", "scripts/vqarad_lane.py"],
    },
    "vqarad_pool_comparison": {
        # 20260805T064846Z-vqarad-pool-comparison-338, method.comparison
        "args": ["--shipped", "{tmp}/vqarad_logit_full.npz",
                 "--relaxed", "{tmp}/vqarad_relaxed_logit_full.npz",
                 "--out", "{tmp}/summary.json"],
        "env": {},
        "tokens": ["scripts/vqarad_pool_comparison.py", "--shipped", "--relaxed", "--out"],
    },
    "vqarad_pool_relaxation": {
        # 20260804T231500Z-vqarad-pool-relaxation-338, environment.driver: bare
        "args": [],
        "env": {},
        "tokens": ["scripts/vqarad_pool_relaxation.py"],
    },
    "vqarad_relaxed_pool": {
        # 20260805T064846Z-vqarad-pool-comparison-338, method.pool_builder, default flag values
        "args": ["--manifest", "{tmp}/manifest.csv", "--pairs", "{tmp}/pairs.json"],
        "env": {},
        "tokens": ["scripts/vqarad_relaxed_pool.py", "--manifest", "--pairs"],
    },
}

# The store chain the two cache-reading drivers depend on, recorded in
# 20260720T124542Z-vqa-rad-logit-lens-415acbf-seed0 (ingest, pair, cache) and named as
# "modalens cache --dataset vqa-rad" by 20260805T064846Z-vqarad-pool-comparison-338.
RECORDED_STORE_CHAIN = [
    ["modalens.cli ingest", "--dataset vqa-rad", "--raw", "--out"],
    ["modalens.cli pair", "--manifest", "--out", "--seed 0", "--no-random-fallback"],
    ["modalens.cli cache", "--dataset vqa-rad", "--pairs", "--out"],
]

MODEL_EXTRAS = ("torch", "transformers", "tuned_lens")
ARGPARSE_REJECTIONS = ("unrecognized arguments", "the following arguments are required",
                       "invalid choice", "expected one argument")


def _run(driver: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    script = REPO / "scripts" / f"{driver}.py"
    assert script.is_file(), f"{script} is gone; drop it from this list or restore it"
    # PYTHONPATH pins the package under test; without it a site-installed modalens would run
    full_env = {**os.environ, **env,
                "PYTHONPATH": f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)}
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=120,
        check=False,
        env=full_env,
    )


def _skip_if_extras_missing(driver: str, proc: subprocess.CompletedProcess) -> None:
    missing = [m for m in MODEL_EXTRAS if f"No module named '{m}'" in proc.stderr]
    if proc.returncode != 0 and missing:
        pytest.skip(f"{driver} needs the model extras ({', '.join(missing)})")


def _launcher_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if not ln.strip().startswith("#")]


@pytest.mark.parametrize("driver", UNCALLED_DRIVERS + VQARAD_DRIVERS)
def test_driver_starts_and_prints_usage(driver: str) -> None:
    proc = _run(driver, ["--help"], {})
    _skip_if_extras_missing(driver, proc)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "usage" in proc.stdout.lower(), proc.stdout[:500]


@pytest.mark.parametrize("driver", VQARAD_DRIVERS)
def test_recorded_invocation_is_still_accepted(driver: str, tmp_path: Path) -> None:
    spec = RECORDED_INVOCATIONS[driver]
    tmp = str(tmp_path)
    args = [a.format(tmp=tmp) for a in spec["args"]]
    env = {k: v.format(tmp=tmp) for k, v in spec["env"].items()}
    # the raw release is never on the test box; point every driver at the empty directory
    env["VQARAD_RAW_ROOT"] = str(tmp_path / "raw")
    proc = _run(driver, args, env)
    _skip_if_extras_missing(driver, proc)
    assert proc.returncode != 2, f"argparse rejected the recorded flag set:\n{proc.stderr[-2000:]}"
    for phrase in ARGPARSE_REJECTIONS:
        assert phrase not in proc.stderr, proc.stderr[-2000:]
    # it got past the parser and failed on the recorded input path, so the flags were honoured
    assert proc.returncode != 0, "a run over an empty directory cannot succeed"
    assert tmp in proc.stderr, f"the recorded path was not what failed:\n{proc.stderr[-2000:]}"


@pytest.mark.parametrize("driver", VQARAD_DRIVERS)
def test_launcher_carries_the_recorded_invocation(driver: str) -> None:
    tokens = RECORDED_INVOCATIONS[driver]["tokens"]
    # the require_scripts guard also names every driver; only python invocations count
    calls = [ln for ln in _launcher_lines(CPU_LAUNCHER)
             if f"scripts/{driver}.py" in ln and "python " in ln]
    assert calls, f"{CPU_LAUNCHER.name} never calls scripts/{driver}.py"
    for call in calls:
        missing = [t for t in tokens if t not in call]
        assert not missing, f"launcher line lacks {missing}: {call}"


def test_store_launcher_carries_the_recorded_cache_chain() -> None:
    lines = _launcher_lines(STORE_LAUNCHER)
    for step in RECORDED_STORE_CHAIN:
        hits = [ln for ln in lines if all(t in ln for t in step)]
        assert hits, f"{STORE_LAUNCHER.name} has no line carrying {step}"


@pytest.mark.parametrize("launcher", [CPU_LAUNCHER, STORE_LAUNCHER])
def test_launcher_parses(launcher: Path) -> None:
    assert launcher.is_file(), launcher
    assert os.access(launcher, os.X_OK), f"{launcher.name} is not executable"
    proc = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True,
                          check=False)
    assert proc.returncode == 0, proc.stderr
