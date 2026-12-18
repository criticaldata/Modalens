"""`build_verdict` must not be able to regenerate the claim the record was corrected away from.

The record was hand-corrected after review: `summary.json` says layer 48 is the observed grid
maximum and states that it does not separate from the deepest real proxy for the commitment
depth. The generator still said the stronger thing, so the next `--rescore` would have quietly
put the overclaim back and undone the correction. Caught by @maximinl on #437.

That is the failure worth a test: not that the current text is right, but that regenerating it
cannot make it wrong again.

Pure `json`, no torch and no stores.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "mimic-cxr" / "407-layer-efficacy" / "summary.json"

OVERSTATED = (
    "NOT the commitment layer",
    "best place to intervene",
    "descriptive label rather than the best",
)


def _sweep():
    # the script imports torch at module level; tests that load it skip on a CPU-only install
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "sweep_mod", ROOT / "scripts" / "mimic_steering_layer_sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def summary():
    if not SUMMARY.is_file():
        pytest.skip(f"{SUMMARY} is not checked out here")
    return json.loads(SUMMARY.read_text())


def test_regenerating_the_verdict_cannot_restore_the_overclaim(summary):
    verdict = _sweep().build_verdict(summary)
    for phrase in OVERSTATED:
        assert phrase not in verdict, f"build_verdict regenerated {phrase!r}"
    assert "OBSERVED GRID MAXIMUM" in verdict
    assert "covers zero" in verdict


def test_the_verdict_reads_the_contrast_rather_than_comparing_layer_indices(summary):
    """Comparing `best['layer']` against the commitment median is what produced the overclaim.

    The median is 62.0, which is `n_layers`: a ceiling sentinel that is never injected. Any
    verdict derived from that comparison is about a layer the grid cannot reach.
    """
    module = _sweep()
    without = {k: v for k, v in summary.items() if k != "best_vs_deepest_layer"}
    verdict = module.build_verdict(without)
    assert "UNTESTED" in verdict, "with no contrast the verdict must decline to claim one"
    for phrase in OVERSTATED:
        assert phrase not in verdict


def test_a_separating_contrast_is_reported_as_separating(summary):
    """The corrected text must still be able to report a real difference when there is one."""
    module = _sweep()
    strong = json.loads(json.dumps(summary))
    strong["best_vs_deepest_layer"].update(
        {"difference": 0.22, "paired_ci95": [0.11, 0.33], "separates": True})
    verdict = module.build_verdict(strong)
    assert "excludes zero" in verdict
    assert "does identify a layer that beats" in verdict

# The two constant tests that were here moved to tests/test_controls.py when #431 landed its own
# name for the shared collapse bar: they belong next to the constants, and keeping a second copy
# beside the script that consumes them is how the two names drifted apart in the first place.
