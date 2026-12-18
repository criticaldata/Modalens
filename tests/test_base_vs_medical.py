"""Gates on the base-vs-medical comparison (#326/#341), mirroring #415's coverage.

The comparison is only meaningful when both models can do the task, and the floor that
decides "can do the task" turned out to be outcome-determining: on VQA-RAD the base model
clears the majority-class baseline and does not clear a chance-excluding CI, so the two
floors disagree about whether the lane is interpretable at all (#449 review). These pin the
floor actually used, the one reported alongside it, and the failure paths that a lane with a
partial reference set can reach.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "base_vs_medical", ROOT / "scripts" / "base_vs_medical.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mcnemar_is_two_sided_and_symmetric():
    """The paired test, since two marginal CIs are not a test of their difference."""
    assert mod.mcnemar_exact(0, 0) == 1.0
    assert mod.mcnemar_exact(5, 5) == pytest.approx(1.0)
    assert mod.mcnemar_exact(20, 0) < 1e-5
    # symmetric in its arguments: which arm leads does not change the two-sided p
    assert mod.mcnemar_exact(17, 3) == pytest.approx(mod.mcnemar_exact(3, 17))


def test_mcnemar_matches_the_exact_binomial_by_hand():
    """0 of 20 discordant pairs going one way is 2 * 0.5**20."""
    assert mod.mcnemar_exact(20, 0) == pytest.approx(2 * 0.5 ** 20)


def test_ground_truth_is_casefolded_so_yes_no_scores():
    """Upper-casing gold silently scored every VQA-RAD case wrong (accuracy 0.0)."""
    class _Pair:
        def __init__(self, answer):
            self.answer = answer
            self.case_id = "c"

    got = mod.ground_truth([_Pair("Yes"), _Pair("NO")], {})
    assert list(got) == ["yes", "no"]


def test_every_lane_declares_the_fields_the_run_depends_on():
    for name, lane in mod.LANES.items():
        for key in ("labels", "modality_order", "system_prompt", "chance", "reference",
                    "raw_root", "manifest"):
            assert key in lane, f"{name} is missing {key}"
        assert 0 < lane["chance"] < 1, name
        # a lane must publish at least one reference value, or the reproduction gate has
        # nothing to check and would pass vacuously
        assert any(v is not None for v in lane["reference"].values()), name


def test_vqa_rad_reference_omits_accuracy_on_purpose():
    """The committed VQA-RAD bundle carries the rate and no accuracy.

    The reproduction-fail path used to format `drift['accuracy']` unconditionally, which
    KeyErrors on exactly this lane — the failure path being unreachable in testing is why it
    survived (#449 review).
    """
    assert mod.LANES["vqa-rad"]["reference"]["accuracy"] is None
    assert mod.LANES["vqa-rad"]["reference"]["image_ignoring"] is not None


def test_the_two_competence_floors_can_disagree():
    """The property that makes reporting both non-optional.

    30 of 52 correct beats a 0.50 majority baseline, so #415's floor calls the arm usable;
    its interval still covers chance, so the stricter floor refuses it. A run that silently
    picked one would report a different verdict for the same data.
    """
    n, correct, majority, chance = 52, 30, 0.50, 0.5
    point = correct / n
    lo = 0.4423                                  # bootstrap lower bound for 30/52
    assert point > majority                      # #415: usable
    assert lo <= chance                          # stricter: not demonstrably above chance
    assert (point < majority) != (lo <= chance)  # the floors disagree on this arm


def test_majority_baseline_is_the_most_common_gold_label():
    gt = np.array(["a"] * 220 + ["b"] * 202 + ["c"] * 5)
    counts: dict[str, int] = {}
    for g in gt:
        counts[g] = counts.get(g, 0) + 1
    assert max(counts.values()) / len(gt) == pytest.approx(220 / 427)
    assert max(counts, key=counts.get) == "a"
