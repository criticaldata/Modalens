"""Regression tests for the #264 steering positive-control metric.

The defect these pin: ``flip_rate`` was defined as "the discordant prediction agrees with
``discordant_answer``", which is an ACCURACY and not a change. On the first real run it read 0.339
at scale 0 with the hook disabled, and the verdict gate fires at >= 0.20, so the positive control
would have declared the injection path working before a single vector was injected. A flip has to
be measured against each case's OWN unsteered prediction.

No GPU and no model here: ``sweep_arm`` is exercised against a stub predictor, which is the only
way to assert what the metric does at scale 0 without a 27B forward pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# run_steering_positive_control imports torch at module scope, so the skip has to come
# before the driver import, not just before a direct `import torch`.
pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_steering_positive_control as rspc  # noqa: E402
from modalens.schema import Pair  # noqa: E402


class _StubHook:
    """Stands in for _SteerHook: carries a scale the stub predictor can read."""

    def __init__(self):
        self.scale = 0.0


def _pairs(n: int) -> list[Pair]:
    return [
        Pair(
            case_id=f"case{i}",
            report="report text",
            concordant_image_id=f"/files/p10/p1000000{i}/s5/{i}.jpg",
            discordant_image_id=f"/files/p10/p1000000{i}/s5/{i}b.jpg",
            swap_source="test",
            question="Is there a pneumothorax?",
            answer="yes",
            discordant_answer="no",
        )
        for i in range(n)
    ]


def _run(monkeypatch, predict, scales, pairs, ignoring=None, correct=None):
    hooks = [_StubHook()]
    monkeypatch.setattr(rspc, "_predict", predict)
    n = len(pairs)
    return rspc.sweep_arm(
        lens=None,
        pairs=pairs,
        hooks=hooks,
        scales=scales,
        image_ignoring=np.ones(n, dtype=bool) if ignoring is None else ignoring,
        concordant_correct=np.ones(n, dtype=bool) if correct is None else correct,
        arm="answer_axis",
        label="test",
    )


def test_change_rate_is_exactly_zero_at_scale_zero(monkeypatch):
    """The whole point. At scale 0 the hook is disabled, so nothing can have changed, however
    inaccurate the unsteered predictions happen to be."""
    pairs = _pairs(10)

    # Unsteered predictions deliberately disagree with discordant_answer on most cases, which is
    # what produced the misleading 0.339 in the original run.
    def predict(lens, pair, condition, hooks):
        return "yes"

    rows = _run(monkeypatch, predict, [0.0], pairs)

    assert rows[0]["is_baseline"]
    assert rows[0]["change_rate"] == 0.0
    assert rows[0]["n_changed"] == 0
    # The accuracy IS nonzero here, and must be reported under a name that is not a flip rate.
    assert rows[0]["accuracy_discordant"] == 0.0  # every pred "yes" vs discordant_answer "no"


def test_a_nonzero_unsteered_accuracy_does_not_leak_into_the_flip_rate(monkeypatch):
    """Reproduces the exact failure: unsteered predictions that mostly match discordant_answer.
    The old metric reported that match rate as the flip rate and passed the gate at scale 0."""
    pairs = _pairs(10)

    def predict(lens, pair, condition, hooks):
        return "no"  # matches discordant_answer on every case

    rows = _run(monkeypatch, predict, [0.0, 1.0], pairs)

    baseline, steered = rows[0], rows[1]
    assert baseline["accuracy_discordant"] == 1.0, "unsteered accuracy is high by construction"
    assert baseline["change_rate"] == 0.0
    # Steering changes nothing here, so the flip rate must be 0 despite perfect accuracy.
    assert steered["change_rate"] == 0.0
    assert steered["n_changed"] == 0


def test_change_rate_counts_only_predictions_that_actually_moved(monkeypatch):
    pairs = _pairs(10)

    def predict(lens, pair, condition, hooks):
        if condition is not rspc.Condition.DISCORDANT:
            return pair.answer
        idx = int(pair.case_id.removeprefix("case"))
        # With the hook on, the first 4 cases move from "yes" to "no".
        if hooks[0].scale != 0.0 and idx < 4:
            return "no"
        return "yes"

    rows = _run(monkeypatch, predict, [0.0, 1.0], pairs)

    assert rows[1]["n_changed"] == 4
    assert rows[1]["change_rate"] == pytest.approx(0.4)


def test_recovery_and_breakage_are_reported_separately(monkeypatch):
    """A steer that fixes 3 cases and breaks 3 others has a change rate of 0.6 and a net recovery
    of 0. Reporting only recovery would sell a coin-flip collapse as an effect."""
    pairs = _pairs(10)
    # cases 0-2 start wrong ("yes" vs discordant_answer "no") and get fixed;
    # cases 3-5 start right ("no") and get broken.
    fixed, broken = {0, 1, 2}, {3, 4, 5}

    def predict(lens, pair, condition, hooks):
        if condition is not rspc.Condition.DISCORDANT:
            return pair.answer
        idx = int(pair.case_id.removeprefix("case"))
        on = hooks[0].scale != 0.0
        if idx in fixed:
            return "no" if on else "yes"
        if idx in broken:
            return "yes" if on else "no"
        return "no"

    rows = _run(monkeypatch, predict, [0.0, 1.0], pairs)
    steered = rows[1]

    assert steered["n_recovered"] == 3
    assert steered["n_broken"] == 3
    assert steered["change_rate"] == pytest.approx(0.6)
    assert steered["net_recovery_rate"] == pytest.approx(0.0)


def test_a_grid_that_does_not_start_at_zero_is_rejected(monkeypatch):
    """Without a scale-0 pass there is no per-case reference, so change_rate would be undefined.
    Failing loudly beats silently comparing against the wrong thing."""
    pairs = _pairs(4)

    def predict(lens, pair, condition, hooks):
        return "yes"

    with pytest.raises(ValueError, match="must start at 0.0"):
        _run(monkeypatch, predict, [0.25, 1.0], pairs)


def test_degradation_is_measured_on_the_concordant_arm(monkeypatch):
    pairs = _pairs(10)

    def predict(lens, pair, condition, hooks):
        if condition is rspc.Condition.CONCORDANT and hooks[0].scale != 0.0:
            return "no"  # wrong: Pair.answer is "yes"
        return pair.answer if condition is rspc.Condition.CONCORDANT else "no"

    rows = _run(monkeypatch, predict, [0.0, 1.0], pairs)

    assert rows[0]["degradation_rate"] == 0.0
    assert rows[1]["degradation_rate"] == 1.0
