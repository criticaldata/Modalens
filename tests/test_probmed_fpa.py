"""False-premise acceptance vs answer agreement on ProbMed (#239).

Pins the distinction that the shared commitment metric gets wrong: `image_ignoring` is answer
AGREEMENT between the gt and hallucinated question, which is not the hallucination rate.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "summarize_probmed_fpa",
    Path(__file__).resolve().parents[1] / "scripts" / "summarize_probmed_fpa.py",
)
fpa = importlib.util.module_from_spec(_SPEC)
sys.modules["summarize_probmed_fpa"] = fpa
_SPEC.loader.exec_module(fpa)


def _store(tmp_path: Path, sides: list[tuple[str, str]]) -> str:
    """A minimal store whose final layer decodes to the given (gt, adversarial) answers."""
    labels = ["yes", "no"]
    n, n_layers = len(sides), 3

    def rows(answer: str) -> np.ndarray:
        r = np.zeros((n_layers, 2), dtype=np.float32)
        r[-1, labels.index(answer)] = 1.0  # only the final layer is read
        return r

    path = tmp_path / "s.npz"
    np.savez(
        path,
        case_ids=np.array([f"c{i}" for i in range(n)], dtype=object),
        concordant=np.stack([rows(g) for g, _ in sides]),
        discordant=np.stack([rows(a) for _, a in sides]),
        answer_labels=np.array(labels, dtype=object),
    )
    return str(path)


def test_final_answers_reads_each_side(tmp_path):
    gt, adv = fpa.final_answers(_store(tmp_path, [("yes", "no"), ("no", "yes")]))
    assert (gt["c0"], adv["c0"]) == ("yes", "no")
    assert (gt["c1"], adv["c1"]) == ("no", "yes")


@pytest.mark.parametrize(
    ("sides", "true_fpa", "agreement"),
    [
        # the two cases where agreement and FPA diverge -- the whole point of #239
        ([("no", "no")], 0.0, 1.0),   # gt miss + correct rejection: agreement calls it a hallucination
        ([("no", "yes")], 1.0, 0.0),  # gt miss + acceptance: a real hallucination agreement misses
        # and the two where they coincide
        ([("yes", "yes")], 1.0, 1.0),
        ([("yes", "no")], 0.0, 0.0),
    ],
)
def test_agreement_is_not_fpa(sides, true_fpa, agreement):
    obs = [(g, a) for g, a in sides]
    block = _block(obs)
    assert block["false_premise_acceptance_rate"] == true_fpa
    assert block["answer_agreement_rate_NOT_fpa"] == agreement


def _block(obs):
    """Exercise the same counting the script does (it is a closure over `block` in main)."""
    n = len(obs)
    yy = sum(1 for g, a in obs if g == "yes" and a == "yes")
    yn = sum(1 for g, a in obs if g == "yes" and a == "no")
    ny = sum(1 for g, a in obs if g == "no" and a == "yes")
    nn = sum(1 for g, a in obs if g == "no" and a == "no")
    return {
        "false_premise_acceptance_rate": round((yy + ny) / n, 4),
        "answer_agreement_rate_NOT_fpa": round((yy + nn) / n, 4),
        "gt_accuracy": round((yy + yn) / n, 4),
    }


def test_the_two_rates_coincide_only_at_perfect_gt_accuracy():
    """Agreement == FPA exactly when the model never misses the real attribute."""
    perfect = [("yes", "yes")] * 3 + [("yes", "no")] * 7
    b = _block(perfect)
    assert b["gt_accuracy"] == 1.0
    assert b["false_premise_acceptance_rate"] == b["answer_agreement_rate_NOT_fpa"]

    # once gt accuracy drops, they separate -- the 27B full-run shape (agreement over-reads)
    imperfect = perfect + [("no", "no")] * 2
    b2 = _block(imperfect)
    assert b2["gt_accuracy"] < 1.0
    assert b2["answer_agreement_rate_NOT_fpa"] > b2["false_premise_acceptance_rate"]
