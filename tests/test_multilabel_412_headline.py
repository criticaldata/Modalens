"""The #412 headline must be quoted at the exclusion depth the leakage objection was about.

The artifact was never wrong. `leakage_sweep_summary` has recorded wins going 10, 9, 8, 8 over
trailing-layer exclusions of 1, 3, 5 and 10 since the run landed. What was wrong was the prose
built on top of it: the verdict string opened on the unexcluded count and described the sweep as
SURVIVES without saying what surviving cost. Caught by @maximinl on #440.

Reading the six non-winners at k=5 as six failures is the mirror of that error, so the split
between "no effect" and "cannot be tested" is asserted here too. Three of those six carry the
largest point estimates in the whole table.

Pure `json`, no torch and no stores, so this runs in the CI environment #463 measured.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SUMMARY = (ROOT / "results" / "mimic-cxr" / "412-multilabel-commitment-sharded"
           / "summary.json")


@pytest.fixture(scope="module")
def summary():
    if not SUMMARY.is_file():
        pytest.skip(f"{SUMMARY} is not checked out here")
    return json.loads(SUMMARY.read_text())


def test_the_win_count_falls_over_the_leakage_sweep(summary):
    """The number the headline may quote is the one at the headline depth, not before it."""
    sweep = summary["leakage_sweep_summary"]
    assert [sweep[f"exclude_trailing_{k}"]["wins"] for k in (1, 3, 5, 10)] == [10, 9, 8, 8]
    assert sweep["exclude_trailing_5"]["n_findings"] == 14


def test_the_two_real_negatives_are_named_and_are_adequately_powered(summary):
    """cardiomegaly and pneumothorax are the findings that had the data and showed no effect.

    That is what makes them different from the other four non-winners, and it is why the
    headline has to name them rather than fold them into a count.
    """
    from mimic_multilabel_commitment_412 import HEADLINE_EXCLUSION, classify_non_winners

    untestable, negatives = classify_non_winners(summary["per_finding"], HEADLINE_EXCLUSION)
    assert negatives == ["cardiomegaly", "pneumothorax"]

    per = summary["per_finding"]
    winners = [f for f, v in per.items()
               if v["leakage_sweep"][f"exclude_trailing_{HEADLINE_EXCLUSION}"]["wins"]]
    least_powered_winner = min(per[f]["n_positive_flips"] for f in winners)
    for finding in negatives:
        assert per[finding]["n_positive_flips"] >= least_powered_winner
        auroc = per[finding]["leakage_sweep"][
            f"exclude_trailing_{HEADLINE_EXCLUSION}"]["auroc_multilabel"]
        assert auroc < 0.75, f"{finding} at {auroc} is not a collapse"


def test_the_untestable_findings_are_not_counted_as_failures(summary):
    """Their CI lower bound is the bootstrap floor at one or two positives, not a result."""
    from mimic_multilabel_commitment_412 import HEADLINE_EXCLUSION, classify_non_winners

    untestable, _ = classify_non_winners(summary["per_finding"], HEADLINE_EXCLUSION)
    assert set(untestable) == {"enlarged_cardiomediastinum", "fracture", "lung_lesion",
                               "pleural_other"}
    per = summary["per_finding"]
    for finding in untestable:
        assert per[finding]["n_positive_flips"] <= 2


def test_the_headline_exclusion_is_deeper_than_the_identity_layer():
    """A one-layer exclusion removes the identity layer only, which is not the objection."""
    from mimic_multilabel_commitment_412 import HEADLINE_EXCLUSION

    assert HEADLINE_EXCLUSION > 1
