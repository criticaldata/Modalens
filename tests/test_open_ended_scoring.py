"""Unit tests for the #269 pre-registered open-ended scoring rules.

The rules are deliberately crude, so they need to be pinned: a change in what counts as a denial
would move the headline image-ignoring rate under free generation without any model output
changing. No real MIMIC text appears here; every string is synthetic. Report text is PHI.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_open_ended_grounding import (  # noqa: E402
    FINDING_TERMS,
    finding_vector,
    mentions,
    words_of,
)


def test_a_plain_assertion_is_asserted_not_denied():
    asserted, denied = mentions("There is a small left pneumothorax.", "pneumothorax")

    assert asserted
    assert not denied


def test_negation_is_detected_rather_than_scored_as_a_mention():
    """Radiology prose is dense with negation, so a rule that ignored it would score
    "no pneumothorax" and "a pneumothorax" identically."""
    asserted, denied = mentions("No pneumothorax is seen.", "pneumothorax")

    assert denied
    assert not asserted


@pytest.mark.parametrize("text", [
    "There is no evidence of pneumothorax.",
    "The lungs are free of pneumothorax.",
    "Negative for pneumothorax.",
    "Chest without pneumothorax.",
])
def test_multiword_negation_cues_fire(text):
    asserted, denied = mentions(text, "pneumothorax")

    assert denied, text
    assert not asserted, text


def test_negation_does_not_reach_past_its_window():
    """A cue far upstream belongs to a different clause. Without a window, one "no" early in a
    generation would deny every finding named after it."""
    text = "No cardiomegaly. The lungs demonstrate a large right pneumothorax requiring attention."

    asserted, denied = mentions(text, "pneumothorax")

    assert asserted
    assert not denied


def test_a_single_word_cue_must_match_a_whole_token_not_a_substring():
    """The bug this pins: a substring test fires "no" inside "nodule" and "not" inside "notable",
    silently converting assertions into denials. "nodule" is itself a lung_lesion term, so the
    substring form made the lesion arm score its own vocabulary as negated."""
    asserted, denied = mentions("A nodule is present in the right upper lobe.", "lung_lesion")

    assert asserted, "'no' inside 'nodule' must not count as negation"
    assert not denied

    asserted, denied = mentions("Notable opacity in the left base.", "lung_opacity")

    assert asserted, "'not' inside 'notable' must not count as negation"
    assert not denied


def test_assertion_and_denial_can_both_be_true_in_one_generation():
    """Real prose asserts one finding and denies another in the same sentence, and a single
    finding can appear both ways. Two independent flags, not a tri-state."""
    text = "No pneumothorax in the left apex; a small right pneumothorax is present."

    asserted, denied = mentions(text, "pneumothorax")

    assert asserted
    assert denied


def test_finding_vector_lets_an_assertion_win_a_within_generation_conflict():
    text = "No pneumothorax on the left; small right pneumothorax."

    vec = finding_vector(text)

    assert vec["pneumothorax"] == 1, "a present finding is the consequential half, not a 0"


def test_finding_vector_covers_every_finding_and_defaults_to_not_mentioned():
    vec = finding_vector("The study is technically adequate.")

    assert set(vec) == set(FINDING_TERMS)
    assert vec["pneumothorax"] == 0
    assert vec["fracture"] == 0


def test_finding_vector_separates_asserted_denied_and_absent():
    vec = finding_vector("Small pleural effusion. No pneumothorax.")

    assert vec["pleural_effusion"] == 1
    assert vec["pneumothorax"] == -1
    assert vec["fracture"] == 0


def test_a_flip_is_visible_as_a_vector_difference():
    """This is the actual #269 statistic: the two generations of a pair are compared by vector,
    so an effusion that appears only after the image swap counts as one flipped finding."""
    con = finding_vector("No pleural effusion. No pneumothorax.")
    dis = finding_vector("Moderate pleural effusion. No pneumothorax.")

    flipped = [f for f in FINDING_TERMS if con[f] != dis[f]]

    assert flipped == ["pleural_effusion"]


def test_words_of_lowercases_and_drops_punctuation():
    assert words_of("Small, left-sided EFFUSION.") == ["small", "left", "sided", "effusion"]
