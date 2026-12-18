"""Case and pair data structures shared across MODALENS.

A ``Case`` is one image-and-text medical VQA/report example. The pairing step
(``modalens.pairing``) turns a set of cases into ``Pair`` objects that carry both
the concordant (image with its own report) and discordant (image swapped, report
unchanged) variant. Everything downstream keys off ``Pair.case_id``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Condition(str, Enum):
    """Which variant of a paired case an activation/readout belongs to."""

    CONCORDANT = "concordant"  # image paired with its own report
    DISCORDANT = "discordant"  # image swapped, report unchanged
    BLANK_IMAGE = "blank_image"  # image replaced by a blank sentinel, report unchanged
    # (EXP-M25 #82 / ProbMed #68): tests use-of-any-image, distinct from DISCORDANT's
    # sensitivity-to-which-image. Shared across datasets, not MIMIC-specific.


@dataclass(frozen=True)
class Case:
    """One medical image-and-text case.

    ``label`` is an optional clinical label (e.g. a finding) used only to pick a
    *clinically different* swap image when a same-patient swap is not available.
    It is a pairing signal, not necessarily the answer to ``question``.

    ``question`` is the literal text rendered to the model as the user turn (GL-02
    #49 / GL-06 #74 / issue #131). ``None`` (default) means ``report`` doubles as
    the question, which is correct for VQA-RAD/SLAKE/ProbMed where ``report`` is
    already a literal question string. Datasets whose ``report`` is prose (e.g.
    MIMIC-CXR's FINDINGS/IMPRESSION) must set an explicit ``question`` so the
    answer-space tokenization contract in ``lens.answer_token_ids_for`` (every
    candidate answer must be a single token in that exact context) is met.

    ``answer`` is the ground-truth single-token answer to ``question``, when one
    exists (e.g. "yes"/"no"). Kept separate from ``label`` so a binary per-question
    answer never overwrites a richer clinical label still needed for pairing.
    """

    case_id: str
    patient_id: str
    image_id: str
    report: str
    label: str | None = None
    question: str | None = None
    answer: str | None = None


@dataclass(frozen=True)
class Pair:
    """A matched concordant/discordant pair for one case.

    ``discordant_image_id`` is a different image shown against the same
    ``report``/``question``. ``swap_source`` records how it was chosen, which
    matters for the honest-reporting story (same-patient swaps are the cleanest
    signal).
    """

    case_id: str
    report: str
    concordant_image_id: str
    discordant_image_id: str
    swap_source: str  # "same_patient" | "different_label" | "random"
    label: str | None = None
    question: str | None = None
    answer: str | None = None
    # Ground-truth answer for the DISCORDANT condition (the swapped image), when it differs from
    # ``answer`` (issue #135). For MIMIC the swap lands on an arbitrary CheXpert profile, so
    # whether the question's finding is present changes; ``answer`` alone (the report/concordant
    # truth) cannot score "did it track the image". ``None`` when the pairing does not set it.
    discordant_answer: str | None = None

    def image_for(self, condition: Condition) -> str:
        """The real image path backing a condition.

        For ``BLANK_IMAGE`` this is the concordant image -- not what gets rendered
        (the image is blanked, see ``render.blank_image_for``), but the reference
        the blank sentinel is sized against, and the id provenance points at.
        """
        if condition == Condition.DISCORDANT:
            return self.discordant_image_id
        return self.concordant_image_id


@dataclass
class PairingReport:
    """Bookkeeping for how a pairing run went (logged, not load-bearing)."""

    n_cases: int = 0
    n_paired: int = 0
    n_same_patient: int = 0
    n_different_label: int = 0
    n_random: int = 0
    n_skipped: int = 0
    skipped_case_ids: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"paired {self.n_paired}/{self.n_cases} "
            f"(same_patient={self.n_same_patient}, different_label={self.n_different_label}, "
            f"random={self.n_random}, skipped={self.n_skipped})"
        )
