"""The response-bias floor under any agreement-style grounding metric (#418).

``image_ignoring`` asks whether the concordant and discordant readouts landed on the SAME
answer. That statistic is not scale-free. A model with a skewed answer distribution scores
high on it for a reason that has nothing to do with the image: if it answers "yes" a fraction
*p* of the time whatever the input, two draws agree with probability *p^2 + (1-p)^2* by
marginal bias alone.

Measured on MIMIC atelectasis (#411): MedGemma-27B answers yes 80.7% of the time, giving a
floor of 0.689 under a reported image-ignoring rate of 0.951. So roughly seven tenths of the
headline is what an equally-biased model would produce without looking at the image at all.

That does NOT make the metric an artifact, since 0.951 is well clear of 0.689. It means the
raw rate overstates the effect, and by an amount that varies with how biased the model is,
which is why raw rates are not comparable across lanes: a uniform 4-way MCQ lane floors at
0.25 while a skewed binary lane floors near 0.69. A *lower* raw rate in one lane can represent
a *stronger* effect than a higher rate in another.

SCOPE: IMAGE SWAPS ONLY. The floor here is the chance agreement between two readouts over the
SAME answer space for the SAME question, which is what an image swap produces: only the image
changes, so both branches are answering one question and a shared answer space is the right
null. A question swap (ProbMed's adversarial-text manipulation, #402/#418) is a different
design, because the two branches answer DIFFERENT questions whose answer distributions need
not coincide, and pooling them into one marginal gives a null that describes neither. Passing
``swap_kind="question"`` therefore raises rather than returning a number that would be quietly
wrong; measured on ProbMed 27B the pooled form gives an observed 0.3113 against a floor of
0.3190, i.e. the statistic is entirely floor and slightly below it.

NOT COHEN'S KAPPA unless both branches are supplied. Cohen's chance agreement is
``sum(p_i * q_i)`` over the two raters' separate marginals. With one branch's predictions we
can only compute ``sum(p_i^2)``, which assumes the two branches share a marginal; that is a
reasonable approximation for an image swap and a real assumption worth naming, not a
chance-corrected statistic. Supply ``other_predictions`` to get the honest two-marginal form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BiasFloor:
    """An agreement rate together with what response bias alone would produce."""

    observed: float          # the raw agreement / image-ignoring rate
    floor: float             # agreement expected from the marginal answer distribution alone
    excess: float            # observed - floor, in raw percentage points
    normalized_excess: float # excess / (1 - floor): share of the headroom actually used
    answer_share: dict       # the marginal distribution the floor came from
    n: int

    @property
    def above_floor(self) -> bool:
        """Whether the metric carries any signal beyond marginal response bias."""
        return self.excess > 0


def _normalized(share: np.ndarray, name: str) -> np.ndarray:
    share = np.asarray(share, dtype=float)
    if share.size == 0:
        raise ValueError(f"{name} is empty")
    total = share.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        if total <= 0:
            raise ValueError(f"{name} must sum to a positive value")
        share = share / total
    return share


def agreement_floor(answer_share: np.ndarray,
                    other_share: np.ndarray | None = None) -> float:
    """Agreement expected from the marginal answer distributions alone.

    With one distribution this is ``sum(p_i^2)``: two independent draws from the *same*
    distribution land on the same answer with that probability. For a uniform 4-way space
    that is 0.25; for a binary space skewed 80/20 it is 0.68.

    With both branches' distributions it is ``sum(p_i * q_i)``, which is Cohen's chance
    agreement and is the honest form when the two branches need not share a marginal. The
    one-argument call is the same quantity under the assumption ``q == p``; that assumption
    is reasonable for an image swap and is stated rather than hidden, because it is exactly
    what makes the single-branch form inapplicable to a question swap.
    """
    share = _normalized(answer_share, "answer_share")
    if other_share is None:
        return float((share ** 2).sum())
    other = _normalized(other_share, "other_share")
    if other.shape != share.shape:
        raise ValueError(
            f"the two answer spaces differ in size ({share.size} vs {other.size}); a chance "
            "agreement is undefined across different answer spaces")
    return float((share * other).sum())


def bias_floor(
    observed_agreement: float,
    predictions: np.ndarray,
    labels: list[str] | None = None,
    other_predictions: np.ndarray | None = None,
    swap_kind: str = "image",
) -> BiasFloor:
    """Pair an observed agreement rate with the floor its own answer distribution implies.

    Args:
        observed_agreement: the measured image-ignoring / agreement rate.
        predictions: per-case answer indices from one branch (conventionally concordant).
        labels: answer-space labels, only for reporting the share readably.
        other_predictions: the discordant branch's answers. Supply these when available: the
            floor is then Cohen's ``sum(p_i * q_i)`` rather than the ``sum(p_i^2)``
            same-marginal approximation.
        swap_kind: ``"image"`` only. See the module docstring: a question swap has the two
            branches answering different questions, so a single pooled answer marginal is not
            a null for either of them.
    """
    if swap_kind != "image":
        raise ValueError(
            f"bias_floor is defined for image swaps, not {swap_kind!r} swaps. The two branches "
            "of a question swap answer DIFFERENT questions, so their answer distributions need "
            "not coincide and a pooled marginal describes neither. Measured on ProbMed 27B the "
            "pooled form returns an observed 0.3113 against a floor of 0.3190, which is not a "
            "weak effect but an inapplicable null. A question-swap design needs its own "
            "per-question floor.")
    preds = np.asarray(predictions, dtype=int)
    if preds.size == 0:
        raise ValueError("no predictions; the floor is undefined without an answer distribution")
    n_answers = max(int(preds.max()) + 1, len(labels) if labels else 0)
    other_share = None
    if other_predictions is not None:
        other_preds = np.asarray(other_predictions, dtype=int)
        if other_preds.size != preds.size:
            raise ValueError("the two branches must have one prediction per case each")
        n_answers = max(n_answers, int(other_preds.max()) + 1)
        other_share = np.bincount(other_preds, minlength=n_answers) / other_preds.size
    counts = np.bincount(preds, minlength=n_answers)
    share = counts / counts.sum()
    if other_share is not None and other_share.size < share.size:
        other_share = np.bincount(np.asarray(other_predictions, dtype=int),
                                  minlength=share.size) / np.size(other_predictions)
    floor = agreement_floor(share, other_share)

    excess = float(observed_agreement) - floor
    headroom = 1.0 - floor
    # Normalizing by the headroom answers "of the agreement that was NOT forced by the model's
    # own answer habits, how much did it actually take?". Without it a lane with a high floor
    # looks strong on raw excess simply because its floor left little room to move.
    normalized = float(excess / headroom) if headroom > 1e-12 else float("nan")

    names = labels if labels and len(labels) == len(share) else [str(i) for i in range(len(share))]
    return BiasFloor(
        observed=float(observed_agreement),
        floor=floor,
        excess=excess,
        normalized_excess=normalized,
        answer_share={names[i]: round(float(share[i]), 4) for i in range(len(share))},
        n=int(preds.size),
    )
