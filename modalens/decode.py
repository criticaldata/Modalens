"""Repeated-sampling decoding driver for the noise-floor correction (EXP-M48 #103).

Our flip rate is an OUTPUT-level measurement (did the free-text answer change?), so it
inherits whatever noise the decoding strategy itself introduces. Resampling the SAME input
(same condition, same image, same question) at temperature > 0 measures that noise floor
directly: if a case's answer is unstable under repeated sampling of an *unchanged* input,
any flip observed when the image is swapped cannot be wholly attributed to the swap.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .render import MedGemmaLogitLens
from .schema import Condition, Pair


def parse_answer(text: str, answer_labels: Sequence[str]) -> str:
    """Map free-generated text to the closest closed answer label, else ``"unparsed"``.

    Case-insensitive whole-WORD match against the closed answer space (e.g. "yes"/"no") --
    a plain substring match would let "no" match inside "cannot"/"know", silently corrupting
    the noise-floor estimate. An unparsed generation is kept as its own category rather than
    dropped or coerced to a label -- silently discarding it would understate the true floor.
    """
    words = set(re.findall(r"[a-z0-9]+", text.strip().lower()))
    for label in answer_labels:
        if label.lower() in words:
            return label
    return "unparsed"


def generate_answer(
    renderer: MedGemmaLogitLens,
    pair: Pair,
    condition: Condition,
    temperature: float,
    max_new_tokens: int = 32,
) -> str:
    """One free-text generation for ``pair`` under ``condition``, mapped to a closed answer.

    ``temperature == 0.0`` means greedy decoding (``do_sample=False``); any positive value
    samples. Reuses ``MedGemmaLogitLens.build_inputs`` so the rendered prompt/image is byte-for-byte
    identical to what the logit-lens readout sees for the same pair/condition.
    """
    import torch

    inputs = renderer.build_inputs(pair, condition)
    do_sample = temperature > 0.0
    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
    with torch.no_grad():
        output_ids = renderer.model.generate(**inputs, **gen_kwargs)
    input_len = inputs["input_ids"].shape[-1]
    new_tokens = output_ids[:, input_len:]
    text = renderer.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return parse_answer(text, renderer.answer_labels)


@dataclass(frozen=True)
class CaseStability:
    case_id: str
    condition: str
    temperature: float
    answers: list[str]

    @property
    def is_stable(self) -> bool:
        """True if every repeated sample of this fixed input agreed on the same answer."""
        if not self.answers:
            raise ValueError("answers must be non-empty")
        return len(set(self.answers)) <= 1


def same_input_noise_floor(stabilities: Sequence[CaseStability]) -> float:
    """Fraction of cases whose repeated samples of a FIXED input disagreed (EXP-M48 #103).

    This is the noise floor the swap-induced flip rate must be corrected against: it isolates
    decoding-strategy noise from any image-swap effect, since nothing about the input changes
    between samples within one ``CaseStability``.
    """
    if not stabilities:
        raise ValueError("stabilities must be non-empty")
    unstable = sum(1 for s in stabilities if not s.is_stable)
    return unstable / len(stabilities)


def corrected_flip_rate(swap_flip_rate: float, noise_floor: float) -> float:
    """Swap-induced flip rate net of the decoding noise floor.

    A conservative floor subtraction, clipped at zero -- not a full generative model of
    compounded noise (that would need the swap and same-input distributions to be jointly
    identified per case, which sampling only one condition per case does not give us). This
    restates the headline flip rate net of the floor; it does not relabel individual cases.
    """
    if not (0.0 <= swap_flip_rate <= 1.0) or not (0.0 <= noise_floor <= 1.0):
        raise ValueError("swap_flip_rate and noise_floor must be in [0, 1]")
    return max(0.0, swap_flip_rate - noise_floor)
