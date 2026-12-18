"""CPU contract tests for the repeated-sampling decoding driver (EXP-M48 #103)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from modalens.decode import (
    CaseStability,
    corrected_flip_rate,
    generate_answer,
    parse_answer,
    same_input_noise_floor,
)
from modalens.render import MedGemmaLogitLens
from modalens.schema import Condition, Pair


class _FakeGenerateModel(torch.nn.Module):
    """Appends a fixed number of fake tokens to the input; the exact ids drive the decoded text."""

    def __init__(self, generated_text: str):
        super().__init__()
        self.generated_text = generated_text
        self.dtype = torch.float32
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def generate(self, input_ids, **_kwargs):
        extra = torch.full((input_ids.shape[0], 3), 99)
        return torch.cat([input_ids, extra], dim=-1)


class _FakeGenerateProcessor:
    def __init__(self, generated_text: str):
        self.generated_text = generated_text

    def apply_chat_template(self, messages, **kwargs):
        if not kwargs.get("tokenize", True):
            return "prompt\n"
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
            "pixel_values": torch.zeros((1, 3, 2, 2)),
        }

    def batch_decode(self, token_ids, **_kwargs):
        return [self.generated_text] * token_ids.shape[0]


def _renderer(generated_text: str):
    return MedGemmaLogitLens(
        model=_FakeGenerateModel(generated_text),
        processor=_FakeGenerateProcessor(generated_text),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: image_id,
        model_name="fake-medgemma",
        model_revision="fake-revision",
    )


def test_parse_answer_matches_case_insensitive_whole_word():
    assert parse_answer("Yes, this looks normal.", ["yes", "no"]) == "yes"
    assert parse_answer("NO.", ["yes", "no"]) == "no"
    assert parse_answer("I cannot tell.", ["yes", "no"]) == "unparsed"


def test_generate_answer_greedy_and_sampled():
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")
    renderer = _renderer("yes it does")

    greedy = generate_answer(renderer, pair, Condition.CONCORDANT, temperature=0.0)
    sampled = generate_answer(renderer, pair, Condition.CONCORDANT, temperature=0.7)

    assert greedy == "yes"
    assert sampled == "yes"


def test_case_stability_is_stable_requires_answers():
    with pytest.raises(ValueError):
        _ = CaseStability(case_id="c0", condition="CONCORDANT", temperature=0.0, answers=[]).is_stable


def test_case_stability_detects_agreement_and_disagreement():
    stable = CaseStability(case_id="c0", condition="CONCORDANT", temperature=0.7, answers=["yes", "yes", "yes"])
    unstable = CaseStability(case_id="c1", condition="CONCORDANT", temperature=0.7, answers=["yes", "no", "yes"])
    assert stable.is_stable
    assert not unstable.is_stable


def test_same_input_noise_floor_fraction_unstable():
    stabilities = [
        CaseStability("c0", "CONCORDANT", 0.7, ["yes", "yes"]),
        CaseStability("c1", "CONCORDANT", 0.7, ["yes", "no"]),
        CaseStability("c2", "CONCORDANT", 0.7, ["no", "no"]),
        CaseStability("c3", "CONCORDANT", 0.7, ["no", "yes"]),
    ]
    assert same_input_noise_floor(stabilities) == 0.5

    with pytest.raises(ValueError):
        same_input_noise_floor([])


def test_corrected_flip_rate_subtracts_and_clips_at_zero():
    assert corrected_flip_rate(0.30, 0.10) == pytest.approx(0.20)
    assert corrected_flip_rate(0.05, 0.10) == 0.0  # noise floor exceeds the raw rate

    with pytest.raises(ValueError):
        corrected_flip_rate(1.5, 0.1)
    with pytest.raises(ValueError):
        corrected_flip_rate(0.1, -0.1)
