"""GL-02 exact answer-token mapping and tuned-readout guards."""

from __future__ import annotations

import pytest

from modalens.lens import TunedLensReadout, answer_token_ids_for


class _FakeTokenizer:
    """Minimal tokenizer with stable prompt-prefix and whole-answer tokens."""

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        if text.endswith("yes"):
            return ([99] if text != "yes" else []) + [1]
        if text.endswith("no"):
            return ([99] if text != "no" else []) + [2]
        return [99] if text else []


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()


def test_answer_token_ids_single_token():
    ids = answer_token_ids_for(["yes", "no"], _FakeTokenizer())
    assert ids == [1, 2]


def test_answer_token_ids_accepts_processor_wrapper():
    ids = answer_token_ids_for(["yes", "no"], _FakeProcessor())
    assert ids == [1, 2]


def test_answer_token_ids_uses_exact_prompt_context():
    ids = answer_token_ids_for(["yes"], _FakeTokenizer(), prompt_context="prompt\n")
    assert ids == [1]


def test_mimic_answer_space_maps_to_non_empty_collision_free_single_tokens():
    """GL-06 #74: MIMIC's chosen answer space (per-finding yes/no, #131/#134) must map to a
    non-empty, collision-free set of single-token ids under GL-02. The real MedGemma processor
    is exercised at cache time (answer_token_ids_for raises there); here it's the fake tokenizer."""
    from modalens.datasets.mimic_cxr import SPEC

    assert SPEC.answer_space == ["yes", "no"]  # option 3 (see CONTRIBUTING §6.D)
    ids = answer_token_ids_for(SPEC.answer_space, _FakeTokenizer())
    assert len(ids) == len(SPEC.answer_space)   # one id per answer, none dropped
    assert len(set(ids)) == len(ids)            # collision-free


def test_answer_token_ids_empty_space_raises():
    with pytest.raises(ValueError, match="answer_space is empty"):
        answer_token_ids_for([], _FakeTokenizer())


def test_answer_token_ids_empty_token_raises():
    with pytest.raises(ValueError, match="exactly one token"):
        answer_token_ids_for([""], _FakeTokenizer())


def test_answer_token_ids_rejects_multi_token_answer():
    class MultiToken:
        def encode(self, text, add_special_tokens=False):
            return [1, 2] if text else []

    with pytest.raises(ValueError, match="exactly one token"):
        answer_token_ids_for(["multi"], MultiToken())


def test_answer_token_ids_rejects_duplicate_ids():
    class DuplicateTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1] if text else []

    with pytest.raises(ValueError, match="duplicate"):
        answer_token_ids_for(["yes", "no"], DuplicateTokenizer())


def test_readout_guards_empty_answer_ids():
    # empty answer ids must raise before any torch use, so a misconfig fails loudly
    r = TunedLensReadout(model=None, lens=None, answer_token_ids=[])
    with pytest.raises(ValueError, match="zero-width"):
        r.readout([[0.0, 1.0]])
