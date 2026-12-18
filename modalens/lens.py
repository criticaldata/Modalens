"""Tuned-lens reuse wrapper (RE-04) and residual capture (TR-01).

We reuse the released Tuned Lens library rather than hand-rolling a per-layer decoder.
This module is a thin adapter: capture the decoder residual stream at every layer for a
batch of cases, and decode each layer to an implicit-answer distribution with the tuned
lens. Both need torch + transformers (the ``models`` extra) and run on the GPU box; the
downstream analysis (``modalens.trajectory``) is pure numpy and consumes the readouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def answer_token_ids_for(
    answer_space,
    processor_or_tokenizer,
    prompt_context: str = "",
) -> list[int]:
    """Map a closed answer set to exact single-token continuations (GL-02 #49).

    The tuned-lens readout reads the next-token distribution at each layer, so each answer
    must be one token in the same textual context that ends immediately before generation.
    Works with a tokenizer, or a processor exposing ``.tokenizer``.

    Fast Hugging Face tokenizers use offset mappings so a SentencePiece token that starts in
    trailing prompt whitespace and ends in the answer is handled correctly. Minimal test
    tokenizers may expose only
    ``encode(text, add_special_tokens=False)`` (a HF tokenizer, or a processor with a
    ``.tokenizer`` attribute); for those, an exact-prefix fallback is used. Multi-token
    answers are rejected rather than silently approximated by their first token.
    """
    if not answer_space:
        raise ValueError(
            "answer_space is empty; a closed answer set is required for the lens readout "
            "(GL-02 #49). Set SPEC.answer_space for this dataset, or use free-text handling."
        )
    tokenizer = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
    ids: list[int] = []
    for answer in answer_space:
        answer = str(answer)
        text = prompt_context + answer
        continuation = _continuation_token_ids(tokenizer, text, len(prompt_context))
        if len(continuation) != 1:
            raise ValueError(
                f"answer {answer!r} must be exactly one token in the prompt context; "
                f"got {len(continuation)} tokens {continuation}"
            )
        ids.append(int(continuation[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"answer options map to duplicate token ids: {ids}")
    return ids


def _continuation_token_ids(tokenizer, text: str, answer_start: int) -> list[int]:
    """Return ids whose character spans overlap the answer suffix."""
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        token_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if token_ids and isinstance(token_ids[0], list):
            token_ids, offsets = token_ids[0], offsets[0]
        return [
            int(token_id)
            for token_id, (_start, end) in zip(token_ids, offsets)
            if int(end) > answer_start
        ]
    except (TypeError, KeyError, AttributeError, NotImplementedError):
        prefix_ids = list(tokenizer.encode(text[:answer_start], add_special_tokens=False))
        full_ids = list(tokenizer.encode(text, add_special_tokens=False))
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError(
                "tokenizer changed token boundaries at the prompt/answer boundary but does "
                "not expose offset mappings; use a fast tokenizer for exact answer mapping"
            )
        return [int(token_id) for token_id in full_ids[len(prefix_ids) :]]


@dataclass
class TunedLensReadout:
    """Wraps a loaded model + tuned lens to produce per-layer implicit-answer readouts.

    ``model`` is the full multimodal MedGemma wrapper; ``text_decoder`` is its inner language
    decoder (the thing the tuned lens and residual conventions attach to); ``processor``
    handles image+text input.
    """

    model: object
    lens: object
    answer_token_ids: list[int]  # vocab ids of the candidate answers to read out
    text_decoder: object = None
    processor: object = None

    @classmethod
    def load(cls, model_name: str = "google/medgemma-27b-it", answer_token_ids=None,
             device: str = "cuda", lens_resource: str | None = None):
        """Load MedGemma (multimodal) + processor and attach a tuned lens to the inner decoder.

        Per @maximinl (#48/#50): ``google/medgemma-27b-it`` is the MULTIMODAL checkpoint, so
        use the image-text auto class + ``AutoProcessor`` (NOT ``AutoModelForCausalLM``, and
        NOT the text-only ``-text-it`` variant). The tuned lens attaches to the explicitly
        unwrapped inner text decoder.

        ``lens_resource`` is REQUIRED: a path or hub id of a tuned lens trained for this
        decoder (GL-03 #50). There is no verified released MedGemma lens, so we do NOT fall
        back to ``TunedLens.from_model_and_pretrained(decoder)`` (which would silently look up
        an artifact keyed by the model path and load the wrong/absent lens). Absent it, we
        raise with a clear message instead of pretending the wrapper is wired.
        """
        if not lens_resource:
            raise ValueError(
                "lens_resource is required: pass a path or id of a tuned lens trained for "
                "MedGemma's decoder (GL-03 #50). No verified MedGemma lens is released, so "
                "there is no safe default to fall back to."
            )
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not answer_token_ids:
            raise ValueError(
                "answer_token_ids is required and must be non-empty; build it with "
                "answer_token_ids_for(spec.answer_space, processor) (GL-02 #49). An empty set "
                "would produce zero-width readouts."
            )
        model = AutoModelForImageTextToText.from_pretrained(model_name, device_map=device)
        processor = AutoProcessor.from_pretrained(model_name)
        text_decoder = cls._unwrap_text_decoder(model)
        lens = load_tuned_lens_for_medgemma(model, lens_resource)
        return cls(model=model, lens=lens, answer_token_ids=list(answer_token_ids),
                   text_decoder=text_decoder, processor=processor)

    @staticmethod
    def _unwrap_text_decoder(model) -> object:
        """Return the inner language decoder the lens attaches to (name varies by version).

        GL-05 #65: the tuned lens and the residual-convention checks must run against this
        decoder, whose per-layer count/width should match the NLA sidecar (62 layers, d_model
        5376 for MedGemma-27B). Raise if no language submodule is found rather than silently
        attaching to the multimodal wrapper.
        """
        decoder = getattr(model, "language_model", None)
        if decoder is None:
            inner = getattr(model, "model", None)
            decoder = getattr(inner, "language_model", None) if inner is not None else None
        if decoder is None:
            raise ValueError(
                "could not unwrap an inner text decoder from the multimodal model; "
                "inspect the model structure before attaching the lens (GL-05 #65)"
            )
        return decoder

    @staticmethod
    def unwrap_text_decoder(model) -> object:
        """Public wrapper for unwrapping the inner language decoder (#436)."""
        return TunedLensReadout._unwrap_text_decoder(model)

    def readout(self, hidden_states_per_layer: list[np.ndarray] | object) -> np.ndarray:
        """Decode each layer's residual to candidate-answer logits.

        Returns ``(n_layers, n_answers)`` logits restricted to ``answer_token_ids``.
        Accepts the per-layer hidden states captured for a single case.
        """
        if not self.answer_token_ids:
            raise ValueError(
                "answer_token_ids is empty; readout would be zero-width. Build it with "
                "answer_token_ids_for(...) before decoding (GL-02 #49)."
            )
        import torch

        rows = []
        for layer, h in enumerate(hidden_states_per_layer):
            logits = self.lens.forward(torch.as_tensor(h), idx=layer)
            answer_logits = logits[..., self.answer_token_ids]
            rows.append(answer_logits.detach().float().cpu().numpy().reshape(-1))
        return np.stack(rows, axis=0)


def build_medgemma_unembed(model) -> object:
    """Build a ``tuned_lens`` Unembed from the multimodal MedGemma wrapper.

    Upstream ``model_surgery.get_final_norm`` does not recognize ``Gemma3TextModel``,
    so ``TunedLens.from_model(decoder)`` fails. Mirror the logit-lens path: decoder
    ``norm`` + multimodal ``get_output_embeddings()``.
    """
    import copy

    from torch import nn
    from tuned_lens.nn.unembed import Unembed

    decoder = TunedLensReadout._unwrap_text_decoder(model)
    core = getattr(decoder, "model", decoder)
    final_norm = getattr(core, "norm", None)
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is None and hasattr(decoder, "get_output_embeddings"):
        output_embeddings = decoder.get_output_embeddings()
    if final_norm is None or output_embeddings is None:
        raise ValueError("could not locate MedGemma final norm / output embeddings")
    if not isinstance(output_embeddings, nn.Linear):
        raise TypeError(f"expected Linear unembedding, got {type(output_embeddings)}")

    unembed = Unembed.__new__(Unembed)
    nn.Module.__init__(unembed)
    unembed.final_norm = copy.deepcopy(final_norm)
    unembed.unembedding = copy.deepcopy(output_embeddings)
    unembed.requires_grad_(False)
    return unembed


def load_tuned_lens_for_medgemma(model, lens_resource: str) -> object:
    """Load translators trained for MedGemma onto a Gemma3-compatible Unembed."""
    from tuned_lens.nn.lenses import TunedLens

    unembed = build_medgemma_unembed(model)
    return TunedLens.from_unembed_and_pretrained(unembed, lens_resource)


def capture_residuals(model, inputs) -> list:
    """Capture the decoder residual stream at every layer for a forward pass (TR-01).

    Returns the tuple of per-layer hidden states from ``output_hidden_states=True``.
    Kept minimal so residual caching to disk is orchestrated by the CLI on the box.
    """
    out = model(**inputs, output_hidden_states=True)
    return out.hidden_states
