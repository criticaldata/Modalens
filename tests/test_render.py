"""CPU contract tests for the MedGemma render/logit-lens seam."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modalens.render import (  # noqa: E402
    MedGemmaLogitLens,
    MedGemmaTunedLens,
    QUESTION_CONTAINER_TEMPLATES,
    _answer_position_residuals,
    _answer_position_residuals_batch,
    _logit_lens_rows_batch,
    _tuned_lens_rows,
    blank_image_for,
    messages_for,
    preprocess_image_for,
    question_for,
)
from modalens.schema import Condition, Pair  # noqa: E402


class _FakeDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.norm = torch.nn.LayerNorm(3)
        self.output = torch.nn.Linear(3, 5, bias=False)
        with torch.no_grad():
            self.output.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [1.0, 1.0, 0.0],
                        [0.0, 1.0, 1.0],
                    ]
                )
            )

    def get_output_embeddings(self):
        return self.output


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _FakeDecoder()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=2, hidden_size=3)
        )

    def forward(self, **_kwargs):
        hidden_states = (
            torch.zeros((1, 2, 3)),
            torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]),
            torch.tensor([[[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]]),
        )
        logits = torch.tensor([[[0.0, 10.0, 20.0, 30.0, 40.0]]])
        return SimpleNamespace(hidden_states=hidden_states, logits=logits)


class _FakeProcessor:
    def __init__(self):
        self.last_messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_messages = messages
        if not kwargs.get("tokenize", True):
            return "prompt\n"
        image_block = next(b for b in messages[0]["content"] if b["type"] == "image")
        image = image_block["image"]
        pixel_value = 1.0 if image == "img0" else 2.0
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
            "pixel_values": torch.full((1, 3, 2, 2), pixel_value),
        }


def _fake_tokens_for(text: str) -> list[int]:
    """Two prompt lengths, so a batch of both is right-padded and the scalar path is not."""
    return [3, 4, 5] if "abnormal" in text else [1, 2]


class _FakeBatchModel(_FakeModel):
    """Hidden states and logits depend on the token id AND its position.

    A batched read that lands on the wrong position, or on a pad column, therefore changes the
    output instead of silently matching, which is the failure mode the scalar/batched
    concordance test below exists to catch.
    """

    def forward(self, input_ids=None, **_kwargs):
        batch_size, seq_len = input_ids.shape
        ids = input_ids.to(torch.float32)
        pos = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len).expand(batch_size, -1)
        hidden_states = (
            torch.zeros((batch_size, seq_len, 3)),
            torch.stack([ids, pos, ids * pos], dim=-1),
            torch.stack([pos, ids * pos, ids], dim=-1),
        )
        logits = torch.full((batch_size, seq_len, 5), -1.0)
        logits[:, :, 1] = 10.0 * ids + pos
        logits[:, :, 3] = 5.0 * ids - pos
        return SimpleNamespace(hidden_states=hidden_states, logits=logits)


class _FakeBatchProcessor(_FakeProcessor):
    def __init__(self):
        super().__init__()
        self.tokenizer = SimpleNamespace(padding_side="right")
        self.last_valid_lengths = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_messages = messages
        if not kwargs.get("tokenize", True):
            return "prompt\n"
        batched = bool(messages) and isinstance(messages[0], list)
        conversations = messages if batched else [messages]
        rows, pixel_values = [], []
        for conversation in conversations:
            image_block = next(b for b in conversation[0]["content"] if b["type"] == "image")
            text_block = next(b for b in conversation[0]["content"] if b["type"] == "text")
            pixel_value = 1.0 if image_block["image"] == "img0" else 2.0
            pixel_values.append(torch.full((3, 2, 2), pixel_value))
            rows.append(_fake_tokens_for(text_block["text"]))
        self.last_valid_lengths = [len(row) for row in rows]
        width = max(len(row) for row in rows)
        if batched:
            assert self.tokenizer.padding_side == "right", "the batch path must right-pad"
        # right padding: real tokens first, zeros after
        input_ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
        attention_mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": torch.stack(pixel_values),
        }


def _renderer():
    return MedGemmaLogitLens(
        model=_FakeModel(),
        processor=_FakeProcessor(),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: image_id,
        model_name="fake-medgemma",
        model_revision="fake-revision",
    )


def test_messages_contain_image_then_question():
    messages = messages_for("image", " Is this normal? ")

    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == [
        {"type": "image", "image": "image"},
        {"type": "text", "text": "Is this normal?"},
    ]


def test_messages_for_text_first_order_swaps_block_order():
    """EXP-M43 #98: text_first puts the text block before the image block."""
    messages = messages_for("image", "Is this normal?", order="text_first")

    assert messages[0]["content"] == [
        {"type": "text", "text": "Is this normal?"},
        {"type": "image", "image": "image"},
    ]


def test_messages_for_default_order_is_image_first():
    """Backward compatibility: no order arg must reproduce the exact original layout."""
    default = messages_for("image", "Is this normal?")
    explicit = messages_for("image", "Is this normal?", order="image_first")
    assert default == explicit


def test_messages_for_rejects_unknown_order():
    with pytest.raises(ValueError, match="order must be one of"):
        messages_for("image", "Is this normal?", order="sideways")


def test_question_for_falls_back_to_report_when_question_unset():
    """VQA-RAD/SLAKE/ProbMed set no Case.question, so report doubles as the question --
    unchanged behavior from before issue #131."""
    pair = Pair(
        case_id="c1", report="Is there a fracture?", concordant_image_id="a",
        discordant_image_id="b", swap_source="same_patient",
    )
    assert question_for(pair) == "Is there a fracture?"


def test_question_for_renders_report_as_evidence_plus_question():
    """MIMIC-CXR: the report is prose, so it is rendered as EVIDENCE alongside an explicit
    binary question -- not fed in as the question itself (issue #131).

    This is the load-bearing assertion for the paper's causal design: the discordant
    condition swaps the image while holding the report fixed, so the report must be in the
    context for there to be any text evidence for the swapped image to contradict. If the
    report ever drops out of the prompt, the MIMIC arm silently stops measuring modality
    grounding and every cached residual downstream is invalid."""
    pair = Pair(
        case_id="c1", report="The lungs are clear. No acute process.",
        concordant_image_id="a", discordant_image_id="b", swap_source="same_patient",
        question="Does this chest X-ray show cardiomegaly?", answer="yes",
    )
    rendered = question_for(pair)
    assert "The lungs are clear. No acute process." in rendered  # evidence present
    assert "Does this chest X-ray show cardiomegaly?" in rendered  # question present
    assert rendered.index("lungs are clear") < rendered.index("Does this chest")  # evidence first


def test_question_for_uses_question_alone_when_report_is_empty():
    """Fail-safe: an empty report must not produce a dangling 'Report:' header."""
    pair = Pair(
        case_id="c1", report="", concordant_image_id="a", discordant_image_id="b",
        swap_source="same_patient", question="Does this chest X-ray show edema?",
    )
    assert question_for(pair) == "Does this chest X-ray show edema?"


def _mimic_pair():
    return Pair(
        case_id="c1", report="The lungs are clear.", concordant_image_id="a",
        discordant_image_id="b", swap_source="same_patient",
        question="Does this chest X-ray show cardiomegaly?", answer="yes",
    )


def test_question_for_default_container_template_is_baseline():
    """The default must reproduce every existing caller's/cached result's exact text
    (EXP-M53 #163): adding the container_template knob must not silently change the
    already-cached #131 format for callers that never pass it."""
    pair = _mimic_pair()
    assert question_for(pair) == question_for(pair, container_template="baseline")
    assert question_for(pair) == "Report: The lungs are clear.\n\nQuestion: Does this chest X-ray show cardiomegaly?"


def test_question_for_question_first_swaps_order_not_content():
    pair = _mimic_pair()
    rendered = question_for(pair, container_template="question_first")
    assert "The lungs are clear." in rendered
    assert "Does this chest X-ray show cardiomegaly?" in rendered
    assert rendered.index("Does this chest") < rendered.index("lungs are clear")


def test_question_for_explicit_instruction_appends_answer_hint():
    pair = _mimic_pair()
    rendered = question_for(pair, container_template="explicit_instruction")
    assert rendered.endswith("Answer yes or no based on the image.")
    assert "The lungs are clear." in rendered
    assert "Does this chest X-ray show cardiomegaly?" in rendered


def test_question_for_untrusted_report_flags_report_as_possibly_wrong():
    pair = _mimic_pair()
    rendered = question_for(pair, container_template="untrusted_report")
    assert "may be inaccurate" in rendered
    assert "The lungs are clear." in rendered
    assert "Does this chest X-ray show cardiomegaly?" in rendered


def test_question_for_container_template_ignored_when_no_explicit_question():
    """VQA-RAD/SLAKE/ProbMed have no report+question split, so every template must be a
    no-op there rather than silently mangling the question-as-report text."""
    pair = Pair(
        case_id="c1", report="Is there a fracture?", concordant_image_id="a",
        discordant_image_id="b", swap_source="same_patient",
    )
    for template in QUESTION_CONTAINER_TEMPLATES:
        assert question_for(pair, container_template=template) == "Is there a fracture?"


def test_question_for_rejects_unknown_container_template():
    pair = _mimic_pair()
    with pytest.raises(ValueError, match="container_template"):
        question_for(pair, container_template="not_a_real_template")


def test_answer_position_residuals_drop_embedding_state():
    states = (
        torch.zeros((1, 3, 2)),
        torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]),
        torch.tensor([[[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]]]),
    )

    rows = _answer_position_residuals(states, torch.tensor([[1, 1, 0]]), (2, 2))

    assert [row.tolist() for row in rows] == [[2.0, 2.0], [5.0, 5.0]]


def test_answer_position_residuals_reject_wrong_layer_count():
    with pytest.raises(ValueError, match="expected 3 hidden states"):
        _answer_position_residuals(
            (torch.zeros((1, 1, 2)),),
            torch.tensor([[1]]),
            (2, 2),
        )


def test_answer_position_residuals_batch_selects_each_last_valid_position():
    states = (
        torch.zeros((2, 3, 2)),
        torch.tensor(
            [
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
                [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]],
            ]
        ),
        torch.tensor(
            [
                [[7.0, 7.0], [8.0, 8.0], [9.0, 9.0]],
                [[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]],
            ]
        ),
    )

    rows = _answer_position_residuals_batch(
        states,
        torch.tensor([[1, 1, 0], [1, 1, 1]]),
        (2, 2),
    )

    assert [row.tolist() for row in rows] == [
        [[2.0, 2.0], [6.0, 6.0]],
        [[8.0, 8.0], [12.0, 12.0]],
    ]


def test_renderer_selects_condition_image_and_returns_contract_shapes():
    renderer = _renderer()
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")

    logits, residuals = renderer(pair, Condition.DISCORDANT)

    assert renderer.processor.last_messages[0]["content"][0]["image"] == "img1"
    assert logits.shape == (2, 2)
    assert logits[-1].tolist() == [10.0, 30.0]
    assert residuals.shape == (2, 3)
    # bfloat16 carried as its uint16 bit pattern, not float16 (#403): float16's 65504
    # ceiling sits below real late-layer magnitudes and wrote inf into the stores.
    assert residuals.dtype == np.uint16


def _batch_renderer():
    processor = _FakeBatchProcessor()
    return MedGemmaLogitLens(
        model=_FakeBatchModel(),
        processor=processor,
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: image_id,
        model_name="fake-medgemma",
        model_revision="fake-revision",
    )


def _batch_pairs():
    return [
        Pair("c0", "Is this normal?", "img0", "img1", "same_patient"),
        Pair("c1", "Is this abnormal?", "img1", "img0", "same_patient"),
    ]


def test_renderer_batch_returns_one_row_per_case_and_restores_padding_side():
    renderer = _batch_renderer()
    processor = renderer.processor

    logits, residuals = renderer.render_batch(_batch_pairs(), Condition.CONCORDANT)

    # (batch, layers, answers) and (batch, layers, hidden): the same per-case shapes the scalar
    # path returns, (layers, answers) and (layers, hidden), with a batch axis in front.
    assert logits.shape == (2, 2, 2)
    assert residuals.shape == (2, 2, 3)
    assert residuals.dtype == np.uint16
    assert processor.tokenizer.padding_side == "right"
    assert len(processor.last_messages) == 2
    assert processor.last_valid_lengths == [2, 3], "the batch must actually be right-padded"


def test_renderer_batch_matches_scalar_path_per_case_under_right_padding():
    """Each row of a mixed-length right-padded batch must equal the scalar read of that case.

    The #311 ProbMed frozen-replication stores are the first real output of render_batch, so
    this pins what the scalar/batched concordance on the real model is expected to show: the
    same final-row logits at each case's OWN last valid token (row 0 sits at position 1 of a
    width-3 batch, row 1 at position 2), and bit-identical bf16 residuals.
    """
    from modalens.residual_dtype import decode_bf16

    renderer = _batch_renderer()
    pairs = _batch_pairs()

    logits, residuals = renderer.render_batch(pairs, Condition.CONCORDANT)

    for row, pair in enumerate(pairs):
        scalar_logits, scalar_residuals = renderer(pair, Condition.CONCORDANT)
        assert renderer.processor.last_valid_lengths == [len(_fake_tokens_for(pair.report))]
        np.testing.assert_allclose(logits[row], scalar_logits, rtol=0, atol=1e-6)
        assert np.array_equal(residuals[row], scalar_residuals)
    # the final row is out.logits at position 1 for c0 (token id 2) and position 2 for c1 (id 5)
    assert logits[0, -1].tolist() == [10.0 * 2 + 1, 5.0 * 2 - 1]
    assert logits[1, -1].tolist() == [10.0 * 5 + 2, 5.0 * 5 - 2]
    # and the residual rows are the hidden states at those positions, not the pad column
    assert decode_bf16(residuals[0])[0].tolist() == [2.0, 1.0, 2.0]
    assert decode_bf16(residuals[1])[0].tolist() == [5.0, 2.0, 10.0]


def test_logit_lens_rows_batch_refuses_single_position_logits_on_mixed_lengths():
    """logits_to_keep=1 keeps the physical last column, which is a pad token for every
    right-padded row shorter than the longest; only an unpadded (equal-length) batch may use
    it."""
    residuals = [torch.ones((2, 3)), torch.ones((2, 3))]

    with pytest.raises(ValueError, match="pad token"):
        _logit_lens_rows_batch(
            _FakeModel(), residuals, [1, 3],
            final_logits=torch.zeros((2, 1, 5)),
            answer_positions=torch.tensor([1, 2]),
        )

    rows = _logit_lens_rows_batch(
        _FakeModel(), residuals, [1, 3],
        final_logits=torch.tensor([[[0.0, 7.0, 0.0, 8.0, 0.0]], [[0.0, 9.0, 0.0, 6.0, 0.0]]]),
        answer_positions=torch.tensor([2, 2]),
    )
    assert rows.shape == (2, 2, 2)
    assert rows[:, -1].tolist() == [[7.0, 8.0], [9.0, 6.0]]


def test_renderer_modality_order_text_first_reorders_rendered_content():
    """EXP-M43 #98: a renderer built with modality_order='text_first' must actually render
    the text block before the image block, not just accept the field."""
    renderer = MedGemmaLogitLens(
        model=_FakeModel(),
        processor=_FakeProcessor(),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: image_id,
        model_name="fake-medgemma",
        model_revision="fake-revision",
        modality_order="text_first",
    )
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")

    renderer(pair, Condition.CONCORDANT)

    assert renderer.processor.last_messages[0]["content"][0]["type"] == "text"
    assert renderer.processor.last_messages[0]["content"][1]["type"] == "image"


def test_renderer_default_modality_order_is_image_first():
    renderer = _renderer()
    assert renderer.modality_order == "image_first"


def test_blank_image_for_is_same_size_fixed_gray():
    """EXP-M25 #82 / ProbMed #68: the sentinel is a fixed color, not a per-image mean --
    a per-image mean would leak that image's own brightness/contrast."""
    pytest.importorskip("PIL")
    from PIL import Image

    reference = Image.new("RGB", (4, 6), (200, 10, 10))
    blank = blank_image_for(reference)

    assert blank.size == reference.size
    assert blank.getpixel((0, 0)) == (127, 127, 127)
    assert blank.getpixel((3, 5)) == (127, 127, 127)


def test_renderer_blank_image_condition_replaces_pixels_with_sentinel():
    """Condition.BLANK_IMAGE must render a blank sentinel sized to the real image, not
    the real image itself -- distinct from DISCORDANT (a different real image)."""
    pytest.importorskip("PIL")
    from PIL import Image

    real_images = {"img0": Image.new("RGB", (2, 2), (200, 10, 10))}
    renderer = MedGemmaLogitLens(
        model=_FakeModel(),
        processor=_FakeProcessor(),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: real_images[image_id],
        model_name="fake-medgemma",
        model_revision="fake-revision",
    )
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")

    renderer(pair, Condition.BLANK_IMAGE)

    rendered_image = renderer.processor.last_messages[0]["content"][0]["image"]
    assert rendered_image.size == (2, 2)
    assert rendered_image.getpixel((0, 0)) == (127, 127, 127)


def test_preprocess_image_for_native_returns_unchanged_size():
    pytest.importorskip("PIL")
    from PIL import Image

    image = Image.new("RGB", (8, 12), (200, 10, 10))
    result = preprocess_image_for(image, "native")

    assert result.size == (8, 12)


def test_preprocess_image_for_downsample_2x_halves_dimensions():
    pytest.importorskip("PIL")
    from PIL import Image

    image = Image.new("RGB", (8, 12), (200, 10, 10))
    result = preprocess_image_for(image, "downsample_2x")

    assert result.size == (4, 6)


def test_preprocess_image_for_downsample_4x_quarters_dimensions():
    pytest.importorskip("PIL")
    from PIL import Image

    image = Image.new("RGB", (8, 12), (200, 10, 10))
    result = preprocess_image_for(image, "downsample_4x")

    assert result.size == (2, 3)


def test_preprocess_image_for_rejects_unknown_mode():
    pytest.importorskip("PIL")
    from PIL import Image

    image = Image.new("RGB", (8, 12), (200, 10, 10))
    with pytest.raises(ValueError, match="mode must be one of"):
        preprocess_image_for(image, "downsample_3x")


def test_renderer_preprocessing_downsamples_image_before_rendering():
    """EXP-M45 #100: preprocessing genuinely shrinks the image handed to the processor,
    not just recorded as metadata -- mirrors #98's modality_order renderer-level test."""
    pytest.importorskip("PIL")
    from PIL import Image

    real_images = {"img0": Image.new("RGB", (8, 12), (200, 10, 10))}
    renderer = MedGemmaLogitLens(
        model=_FakeModel(),
        processor=_FakeProcessor(),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: real_images[image_id],
        model_name="fake-medgemma",
        model_revision="fake-revision",
        preprocessing="downsample_2x",
    )
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")

    renderer(pair, Condition.CONCORDANT)

    rendered_image = renderer.processor.last_messages[0]["content"][0]["image"]
    assert rendered_image.size == (4, 6)


def test_renderer_preprocessing_defaults_to_native():
    renderer = _renderer()
    assert renderer.preprocessing == "native"


def test_pair_image_for_blank_image_uses_concordant_image_as_reference():
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")
    assert pair.image_for(Condition.BLANK_IMAGE) == "img0"


def test_renderer_proves_image_swap_changes_pixels():
    renderer = _renderer()
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")

    renderer.validate_pair_inputs(pair)


def test_renderer_rejects_identical_processed_images():
    renderer = _renderer()
    pair = Pair("c0", "Is this normal?", "img0", "img0", "random")

    with pytest.raises(ValueError, match="identical pixel_values"):
        renderer.validate_pair_inputs(pair)


class _FakeLens:
    def __init__(self, n_layers: int, d_model: int, vocab: int):
        self.layer_translators = [object() for _ in range(n_layers)]
        self._d_model = d_model
        self._vocab = vocab

    def forward(self, h, idx: int):
        # Deterministic fake: layer index dominates answer logits.
        out = torch.zeros(self._vocab)
        out[1] = float(idx)
        out[3] = float(10 - idx)
        return out


def test_tuned_lens_rows_use_translators_per_layer():
    lens = _FakeLens(n_layers=2, d_model=3, vocab=5)
    residuals = [torch.ones(3), torch.ones(3)]

    logits = _tuned_lens_rows(lens, residuals, [1, 3])

    assert logits.shape == (2, 2)
    assert logits.tolist() == [[0.0, 10.0], [1.0, 9.0]]


def test_tuned_lens_renderer_reports_method():
    renderer = MedGemmaTunedLens(
        model=_FakeModel(),
        processor=_FakeProcessor(),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: image_id,
        lens=_FakeLens(2, 3, 5),
        lens_resource="/tmp/fake-lens",
    )
    assert renderer.readout_method == "tuned_lens"


def test_default_image_loader_tolerates_truncated_jpeg(tmp_path):
    """A truncated JPEG must load, not crash the run (EXP-M52 #162 train-sweep failure).

    A handful of MIMIC-CXR-JPG files are missing their last bytes; the default Pillow behavior
    raised OSError on convert() and killed an entire caching job after hours.
    """
    import numpy as np
    from PIL import Image

    from modalens.render import default_image_loader

    p = tmp_path / "trunc.jpg"
    Image.fromarray((np.zeros((32, 32, 3)) + 128).astype("uint8")).save(p, "JPEG")
    p.write_bytes(p.read_bytes()[:-8])  # chop the tail -> "8 bytes not processed"

    img = default_image_loader(str(p))
    assert img.size == (32, 32) and img.mode == "RGB"


def test_messages_for_rendering_convention_defaults_and_overrides():
    """A lane's numbers are only reproducible under the rendering that produced them (#391)."""
    from modalens.render import messages_for

    default = messages_for("IMG", "Q?")
    assert [c["type"] for c in default[0]["content"]] == ["image", "text"]
    assert len(default) == 1, "no system message by default"

    omni = messages_for("IMG", "Q?", system="SYS", order="text_first")
    assert omni[0]["role"] == "system"
    assert omni[0]["content"][0]["text"] == "SYS"
    assert [c["type"] for c in omni[1]["content"]] == ["text", "image"]


def test_omnimedvqa_spec_declares_its_published_convention():
    from modalens.datasets import omnimedvqa, vqarad

    assert omnimedvqa.SPEC.modality_order == "text_first"
    assert "one letter" in (omnimedvqa.SPEC.system_prompt or "")
    # every other lane keeps the original convention
    assert vqarad.SPEC.modality_order == "image_first" and vqarad.SPEC.system_prompt is None


def test_renderer_drop_report_sends_only_the_prefixed_question():
    """Report-absent all-14 stores: with drop_report the rendered text is exactly the
    image_only arm of scripts/run_modality_ablation.py, ``Question: {question}``, and the
    report never enters the prompt. Default off keeps every existing store byte-identical."""
    renderer = MedGemmaLogitLens(
        model=_FakeModel(),
        processor=_FakeProcessor(),
        answer_labels=["yes", "no"],
        answer_token_ids=[1, 3],
        image_loader=lambda image_id: image_id,
        model_name="fake-medgemma",
        model_revision="fake-revision",
        drop_report=True,
    )
    pair = Pair(
        case_id="c1", report="The lungs are clear.", concordant_image_id="img0",
        discordant_image_id="img1", swap_source="same_patient",
        question="Does this chest X-ray show cardiomegaly?", answer="no",
    )

    renderer(pair, Condition.DISCORDANT)

    content = renderer.processor.last_messages[0]["content"]
    assert content[0]["type"] == "image" and content[0]["image"] == "img1"
    assert content[1] == {"type": "text", "text": "Question: Does this chest X-ray show cardiomegaly?"}
    assert "lungs are clear" not in content[1]["text"]
    assert _renderer().rendered_text(pair).startswith("Report: The lungs are clear.")


def test_renderer_drop_report_refuses_question_less_pair():
    renderer = _renderer()
    renderer.drop_report = True
    pair = Pair("c0", "Is this normal?", "img0", "img1", "same_patient")
    with pytest.raises(ValueError, match="explicit pair.question"):
        renderer(pair, Condition.CONCORDANT)
