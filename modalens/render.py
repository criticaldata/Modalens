"""Multimodal MedGemma forward + residual/readout extraction (GL-01 #48 / GL-03 #50).

This module owns only the model-to-pipeline seam. ``MedGemmaLogitLens`` is the explicitly
labelled logit-lens baseline. ``MedGemmaTunedLens`` loads a trained GL-03 checkpoint and
applies per-layer translators before the unembedding.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lens import TunedLensReadout, answer_token_ids_for, load_tuned_lens_for_medgemma
from .residual_dtype import assert_finite_residuals, encode_bf16
from .schema import Condition, Pair

DEFAULT_MODEL = "google/medgemma-27b-it"
DEFAULT_REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
PROMPT_VERSION = "vqa-image-question-v1"


def default_image_loader(image_id: str):
    """Load an image id as RGB without importing Pillow in numpy-only workflows.

    Tolerates truncated JPEGs. A handful of MIMIC-CXR-JPG files are missing their last few
    bytes, and by default Pillow raises ``OSError: image file is truncated`` on
    ``.convert()``, which used to crash an entire caching run after hours of work (a single
    bad file in a 15k-case pool, EXP-M52 #162). ``LOAD_TRUNCATED_IMAGES`` lets Pillow decode
    what is present and pad the rest; on a multi-megabyte chest radiograph the missing tail is
    a few edge pixels, negligible for a residual-stream readout and far better than losing the
    whole run. The decoded image is materialized (``.load()``) before the file handle closes.
    """
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True

    path = Path(image_id)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


_PREPROCESSING_MODES = ("native", "downsample_2x", "downsample_4x")


def preprocess_image_for(image, mode: str = "native"):
    """Vary the effective visual detail reaching the model (EXP-M45 #100).

    ``"native"`` (default): unchanged, today's behavior. ``"downsample_Nx"``: shrink the
    image to 1/N its width and height, then leave it at that size -- the HF processor's own
    internal resize back up to its fixed model input size does not recover the detail lost
    in the downsample step, so this genuinely reduces the information reaching the model
    without needing to know or replicate the processor's target resolution.
    """
    if mode == "native":
        return image
    if mode not in _PREPROCESSING_MODES:
        raise ValueError(f"mode must be one of {_PREPROCESSING_MODES}, got {mode!r}")
    from PIL import Image

    factor = int(mode.split("_")[1].rstrip("x"))
    width, height = image.size
    small_size = (max(1, width // factor), max(1, height // factor))
    return image.resize(small_size, Image.Resampling.BICUBIC)


def blank_image_for(reference_image, color: tuple[int, int, int] = (127, 127, 127)):
    """A blank sentinel image the same size as ``reference_image`` (EXP-M25 #82 / ProbMed #68).

    Fixed neutral-gray fill, not a per-image or dataset mean: a per-image mean would leak
    coarse brightness/contrast information about that image's own content, which defeats
    the point of testing whether the model uses *any* image at all. Shared across datasets
    (not MIMIC-specific) -- reused via ``Condition.BLANK_IMAGE`` in ``build_inputs`` below.
    """
    from PIL import Image

    return Image.new("RGB", reference_image.size, color)


_MODALITY_ORDERS = ("image_first", "text_first")


def messages_for(image, question: str, order: str = "image_first", *,
                 system: str | None = None) -> list[dict]:
    """Build the versioned MedGemma image-question conversation.

    ``order`` (EXP-M43 #98): ``"image_first"`` (default, original behavior) puts the image
    block before the text block; ``"text_first"`` swaps them, to test whether the model
    commits to a text-derived answer before it ever attends to the image (a mundane
    architectural explanation for text dominance, distinct from a deep grounding failure).

    ``system`` prepends a system turn, defaulting to none so existing callers are unchanged.
    A lane's published numbers are only reproducible under the rendering that produced them:
    caching OmniMedVQA without its system prompt and image-first instead of text-first moved
    269 of 427 predictions and the image-ignoring rate by 0.17 (#391) -- a different experiment
    wearing the same name.
    """
    question = str(question).strip()
    if not question:
        raise ValueError("question/report must be non-empty")
    if order not in _MODALITY_ORDERS:
        raise ValueError(f"order must be one of {_MODALITY_ORDERS}, got {order!r}")
    image_block = {"type": "image", "image": image}
    text_block = {"type": "text", "text": question}
    content = [image_block, text_block] if order == "image_first" else [text_block, image_block]
    messages = [{"role": "user", "content": content}]
    if system:
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
    return messages


#: The container templates EXP-M53 #163 sweeps. Each varies how the (fixed) report and
#: question are packaged into the rendered text, never the question's own phrasing (that
#: axis already belongs to EXP-M42 #97's ``question_for_finding(template=...)``, and #163's
#: own issue text asks to coordinate rather than duplicate that arm). ``"baseline"`` is the
#: original #131 format and stays the default so every existing caller/cached result is
#: unaffected. ``"untrusted_report"`` is the mitigation arm: telling the model the report may
#: be wrong is the cheap, deployment-relevant intervention #163 flags as the interesting one.
QUESTION_CONTAINER_TEMPLATES = (
    "baseline", "question_first", "explicit_instruction", "untrusted_report",
)


def question_for(pair: Pair, container_template: str = "baseline") -> str:
    """The literal user-turn text rendered to the model (issue #131 / GL-06 #74).

    Two shapes, and the distinction is the whole experiment:

    * **No explicit question** (VQA-RAD/SLAKE/ProbMed): ``report`` already IS the literal
      question, so it is rendered alone. Unchanged behavior; ``container_template`` is
      ignored here since there is no report/question pair to package.
    * **Explicit question** (MIMIC-CXR): the report is clinical prose, not a question, so
      BOTH are rendered -- the report as text evidence, then the closed binary question.

    The second case is load-bearing for the paper, not cosmetic. The concordant/discordant
    manipulation swaps the image while holding the report fixed, so the report has to be
    *in the context* for there to be any text evidence for the swapped image to contradict.
    Rendering the question alone would silently turn the MIMIC arm into an image-substitution
    sensitivity test with no text to be dominant over, and "a text-dominant model sticks with
    the original report's label" (EXP-M00 / GL-06 #74) would not be measurable at all.

    ``container_template`` (EXP-M53 #163), one of ``QUESTION_CONTAINER_TEMPLATES``:

    * ``"baseline"``: the original ``Report: ...\\n\\nQuestion: ...`` format (#131).
    * ``"question_first"``: swaps the order, question then report, to check the headline
      result is not an artifact of which comes first in context.
    * ``"explicit_instruction"``: appends "Answer yes or no based on the image." -- if
      merely telling the model to look at the image moves the flip rate, the low baseline
      rate was partly an instruction-following gap, not pure text dominance.
    * ``"untrusted_report"``: reframes the report as "A prior report states: ... (this may
      be inaccurate)". The mitigation arm: if flagging the report as possibly wrong recovers
      image sensitivity, that is a cheap, deployment-relevant fix in its own right.
    """
    if pair.question is None:
        return pair.report
    report = (pair.report or "").strip()
    if not report:
        return pair.question
    question = pair.question
    if container_template == "baseline":
        return f"Report: {report}\n\nQuestion: {question}"
    if container_template == "question_first":
        return f"Question: {question}\n\nReport: {report}"
    if container_template == "explicit_instruction":
        return f"Report: {report}\n\nQuestion: {question}\n\nAnswer yes or no based on the image."
    if container_template == "untrusted_report":
        return (
            f"A prior report states: {report} (this may be inaccurate)\n\nQuestion: {question}"
        )
    raise ValueError(
        f"container_template must be one of {QUESTION_CONTAINER_TEMPLATES}, "
        f"got {container_template!r}"
    )


def prompt_context_for(
    processor, question: str = "Question", order: str = "image_first", *,
    system: str | None = None,
) -> str:
    """Return the exact serialized generation-prompt context used for answer tokenization.

    ``order`` must match the real render order (see ``messages_for``) -- ``answer_token_ids_for``
    depends on the exact serialized context, and reordering the image/text blocks can shift
    where the answer position falls in the tokenized template.
    """
    placeholder = object()
    messages = messages_for(placeholder, question, order=order, system=system)
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )


@dataclass
class MedGemmaLogitLens:
    """Callable MedGemma renderer satisfying ``cache_readouts``' injected contract."""

    model: object
    processor: object
    answer_labels: list[str]
    answer_token_ids: list[int]
    image_loader: Callable[[str], object] = default_image_loader
    model_name: str = DEFAULT_MODEL
    model_revision: str = DEFAULT_REVISION
    prompt_version: str = PROMPT_VERSION
    modality_order: str = "image_first"
    preprocessing: str = "native"
    system_prompt: str | None = None
    #: Drop the report from the rendered text and send ``Question: {pair.question}`` with the
    #: image (the exact ``image_only`` prompt of ``scripts/run_modality_ablation.py``). This
    #: is the report-absent side of the report-present vs report-absent factorial on the
    #: all-14-findings unit: the same 3,199 pairs x 14 finding questions x both images as the
    #: per-finding headline stores, with only the report removed. Default off, so every
    #: existing store is byte-identical.
    drop_report: bool = False

    @classmethod
    def load(
        cls,
        answer_labels: list[str],
        *,
        model_name: str = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        device_map: str = "auto",
        image_loader: Callable[[str], object] = default_image_loader,
        modality_order: str = "image_first",
        preprocessing: str = "native",
        system_prompt: str | None = None,
        drop_report: bool = False,
    ) -> MedGemmaLogitLens:
        """Load the pinned multimodal MedGemma checkpoint in bfloat16."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if model_name.endswith("-text-it"):
            raise ValueError("the text-only MedGemma checkpoint cannot test image grounding")
        processor = AutoProcessor.from_pretrained(model_name, revision=revision)
        # the answer ids must resolve in the SAME serialized context the prompt uses
        context = prompt_context_for(processor, order=modality_order, system=system_prompt)
        answer_ids = answer_token_ids_for(answer_labels, processor, prompt_context=context)
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            revision=revision,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        model.eval()
        return cls(
            model=model,
            processor=processor,
            answer_labels=list(answer_labels),
            answer_token_ids=answer_ids,
            image_loader=image_loader,
            model_name=model_name,
            model_revision=revision,
            modality_order=modality_order,
            preprocessing=preprocessing,
            system_prompt=system_prompt,
            drop_report=drop_report,
        )

    @property
    def readout_method(self) -> str:
        return "logit_lens"

    def rendered_text(self, pair: Pair) -> str:
        """The user-turn text this renderer sends for ``pair``.

        With ``drop_report`` the report never enters the prompt: the text is exactly the
        ``image_only`` arm of ``scripts/run_modality_ablation.py`` (``Question: {question}``),
        so the all-14 report-absent stores are comparable to cell D's one-question-per-case
        number. It refuses a question-less pair, where the report IS the question and dropping
        it would leave an empty prompt.
        """
        if not self.drop_report:
            return question_for(pair)
        question = (pair.question or "").strip()
        if not question:
            raise ValueError(
                f"drop_report needs an explicit pair.question (case {pair.case_id!r} has "
                "none); for a question-less dataset the report is the question"
            )
        return f"Question: {question}"

    def build_inputs(self, pair: Pair, condition: Condition):
        import torch

        image = self.image_loader(pair.image_for(condition))
        if condition == Condition.BLANK_IMAGE:
            image = blank_image_for(image)
        else:
            image = preprocess_image_for(image, self.preprocessing)
        inputs = self.processor.apply_chat_template(
            messages_for(image, self.rendered_text(pair), order=self.modality_order,
                         system=self.system_prompt),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        if "pixel_values" not in inputs:
            raise ValueError(
                "processed MedGemma inputs contain no pixel_values; image grounding cannot be tested"
            )
        device = _model_input_device(self.model)
        dtype = getattr(self.model, "dtype", None)
        moved = {}
        for key, value in inputs.items():
            if not hasattr(value, "to"):
                moved[key] = value
            elif torch.is_floating_point(value) and dtype is not None:
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        return moved

    def validate_pair_inputs(self, pair: Pair) -> None:
        """Prove the concordant and discordant images produce different image tensors."""
        import torch

        concordant = self.build_inputs(pair, Condition.CONCORDANT)["pixel_values"]
        discordant = self.build_inputs(pair, Condition.DISCORDANT)["pixel_values"]
        if concordant.shape != discordant.shape:
            return
        if torch.equal(concordant, discordant):
            raise ValueError(
                f"image swap for case {pair.case_id!r} produced identical pixel_values"
            )

    def __call__(
        self,
        pair: Pair,
        condition: Condition,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        inputs = self.build_inputs(pair, condition)
        with torch.inference_mode():
            output = self.model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
            residuals = _answer_position_residuals(
                output.hidden_states,
                inputs.get("attention_mask"),
                _decoder_shape(self.model),
            )
            logits = _logit_lens_rows(
                self.model,
                residuals,
                self.answer_token_ids,
                final_logits=output.logits,
            )
        residual_array = _stack_residuals_for_storage(
            residuals, context="logit-lens residual"
        )
        return logits, residual_array

    def render_batch(
        self,
        pairs: Sequence[Pair],
        condition: Condition,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render several cases together, preserving one row per case.

        The scalar path above is the compatibility path used by existing callers and cached
        results.  ProbMed's fresh holdout is large enough that its one-case-at-a-time loop leaves
        a substantial amount of GPU time between forwards.  This optional path batches the same
        prompts and images, right-pads the decoder inputs, and selects each example's final valid
        token from its attention mask.  It is deliberately opt-in so changing the batch size
        cannot silently change an established result.

        Returns ``(logits, residuals)`` with shapes ``(batch, layers, answers)`` and
        ``(batch, layers, hidden_size)``.  The latter retains the store's existing bfloat16-as-
        uint16 encoding.
        """
        import torch

        if not pairs:
            raise ValueError("render_batch requires at least one pair")
        if self.readout_method != "logit_lens":
            raise NotImplementedError(
                "render_batch currently supports the logit-lens renderer only"
            )

        inputs = self.build_inputs_batch(pairs, condition)
        with torch.inference_mode():
            output = self.model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
                # Right padding preserves each unpadded token's position, but the final valid
                # token is not necessarily the physical last column.  Keep the full final-logit
                # row so _logit_lens_rows_batch can select a different position per example.
                logits_to_keep=0,
            )
            residuals = _answer_position_residuals_batch(
                output.hidden_states,
                inputs.get("attention_mask"),
                _decoder_shape(self.model),
            )
            answer_positions = inputs["attention_mask"].to(dtype=torch.long).sum(dim=1) - 1
            logits = _logit_lens_rows_batch(
                self.model,
                residuals,
                self.answer_token_ids,
                final_logits=output.logits,
                answer_positions=answer_positions,
            )
        residual_array = _stack_residuals_for_storage(
            residuals, context="batched logit-lens residual"
        )
        # _stack_residuals_for_storage follows the layer-first convention used internally;
        # callers of this method receive one contiguous row per input case.
        return logits, np.transpose(residual_array, (1, 0, 2))

    def build_inputs_batch(self, pairs: Sequence[Pair], condition: Condition):
        """Build a right-padded multimodal batch for :meth:`render_batch`."""
        import torch

        if not pairs:
            raise ValueError("build_inputs_batch requires at least one pair")
        conversations = []
        for pair in pairs:
            image = self.image_loader(pair.image_for(condition))
            if condition == Condition.BLANK_IMAGE:
                image = blank_image_for(image)
            else:
                image = preprocess_image_for(image, self.preprocessing)
            conversations.append(
                messages_for(
                    image,
                    question_for(pair),
                    order=self.modality_order,
                    system=self.system_prompt,
                )
            )

        # Keep the same absolute positions as the scalar path.  Left padding would shift every
        # image/text token under Gemma's position encoding and changes the scientific input, even
        # though selecting the last valid token would appear superficially correct.  With right
        # padding, the full final-logit row is selected per example below.  Temporarily set the
        # processor for this batch call and restore it immediately; scalar callers keep their
        # original state.
        pad_owner = getattr(self.processor, "tokenizer", None) or self.processor
        old_padding_side = getattr(pad_owner, "padding_side", None)
        if old_padding_side is not None:
            pad_owner.padding_side = "right"
        try:
            inputs = self.processor.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            )
        finally:
            if old_padding_side is not None:
                pad_owner.padding_side = old_padding_side
        if "pixel_values" not in inputs:
            raise ValueError(
                "processed MedGemma inputs contain no pixel_values; image grounding cannot be tested"
            )

        device = _model_input_device(self.model)
        dtype = getattr(self.model, "dtype", None)
        moved = {}
        for key, value in inputs.items():
            if not hasattr(value, "to"):
                moved[key] = value
            elif torch.is_floating_point(value) and dtype is not None:
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        return moved


@dataclass
class MedGemmaTunedLens(MedGemmaLogitLens):
    """MedGemma renderer using a trained tuned-lens checkpoint (GL-03)."""

    lens: object = None
    lens_resource: str = ""

    @classmethod
    def load(
        cls,
        answer_labels: list[str],
        *,
        lens_resource: str,
        model_name: str = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        device_map: str = "auto",
        image_loader: Callable[[str], object] = default_image_loader,
        modality_order: str = "image_first",
        preprocessing: str = "native",
        system_prompt: str | None = None,
        drop_report: bool = False,
    ) -> MedGemmaTunedLens:
        """Load multimodal MedGemma and attach translators from ``lens_resource``.

        ``system_prompt`` must be accepted and forwarded even though this class does not use
        it directly: it belongs to the underlying renderer, and the two lenses have to build
        the SAME prompt or their readouts are not comparable, which is the premise of #91's
        logit-versus-tuned comparison. It was added to ``MedGemmaLogitLens.load`` with the
        per-dataset ``DatasetSpec`` and never here, so ``modalens cache --lens`` raised
        ``TypeError: unexpected keyword argument 'system_prompt'`` for every tuned-lens run
        and no tuned-lens store could be built at all (#461). Stores cached before the knob
        landed are unaffected; this blocks new ones.
        """
        if not lens_resource:
            raise ValueError("lens_resource is required for MedGemmaTunedLens")
        base = MedGemmaLogitLens.load(
            answer_labels,
            model_name=model_name,
            revision=revision,
            device_map=device_map,
            image_loader=image_loader,
            modality_order=modality_order,
            preprocessing=preprocessing,
            system_prompt=system_prompt,
            drop_report=drop_report,
        )
        lens = load_tuned_lens_for_medgemma(base.model, lens_resource)
        device = _model_input_device(base.model)
        lens = lens.to(device)
        lens.eval()
        return cls(
            model=base.model,
            processor=base.processor,
            answer_labels=base.answer_labels,
            answer_token_ids=base.answer_token_ids,
            image_loader=image_loader,
            model_name=base.model_name,
            model_revision=base.model_revision,
            prompt_version=base.prompt_version,
            modality_order=base.modality_order,
            preprocessing=base.preprocessing,
            drop_report=base.drop_report,
            lens=lens,
            lens_resource=str(lens_resource),
        )

    @property
    def readout_method(self) -> str:
        return "tuned_lens"

    def __call__(
        self,
        pair: Pair,
        condition: Condition,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        if self.lens is None:
            raise ValueError("MedGemmaTunedLens.lens is not loaded")
        inputs = self.build_inputs(pair, condition)
        with torch.inference_mode():
            output = self.model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
            residuals = _answer_position_residuals(
                output.hidden_states,
                inputs.get("attention_mask"),
                _decoder_shape(self.model),
            )
            logits = _tuned_lens_rows(self.lens, residuals, self.answer_token_ids)
        residual_array = _stack_residuals_for_storage(
            residuals, context="tuned-lens residual"
        )
        return logits, residual_array


def _decoder_shape(model) -> tuple[int, int]:
    config = getattr(model.config, "text_config", model.config)
    return int(config.num_hidden_layers), int(config.hidden_size)


def decoder_shape(model) -> tuple[int, int]:
    """Public wrapper returning (num_hidden_layers, hidden_size) (#436)."""
    return _decoder_shape(model)


def free_max_memory(headroom: float = 0.85) -> dict[int, str]:
    """Per-GPU caps sized from ACTUAL free memory, for ``from_pretrained(max_memory=...)``.

    ``device_map="auto"`` sizes from each card's TOTAL memory and a hardcoded ``"cuda:0"``
    ignores the question entirely, so on a shared box either one collides with whoever is
    already resident -- a driver asking for 51GB on a card holding someone else's 75GB job
    fails at load, while the box as a whole has plenty free.

    **Set ``CUDA_VISIBLE_DEVICES`` to the card(s) actually allocated to you before calling
    this.** It sizes whatever it can see, and on a shared box "what it can see" is everyone
    else's GPUs too -- unpinned, a 27B run spread itself over all eight cards and squatted
    ~48GB of other people's headroom, which also made it thrash (a 10-minute arm took 7 hours
    against 242k allocator OOM warnings) while its own idle card sat 69GB free. MedGemma-27B
    is ~54GB in bf16 and fits on one 80GB card, so pinning is usually both the polite and the
    fast choice; this helper is for when it genuinely does not fit.

    ``headroom`` is the fraction of free memory to claim, leaving the rest for activations.
    """
    import torch

    if not torch.cuda.is_available():
        return {}
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2 ** 30)}GiB"
    return caps


def _model_input_device(model):
    device = getattr(model, "device", None)
    if device is not None and str(device) != "meta":
        return device
    return next(model.parameters()).device


def _stack_residuals_for_storage(residuals: list, *, context: str) -> np.ndarray:
    """Stack per-layer residuals into the store's bfloat16-as-uint16 array (#403).

    The decoder runs in bfloat16; casting to float16 on the way out narrowed the exponent
    range below what the late layers actually reach and wrote ``inf`` into the committed
    stores. Values go to float32 first (lossless from bfloat16), are checked, and are then
    encoded to bfloat16's bit pattern, which holds the range at the same 2 bytes per value.
    """
    import torch

    stacked = np.stack(
        [state.detach().to(dtype=torch.float32).cpu().numpy() for state in residuals],
        axis=0,
    )
    assert_finite_residuals(stacked, context=context)
    return encode_bf16(stacked)


def _answer_position_residuals(
    hidden_states,
    attention_mask,
    expected_shape: tuple[int, int],
) -> list:
    """Map ``n_layers + 1`` HF states to one answer-position vector per decoder block."""
    n_layers, d_model = expected_shape
    if hidden_states is None or len(hidden_states) != n_layers + 1:
        got = None if hidden_states is None else len(hidden_states)
        raise ValueError(f"expected {n_layers + 1} hidden states (embeddings + layers), got {got}")
    if attention_mask is None or tuple(attention_mask.shape[:1]) != (1,):
        raise ValueError("rendering requires a batch-size-one attention_mask")
    valid_positions = attention_mask[0].nonzero(as_tuple=False).reshape(-1)
    if valid_positions.numel() == 0:
        raise ValueError("attention_mask contains no valid prompt token")
    position = int(valid_positions[-1].item())
    rows = [state[0, position, :] for state in hidden_states[1:]]
    if any(row.ndim != 1 or int(row.shape[0]) != d_model for row in rows):
        raise ValueError(f"decoder residuals must each have shape ({d_model},)")
    return rows


def answer_position_residuals(
    hidden_states: tuple | list,
    attention_mask,
    *,
    n_layers: int,
    d_model: int,
) -> list:
    """Public wrapper extracting last-prompt-token decoder residuals (#436)."""
    return _answer_position_residuals(
        hidden_states, attention_mask, n_layers=n_layers, d_model=d_model
    )


def _answer_position_residuals_batch(
    hidden_states,
    attention_mask,
    expected_shape: tuple[int, int],
) -> list:
    """Select each example's last valid prompt position from a right-padded batch."""
    import torch

    n_layers, d_model = expected_shape
    if hidden_states is None or len(hidden_states) != n_layers + 1:
        got = None if hidden_states is None else len(hidden_states)
        raise ValueError(f"expected {n_layers + 1} hidden states (embeddings + layers), got {got}")
    if attention_mask is None or attention_mask.ndim != 2:
        raise ValueError("batched rendering requires a rank-2 attention_mask")
    batch_size = int(attention_mask.shape[0])
    if batch_size < 1:
        raise ValueError("batched rendering requires a non-empty batch")
    positions = attention_mask.to(dtype=torch.long).sum(dim=1) - 1
    if bool((positions < 0).any()):
        raise ValueError("attention_mask contains an empty prompt")
    rows = []
    for state in hidden_states[1:]:
        if state.ndim != 3 or int(state.shape[0]) != batch_size:
            raise ValueError("batched decoder residuals must have shape (batch, sequence, hidden)")
        batch_idx = torch.arange(batch_size, device=state.device)
        row = state[batch_idx, positions.to(device=state.device), :]
        if row.ndim != 2 or int(row.shape[1]) != d_model:
            raise ValueError(f"decoder residuals must each have shape (batch, {d_model})")
        rows.append(row)
    return rows


def _logit_lens_rows(model, residuals: list, answer_token_ids: list[int], final_logits) -> np.ndarray:
    """Project block residuals through the final norm/unembedding and return candidate logits."""
    import torch

    if not answer_token_ids:
        raise ValueError("answer_token_ids must be non-empty")
    decoder = TunedLensReadout._unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    final_norm = getattr(decoder_core, "norm", None)
    get_output_embeddings = getattr(model, "get_output_embeddings", lambda: None)
    output_embeddings = get_output_embeddings()
    if output_embeddings is None and hasattr(decoder, "get_output_embeddings"):
        output_embeddings = decoder.get_output_embeddings()
    if final_norm is None or output_embeddings is None:
        raise ValueError("could not locate decoder final norm/output embeddings for logit lens")
    projection_device = next(final_norm.parameters()).device
    embedding_device = next(output_embeddings.parameters()).device
    rows = []
    for state in residuals[:-1]:
        state = state.to(device=projection_device)
        normalized = final_norm(state).to(device=embedding_device)
        vocab_logits = output_embeddings(normalized)
        rows.append(vocab_logits[answer_token_ids].detach().float().cpu())
    final_row = final_logits.reshape(-1, final_logits.shape[-1])[-1, answer_token_ids]
    rows.append(final_row.detach().float().cpu())
    return torch.stack(rows, dim=0).numpy()


def logit_lens_rows(model, residuals: list, answer_token_ids: list[int], final_logits) -> np.ndarray:
    """Public wrapper projecting per-layer residuals to candidate answer logits (#436)."""
    return _logit_lens_rows(model, residuals, answer_token_ids, final_logits)


def _logit_lens_rows_batch(
    model,
    residuals: list,
    answer_token_ids: list[int],
    final_logits,
    answer_positions,
) -> np.ndarray:
    """Project batched residuals and return ``(batch, layers, answers)``."""
    import torch

    if not answer_token_ids:
        raise ValueError("answer_token_ids must be non-empty")
    if not residuals or residuals[0].ndim != 2:
        raise ValueError("batched logit-lens rows require residuals shaped (batch, hidden)")
    batch_size = int(residuals[0].shape[0])
    decoder = TunedLensReadout._unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    final_norm = getattr(decoder_core, "norm", None)
    get_output_embeddings = getattr(model, "get_output_embeddings", lambda: None)
    output_embeddings = get_output_embeddings()
    if output_embeddings is None and hasattr(decoder, "get_output_embeddings"):
        output_embeddings = decoder.get_output_embeddings()
    if final_norm is None or output_embeddings is None:
        raise ValueError("could not locate decoder final norm/output embeddings for logit lens")

    rows = []
    for state in residuals[:-1]:
        if state.ndim != 2 or int(state.shape[0]) != batch_size:
            raise ValueError("batched residual rows must have a consistent batch dimension")
        state = state.to(device=next(final_norm.parameters()).device)
        normalized = final_norm(state)
        normalized = normalized.to(device=next(output_embeddings.parameters()).device)
        vocab_logits = output_embeddings(normalized)
        rows.append(vocab_logits[..., answer_token_ids].detach().float())

    answer_positions = answer_positions.to(device=final_logits.device, dtype=torch.long)
    batch_idx = torch.arange(batch_size, device=final_logits.device)
    if final_logits.ndim == 3 and int(final_logits.shape[1]) == 1:
        # A single kept position is the physical last column. Under right padding that column
        # is a pad token for every row shorter than the longest one, so it is each row's answer
        # position only when no row was padded, i.e. all prompts have the same length.
        if bool((answer_positions != answer_positions[0]).any()):
            raise ValueError(
                "batched model logits keep a single position but the batch is right-padded to "
                "mixed lengths, so the last column would read a pad token; run the model with "
                "logits_to_keep=0 so each row's own answer position can be selected"
            )
        final_row = final_logits[:, -1, answer_token_ids]
    elif final_logits.ndim == 3:
        final_row = final_logits[batch_idx, answer_positions, :][:, answer_token_ids]
    elif final_logits.ndim == 2:
        final_row = final_logits[:, answer_token_ids]
    else:
        raise ValueError("batched model logits must have rank 2 or 3")
    rows.append(final_row.detach().float())
    return torch.stack(rows, dim=1).cpu().numpy()


def _tuned_lens_rows(lens, residuals: list, answer_token_ids: list[int]) -> np.ndarray:
    """Apply trained translators then unembed; return candidate-answer logits."""
    import torch

    if not answer_token_ids:
        raise ValueError("answer_token_ids must be non-empty")
    n_translators = len(lens.layer_translators)
    if len(residuals) != n_translators:
        raise ValueError(
            f"tuned lens has {n_translators} translators but got {len(residuals)} residuals"
        )
    rows = []
    for idx, state in enumerate(residuals):
        vocab_logits = lens.forward(state, idx=idx)
        rows.append(vocab_logits[..., answer_token_ids].detach().float().cpu().reshape(-1))
    return torch.stack(rows, dim=0).numpy()


def render_and_readout(
    pair: Pair,
    condition: Condition,
    readout: TunedLensReadout,
    image_loader,
) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility adapter for a trained ``TunedLensReadout``.

    New baseline runs should use :class:`MedGemmaLogitLens`. This path remains for GL-03 once
    a verified MedGemma tuned-lens checkpoint exists.
    """
    image = image_loader(pair.image_for(condition))
    inputs = readout.processor.apply_chat_template(
        messages_for(image, question_for(pair)),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if "pixel_values" not in inputs:
        raise ValueError("processed MedGemma inputs contain no pixel_values")
    device = _model_input_device(readout.model)
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    import torch

    with torch.inference_mode():
        output = readout.model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
            logits_to_keep=1,
        )
        residuals = _answer_position_residuals(
            output.hidden_states,
            inputs.get("attention_mask"),
            _decoder_shape(readout.model),
        )
        readout_array = readout.readout(residuals)
    residual_array = _stack_residuals_for_storage(residuals, context="readout residual")
    return readout_array, residual_array
