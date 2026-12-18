#!/usr/bin/env python3
"""Second model family for the one-question MIMIC-CXR image-swap audit.

The MIMIC report-presence result (cell D record on this branch) is a MedGemma-27B number: with
the report in the prompt the answer follows the report and barely moves when the image is
swapped, with the report removed the swap moves it more. To say whether that effect is specific
to MedGemma the same four cells are re-run, one question per case, on a non-Gemma
vision-language model already on disk, Qwen/Qwen3.5-9B (post-trained, image-text-to-text).

Cells, identical prompts and images to scripts/run_modality_ablation.py:

* ``report_concordant``    "Report: <report>\\n\\nQuestion: <question>", image first, own image
* ``report_discordant``    same prompt, the substituted image
* ``noreport_concordant``  "Question: <question>", image first, own image
* ``noreport_discordant``  same prompt, the substituted image

Readout: forced choice at the first generated position of the model's own chat template,
greedy. Qwen3.5 is a hybrid-thinking model whose template opens the assistant turn with
``<think>``; the template is rendered with ``enable_thinking=False`` so the think block is
closed and the first generated position is the answer. The yes family is every tokenizer id
for "yes"/"Yes" with and without a leading space, the no family likewise; the family
probability is the sum over its ids (logsumexp of the log-softmax row) and the prediction is
the argmax of the two. The ids used are written into every cell JSON.

Processor: transformers 5.3 wires ``Qwen3VLProcessor`` for this model and that class refuses
to build without a video processor, which needs torchvision (absent in the env). The image
token expansion is therefore done here exactly as the processor does it: the image processor
gives ``image_grid_thw`` and ``<|image_pad|>`` is repeated ``prod(thw) // merge_size**2``
times inside ``<|vision_start|>...<|vision_end|>``. Resolution is capped at ``--max-pixels``
(default 896*896, MedGemma's input area) so a MIMIC radiograph costs ~750 image tokens rather
than the model's 16 M pixel default.

Answer-format validation (2026-09-05, fourth external review, item 9). Before the family
readout is interpreted as modality dependence, two checks of the readout itself:

* ``--answer-instruction`` appends ANSWER_INSTRUCTION (one space after the question text) so
  the model is told the expected surface form, in every cell.
* ``--generate N`` decodes up to N new tokens greedily from the same forward pass, stores the
  text per case and parses it as yes/no (GENERATED_ANSWER_RULE). The family readout is then
  taken from the first-step logits of that generation, so the two readouts share one pass
  and the greedy first token is the readout's top-1.

Third model family (2026-09-06, seventh external review, generalization). The same four cells
run on a model from neither the Gemma nor the Qwen lineage, ``llava-hf/llava-v1.6-mistral-7b-hf``
(LLaVA-NeXT on Mistral-7B), selected with ``--arch llava_next``. That architecture's own
``LlavaNextProcessor`` builds the inputs, so the image token expansion is the model's (anyres:
a 336 base view plus up to four 336 crops chosen from ``image_grid_pinpoints``) and there is no
resolution cap to choose. Its SentencePiece tokenizer gives no single token for a leading-space
"yes"/"no", so the answer families are the single-token surface forms only; the ids actually
used are written into every cell JSON and into the record, as for Qwen.

Subcommands: ``run`` writes one JSON per cell, ``summarize`` computes the flip rates with a
patient-clustered bootstrap (under both readouts when the cells carry generations), ``record``
writes the run record directory.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import shutil
import string
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modalens.render import default_image_loader, question_for  # noqa: E402
from modalens.schema import Pair  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DEFAULT_MAX_PIXELS = 896 * 896

CELLS = ("report_concordant", "report_discordant", "noreport_concordant", "noreport_discordant")
CELL_LETTER = {"report_concordant": "A", "report_discordant": "B",
               "noreport_concordant": "C", "noreport_discordant": "D"}
MAJORITY_BASELINE = 2707 / 3199  # yes share of the concordant label on the 3,199 test cases

# Same instruction and parse rule as the MedGemma readout validation
# (scripts/run_modality_ablation.py on exp/mimic-readout-validation), so the two are comparable.
ANSWER_INSTRUCTION = "Answer with exactly Yes or No."
GENERATED_ANSWER_RULE = (
    "generated text lower-cased, stripped of leading and trailing whitespace and punctuation "
    "(ASCII punctuation plus curly quotes); scoreable as yes/no when it then starts with the "
    "word 'yes' or 'no' (the next character, if any, is not a letter); otherwise unscoreable"
)
_STRIP_CHARS = string.punctuation + string.whitespace + "\u201c\u201d\u2018\u2019"
_GEN_ANSWER_RE = re.compile(r"(yes|no)(?![a-z])")

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def parse_generated_answer(text: str) -> str | None:
    """Apply GENERATED_ANSWER_RULE. Returns 'yes', 'no' or None (unscoreable)."""
    s = text.lower().strip(_STRIP_CHARS)
    m = _GEN_ANSWER_RE.match(s)
    return m.group(1) if m else None


def patient_of(pair: Pair) -> str:
    """MIMIC subject id from the image path (293 on the test split), see
    scripts/run_modality_ablation.py for why the case id is the wrong unit."""
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id



_RAW_MIMIC_ID_RE = re.compile(
    r"(?:\bp1\d{7}\b|\bs5\d{7}\b|\b[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}\b)",
    re.IGNORECASE,
)


def pseudonymize_id(raw: str, prefix: str) -> str:
    """Deterministic pseudonym for a MIMIC subject/case identifier (no raw IDs on disk)."""
    if not raw:
        return raw
    if not _RAW_MIMIC_ID_RE.search(raw):
        return raw
    digest = hashlib.sha256(f"modalens-pseudo:{prefix}:{raw}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def assert_no_raw_mimic_ids(text: str, *, context: str = "output") -> None:
    """Fail non-zero if any raw MIMIC subject, study, or DICOM ID appears in serialized text."""
    matches = sorted(set(_RAW_MIMIC_ID_RE.findall(text)))
    if matches:
        sample = ", ".join(matches[:5])
        raise SystemExit(
            f"RAW MIMIC IDENTIFIER LEAK BLOCKED in {context}: "
            f"found {len(matches)} raw ID(s) (sample: {sample})"
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pairs(path: Path, limit: int | None) -> list[Pair]:
    try:  # run as a script (scripts/ on the path) or imported as scripts.<module>
        from asked_label import load_pairs_auto
    except ImportError:
        from scripts.asked_label import load_pairs_auto
    # a per-finding file gets the asked finding's label for the swapped image; the
    # one-question file is returned as stored
    pairs = load_pairs_auto(path)
    if limit is not None:
        pairs = pairs[:limit]
    if not pairs:
        raise ValueError("pairs file contains no cases")
    missing = [p.case_id for p in pairs if p.question is None]
    if missing:
        raise ValueError(f"{len(missing)} pairs have no explicit question, e.g. {missing[0]!r}")
    return pairs


def prompt_text(cell: str, pair: Pair) -> str:
    if cell.startswith("report_"):
        return question_for(pair)  # "Report: ...\n\nQuestion: ..."
    return f"Question: {pair.question}"


def image_id_for(cell: str, pair: Pair) -> str:
    return pair.discordant_image_id if cell.endswith("_discordant") else pair.concordant_image_id


def answer_families(tokenizer) -> tuple[dict[str, list[int]], dict[str, list[str]]]:
    """Every id the tokenizer gives each surface form, deduplicated, order kept.

    A surface form that is not a single token cannot be scored at one position, so it is
    dropped rather than fatal. Qwen's BPE gives all four forms a single id and nothing is
    dropped; the LLaVA-NeXT Mistral SentencePiece tokenizer splits the leading-space forms
    (" yes" is ``['_', '_yes']``) and keeps the two bare ones, which are the forms its chat
    template can actually emit first. A family that ends up empty, or two that overlap, is
    still an error.
    """
    fams: dict[str, list[int]] = {}
    used: dict[str, list[str]] = {}
    for label, forms in (("yes", ["yes", "Yes", " yes", " Yes"]), ("no", ["no", "No", " no", " No"])):
        ids: list[int] = []
        kept: list[str] = []
        for form in forms:
            enc = tokenizer.encode(form, add_special_tokens=False)
            if len(enc) != 1:
                print(f"answer family {label}: {form!r} is not a single token ({enc}), dropped",
                      flush=True)
                continue
            if enc[0] not in ids:
                ids.append(enc[0])
                kept.append(form)
        if not ids:
            raise ValueError(f"no single-token surface form for the {label!r} family")
        fams[label] = ids
        used[label] = kept
    if set(fams["yes"]) & set(fams["no"]):
        raise ValueError("yes and no families overlap")
    return fams, used


class QwenInputs:
    """Builds model inputs without the (torchvision-bound) Qwen3VLProcessor."""

    arch = "qwen3vl"
    template_note = "Qwen3.5 chat template with enable_thinking=False"
    chat_template_kwargs = {"add_generation_prompt": True, "enable_thinking": False}

    def __init__(self, model_id: str, revision: str, max_pixels: int, min_pixels: int | None):
        from transformers import AutoImageProcessor, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.image_processor = AutoImageProcessor.from_pretrained(
            model_id, revision=revision, use_fast=False)
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.image_token = "<|image_pad|>"
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)
        self.merge_length = int(self.image_processor.merge_size) ** 2

    def image_processor_info(self) -> dict:
        return {"max_pixels": self.max_pixels, "min_pixels": self.min_pixels,
                "patch_size": int(self.image_processor.patch_size),
                "merge_size": int(self.image_processor.merge_size)}

    def record_notes(self, model_short: str) -> dict:
        return {
            "template_note": self.template_note,
            "image_note": f"images capped at max_pixels={self.max_pixels}",
            "model_note": (f"{model_short} is a general-domain hybrid-thinking model run with "
                           "thinking disabled"),
            "arch_limitations": [
                "The Qwen3VLProcessor could not be instantiated without torchvision, so the image "
                "token expansion is reproduced in scripts/run_second_family.py; the resolution cap "
                "(max_pixels) is a choice of this run, not the model default.",
                "No fla/causal_conv1d kernels in the environment: the Gated DeltaNet layers ran on "
                "the transformers pure-torch fallback, which affects speed only.",
            ],
        }

    def messages(self, text: str, with_image: bool) -> list[dict]:
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": text}]
        return [{"role": "user", "content": content}]

    def build(self, text: str, image, image_path: str | None = None):
        """Return (inputs dict, n_image_tokens). ``image`` is a PIL image or None."""

        rendered = self.tokenizer.apply_chat_template(
            self.messages(text, image is not None), add_generation_prompt=True,
            tokenize=False, enable_thinking=False)
        extra = {}
        n_image_tokens = 0
        if image is not None:
            kw = {"max_pixels": self.max_pixels}
            if self.min_pixels is not None:
                kw["min_pixels"] = self.min_pixels
            feats = self.image_processor(images=[image], return_tensors="pt", **kw)
            thw = feats["image_grid_thw"][0]
            n_image_tokens = int(thw.prod().item()) // self.merge_length
            assert rendered.count(self.image_token) == 1, rendered
            rendered = rendered.replace(self.image_token, self.image_token * n_image_tokens, 1)
            extra = {"pixel_values": feats["pixel_values"], "image_grid_thw": feats["image_grid_thw"]}
        enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        if image is not None:
            assert int((enc["input_ids"][0] == self.image_token_id).sum()) == n_image_tokens
        return {**enc, **extra}, n_image_tokens


class LlavaNextInputs:
    """Builds LLaVA-NeXT inputs with the model's own processor.

    Unlike Qwen3-VL, ``LlavaNextProcessor`` instantiates fine in this environment (its slow
    ``LlavaNextImageProcessor`` is PIL/numpy only, no torchvision), so nothing about the image
    token expansion is reimplemented here: the processor picks the anyres grid from
    ``image_grid_pinpoints`` and repeats ``<image>`` itself. There is no resolution knob to
    choose, so ``--max-pixels`` does not apply to this architecture.
    """

    arch = "llava_next"
    template_note = ("LLaVA-NeXT chat template ('[INST] <image>\\n<text> [/INST]') and its own "
                     "LlavaNextProcessor")
    chat_template_kwargs = {"add_generation_prompt": True}

    def __init__(self, model_id: str, revision: str):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision, use_fast=False)
        self.tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor
        self.image_token = self.processor.image_token
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)

    def messages(self, text: str, with_image: bool) -> list[dict]:
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": text}]
        return [{"role": "user", "content": content}]

    def build(self, text: str, image, image_path: str | None = None):
        rendered = self.processor.apply_chat_template(
            self.messages(text, image is not None), add_generation_prompt=True, tokenize=False)
        kw = {"images": [image]} if image is not None else {}
        enc = self.processor(text=rendered, return_tensors="pt", **kw)
        n_image_tokens = int((enc["input_ids"][0] == self.image_token_id).sum())
        if image is not None and n_image_tokens == 0:
            raise ValueError("processor produced no image tokens")
        return dict(enc), n_image_tokens

    def image_processor_info(self) -> dict:
        ip = self.image_processor
        return {"max_pixels": None, "min_pixels": None,
                "processor_class": type(ip).__name__,
                "crop_size": getattr(ip, "crop_size", None),
                "size": getattr(ip, "size", None),
                "image_grid_pinpoints": getattr(ip, "image_grid_pinpoints", None)}

    def record_notes(self, model_short: str) -> dict:
        return {
            "template_note": self.template_note,
            "image_note": ("images at the model's own anyres resolution (a 336x336 base view plus "
                           "the crops of the image_grid_pinpoints grid the processor selects), no "
                           "resolution cap applied by this run"),
            "model_note": (f"{model_short} is a general-domain vision-language model from a third "
                           "lineage, neither Gemma nor Qwen"),
            "arch_limitations": [
                "The model's own LlavaNextProcessor builds the inputs and expands the image "
                "tokens, so the visual resolution is the checkpoint default rather than a choice "
                "of this run; it is not matched to the Qwen or MedGemma arms.",
                "The LLaVA-NeXT Mistral tokenizer has no single token for a leading-space 'yes' "
                "or 'no', so each answer family is the two bare surface forms (the ones its "
                "template can emit first); the exact ids are in method.prompt_version.",
            ],
        }


class CheXagentInputs:
    """Builds CheXagent-2-3b inputs with the checkpoint's own remote-code tokenizer.

    CheXagent (Stanford AIMI, phi-2 backbone, XraySigLIP vision tower, 512x512 input) is a
    chest-X-ray-tuned model, the domain-specific baseline the ICLR feedback asked for. Its
    tokenizer takes the image as a PATH: ``from_list_format`` writes ``<|img|>path<|/img|>``
    into the text, the tokenizer pads that span to 1024 image tokens, and the model's forward
    reads the path back out of ``input_ids`` and loads the file itself. So this builder receives
    the image path, not a PIL image, and the driver skips its own image loading for this arch.
    The chat template is fixed by the checkpoint: a ``system`` turn ``You are a helpful
    assistant.`` then the ``human`` turn. The remote code asserts transformers==4.40.0 and
    needs torchvision, albumentations, cv2 and einops, so this arch runs in the ``chexagent``
    conda env, not ``modalens``.
    """

    arch = "chexagent"
    template_note = ("CheXagent chat template (system 'You are a helpful assistant.' then the human "
                     "turn, image given as a file path inside <|img|>...<|/img|>, 1024 image tokens)")
    chat_template_kwargs = {"add_generation_prompt": True}
    system_prompt = "You are a helpful assistant."

    def __init__(self, model_id: str, revision: str):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        self.image_pad_id = self.tokenizer.img_pad_id
        self.image_start_id = self.tokenizer.img_start_id

    def messages(self, text: str, with_image: bool) -> list[dict]:
        return [{"from": "system", "value": self.system_prompt}, {"from": "human", "value": text}]

    def build(self, text: str, image, image_path: str | None = None):
        elems = ([{"image": image_path}] if image_path is not None else []) + [{"text": text}]
        query = self.tokenizer.from_list_format(elems)
        ids = self.tokenizer.apply_chat_template(self.messages(query, image_path is not None),
                                                 add_generation_prompt=True, return_tensors="pt")
        if not hasattr(ids, "shape"):
            ids = ids["input_ids"]
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        n_image_tokens = 0
        if image_path is not None:
            row = ids[0].tolist()
            if self.image_start_id not in row or self.tokenizer.img_end_id not in row:
                raise ValueError("tokenizer produced no image span")
            n_image_tokens = row.index(self.tokenizer.img_end_id) - row.index(self.image_start_id) + 1
        import torch
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, n_image_tokens

    def image_processor_info(self) -> dict:
        return {"max_pixels": None, "min_pixels": None, "processor_class": "CheXagent remote code (modeling_visual.CLIPModel)",
                "image_size": 512, "vision_tower": "StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli",
                "image_token_span": 1024}

    def record_notes(self, model_short: str) -> dict:
        return {
            "template_note": self.template_note,
            "image_note": "images loaded by the model itself from the file path written into the prompt, "
                          "resized to 512x512 by the checkpoint's own albumentations/torchvision pipeline",
            "model_note": (f"{model_short} is a chest-X-ray-tuned vision-language model (Stanford AIMI "
                           "CheXagent, phi-2 backbone with an XraySigLIP tower), the domain-specific baseline"),
            "arch_limitations": [
                "Ran in a dedicated conda env pinned to transformers 4.40.0, torch 2.7.1 and torchvision "
                "0.22.1 because the checkpoint's remote code asserts that transformers version and imports "
                "torchvision, albumentations, cv2 and einops; the driver code is identical.",
                "The image reaches the model as a path inside the token stream and is loaded and "
                "preprocessed by the checkpoint's own code; the span is padded to 1024 image tokens and "
                "the path characters occupy part of that span, so n_image_tokens counts the whole span.",
                "The checkpoint's chat template inserts a fixed system turn ('You are a helpful "
                "assistant.') that the other families do not carry.",
            ],
        }


class LlavaMedInputs:
    """Builds LLaVA-Med v1.5 (Mistral-7B) inputs with the converted checkpoint's own LlavaProcessor.

    The checkpoint is the original LLaVA-codebase layout, converted once by
    ``scripts/convert_llava_med_to_hf.py`` into the transformers Llava layout (key rename, the
    ``<image>`` token, the embedding rows extended). Its prompt convention is the Mistral instruct
    template with the image placeholder first, ``[INST] <image>\n<text> [/INST]``, and its
    ``image_aspect_ratio`` is ``pad``: the image is padded to a square with the CLIP mean colour
    before the 336x336 CLIP tower, which yields 576 image tokens. Both are reproduced here. There
    is no resolution knob, so ``--max-pixels`` does not apply.
    """

    arch = "llava_med"
    template_note = ("Mistral instruct template ('[INST] <image>\\n<text> [/INST]'), image padded to a "
                     "square with the CLIP mean colour, the converted checkpoint's own LlavaProcessor")
    chat_template_kwargs = {"add_generation_prompt": True}

    def __init__(self, model_id: str, revision: str):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
        self.tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor
        self.image_token = self.processor.image_token
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)
        mean = self.image_processor.image_mean
        self.pad_colour = tuple(int(round(255 * m)) for m in mean)

    def messages(self, text: str, with_image: bool) -> list[dict]:
        content = (f"{self.image_token}\n" if with_image else "") + text
        return [{"role": "user", "content": content}]

    def pad_to_square(self, image):
        from PIL import Image

        image = image.convert("RGB")
        w, h = image.size
        if w == h:
            return image
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), self.pad_colour)
        canvas.paste(image, ((side - w) // 2, (side - h) // 2))
        return canvas

    def build(self, text: str, image, image_path: str | None = None):
        rendered = self.tokenizer.apply_chat_template(
            self.messages(text, image is not None), add_generation_prompt=True, tokenize=False)
        # the template writes the BOS string itself; the tokenizer adds BOS too, so drop the string
        bos = self.tokenizer.bos_token
        if bos and rendered.startswith(bos):
            rendered = rendered[len(bos):]
        kw = {"images": [self.pad_to_square(image)]} if image is not None else {}
        enc = self.processor(text=rendered, return_tensors="pt", **kw)
        ids = enc["input_ids"][0]
        assert int(ids[0]) == self.tokenizer.bos_token_id and int((ids == self.tokenizer.bos_token_id).sum()) == 1, \
            "expected exactly one BOS at position 0"
        n_image_tokens = int((ids == self.image_token_id).sum())
        if image is not None and n_image_tokens == 0:
            raise ValueError("processor produced no image tokens")
        return dict(enc), n_image_tokens

    def image_processor_info(self) -> dict:
        ip = self.image_processor
        return {"max_pixels": None, "min_pixels": None, "processor_class": type(ip).__name__,
                "crop_size": getattr(ip, "crop_size", None), "size": getattr(ip, "size", None),
                "pad_to_square_colour": list(self.pad_colour)}

    def record_notes(self, model_short: str) -> dict:
        return {
            "template_note": self.template_note,
            "image_note": ("image padded to a square with the CLIP mean colour (the checkpoint's "
                           "image_aspect_ratio=pad), then the 336x336 CLIP ViT-L/14 tower, 576 image tokens"),
            "model_note": (f"{model_short} is LLaVA-Med v1.5, a biomedical instruction-tuned LLaVA on "
                           "Mistral-7B-Instruct-v0.2, run from a converted copy of microsoft/llava-med-v1.5-mistral-7b"),
            "arch_limitations": [
                "The published checkpoint uses the original LLaVA codebase's LlavaMistralForCausalLM, which "
                "transformers cannot load; it was converted to the LlavaForConditionalGeneration layout by "
                "scripts/convert_llava_med_to_hf.py (key rename, <image> token, embedding rows 32000 to 32064). "
                "The language, projector and vision weights are the checkpoint's own; only the two padding rows "
                "and the <image> row are new, and the <image> row is overwritten by image features at run time.",
                "The tokenizer is the fast tokenizer of llava-hf/llava-v1.6-mistral-7b-hf, whose SentencePiece "
                "model is byte-identical to the checkpoint's tokenizer.model (sha256 checked at conversion); "
                "this environment has no sentencepiece to load the original directly.",
            ],
        }


def build_inputs_for(args: argparse.Namespace):
    if args.arch == "llava_med":
        return LlavaMedInputs(args.model, args.revision)
    if args.arch == "chexagent":
        return CheXagentInputs(args.model, args.revision)
    if args.arch == "llava_next":
        return LlavaNextInputs(args.model, args.revision)
    return QwenInputs(args.model, args.revision, args.max_pixels, args.min_pixels)


def cmd_run(args: argparse.Namespace) -> None:
    import torch

    pairs = load_pairs(args.pairs, args.limit)
    template_question = "<QUESTION>"
    if args.answer_instruction:
        pairs = [dataclasses.replace(p, question=f"{p.question} {ANSWER_INSTRUCTION}") for p in pairs]
        template_question = f"{template_question} {ANSWER_INSTRUCTION}"
        print(f"answer instruction appended to every question: {ANSWER_INSTRUCTION!r}", flush=True)
    builder = build_inputs_for(args)
    fams, fam_forms = answer_families(builder.tokenizer)
    print(f"arch={builder.arch} answer families: {fams} from forms {fam_forms}", flush=True)
    if args.generate:
        print(f"generate up to {args.generate} tokens greedily per case; rule: {GENERATED_ANSWER_RULE}",
              flush=True)

    def load_for(cell, pair):
        iid = image_id_for(cell, pair)
        if builder.arch == "chexagent":
            return None, iid
        return default_image_loader(iid), iid

    if args.dry_run:
        for cell in args.cells:
            img, path = load_for(cell, pairs[0])
            inputs, n_img = builder.build(prompt_text(cell, pairs[0]), img, image_path=path)
            print(f"  {cell}: {n_img} image tokens, {int(inputs['input_ids'].shape[-1])} prompt tokens")
        print(repr(builder.tokenizer.decode(inputs["input_ids"][0][-40:])))
        return

    if builder.arch == "chexagent":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, device_map=args.device_map,
            torch_dtype=torch.bfloat16, trust_remote_code=True)
        # the model card casts the whole model after loading: the vision wrapper instantiates
        # its own tower and projector in float32, which torch_dtype does not reach
        model = model.to(torch.bfloat16)
        gen_extra = {"use_cache": True}
    else:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, revision=args.revision, device_map=args.device_map,
            dtype=torch.bfloat16, low_cpu_mem_usage=True)
        gen_extra = {}
    model.eval()
    device = next(model.parameters()).device
    yes_ids = torch.tensor(fams["yes"], device=device)
    no_ids = torch.tensor(fams["no"], device=device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for cell in args.cells:
        out_path = args.out_dir / f"cell_{cell}.json"
        if out_path.exists() and not args.overwrite:
            print(f"{out_path} exists, skipping (use --overwrite)", flush=True)
            continue
        started = datetime.now(timezone.utc)
        t0 = time.time()
        rows = []
        n_img_first = None
        n_prompt_first = None
        for i, pair in enumerate(pairs):
            image, image_path = load_for(cell, pair)
            inputs, n_img = builder.build(prompt_text(cell, pair), image, image_path=image_path)
            if i == 0:
                n_img_first, n_prompt_first = n_img, int(inputs["input_ids"].shape[-1])
                print(f"  {cell}: {n_img} image tokens, {n_prompt_first} prompt tokens", flush=True)
            moved = {}
            for k, v in inputs.items():
                if torch.is_floating_point(v):
                    moved[k] = v.to(device=device, dtype=model.dtype)
                else:
                    moved[k] = v.to(device=device)
            gen: dict = {}
            with torch.inference_mode():
                if args.generate:
                    g = model.generate(**moved, max_new_tokens=args.generate, do_sample=False,
                                       output_logits=True, return_dict_in_generate=True, **gen_extra)
                    # first-step raw logits: the same position the forward-only readout scores
                    logits = g.logits[0][0].float()
                    n_prompt = int(moved["input_ids"].shape[-1])
                    new_ids = g.sequences[0, n_prompt:].tolist()
                    text = builder.tokenizer.decode(new_ids, skip_special_tokens=True)
                    gen = {"gen_text": text, "gen_answer": parse_generated_answer(text),
                           "gen_token_ids": new_ids}
                else:
                    out = model(**moved, use_cache=False, return_dict=True, logits_to_keep=1)
                    logits = out.logits.reshape(-1, out.logits.shape[-1])[-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            lp_yes = float(torch.logsumexp(logp[yes_ids], dim=0).item())
            lp_no = float(torch.logsumexp(logp[no_ids], dim=0).item())
            top_id = int(logits.argmax().item())
            rows.append({
                "case_id": pseudonymize_id(pair.case_id, "img"),
                "answer": pair.answer,
                "discordant_answer": pair.discordant_answer,
                "patient": pseudonymize_id(patient_of(pair), "p"),
                "pred": "yes" if lp_yes >= lp_no else "no",
                "logp_yes": lp_yes,
                "logp_no": lp_no,
                "top1_id": top_id,
                "top1_in_families": top_id in fams["yes"] or top_id in fams["no"],
                "n_image_tokens": n_img,
                **gen,
            })
            if args.generate and i < 3:
                print(f"    case {pair.case_id}: family={rows[-1]['pred']} gen={gen['gen_answer']!r} "
                      f"text={gen['gen_text']!r}", flush=True)
            if (i + 1) % 250 == 0 or i + 1 == len(pairs):
                el = time.time() - t0
                print(f"  {cell}: {i + 1}/{len(pairs)}  {el / (i + 1):.3f} s/case  "
                      f"elapsed {el / 60:.1f} min", flush=True)
        preds = np.array([r["pred"] for r in rows])
        gen_summary = None
        if args.generate:
            ga = np.array([r["gen_answer"] for r in rows], dtype=object)
            scoreable = ga != None  # noqa: E711
            agree = (ga == preds) & scoreable
            gen_summary = {
                "max_new_tokens": args.generate,
                "decoding": "greedy",
                "rule": GENERATED_ANSWER_RULE,
                "format_compliance": float(scoreable.mean()),
                "n_scoreable": int(scoreable.sum()),
                "gen_answer_distribution": {a: int((ga == a).sum()) for a in ("yes", "no")}
                                           | {"unscoreable": int((~scoreable).sum())},
                "agreement_generated_vs_family_all": float(agree.mean()),
                "agreement_generated_vs_family_scoreable": (
                    float(agree.sum() / scoreable.sum()) if scoreable.any() else None),
            }
        payload = {
            "experiment": "second model family, one-question MIMIC-CXR image-swap audit",
            "cell": cell,
            "cell_letter": CELL_LETTER[cell],
            "report_in_prompt": cell.startswith("report_"),
            "image_side": "discordant" if cell.endswith("_discordant") else "concordant",
            "pairs_file": str(args.pairs),
            "pairs_sha256": _sha256(args.pairs),
            "n_pairs": len(pairs),
            "n_patients": int(len({r["patient"] for r in rows})),
            "model": args.model,
            "revision": args.revision,
            "readout": "forced_choice_family_sum_argmax",
            "answer_instruction": ANSWER_INSTRUCTION if args.answer_instruction else None,
            "generation": gen_summary,
            "arch": builder.arch,
            "answer_token_ids": fams,
            "answer_token_forms": fam_forms,
            "record_notes": builder.record_notes(args.model.split("/")[-1]),
            "chat_template_kwargs": dict(builder.chat_template_kwargs),
            "image_processor": builder.image_processor_info(),
            "n_image_tokens_first_case": n_img_first,
            "n_prompt_tokens_first_case": n_prompt_first,
            "prompt_template": prompt_text(cell, Pair(
                case_id="TEMPLATE", report="<REPORT TEXT>", concordant_image_id="<IMAGE PATH>",
                discordant_image_id="<IMAGE PATH>", swap_source="template",
                question=template_question)),
            "answer_distribution": {a: int((preds == a).sum()) for a in ("yes", "no")},
            "top1_in_families_rate": float(np.mean([r["top1_in_families"] for r in rows])),
            "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seconds": time.time() - t0,
            "per_case": rows,
        }
        cell_text = json.dumps(payload, indent=1)
        assert_no_raw_mimic_ids(cell_text, context=str(out_path))
        out_path.write_text(cell_text)
        print(f"DONE {cell}: yes={payload['answer_distribution']['yes']} "
              f"no={payload['answer_distribution']['no']}"
              + (f" gen={gen_summary['gen_answer_distribution']} "
                 f"compliance={gen_summary['format_compliance']:.4f} "
                 f"agree={gen_summary['agreement_generated_vs_family_all']:.4f}" if gen_summary else "")
              + f" in {(time.time() - t0) / 60:.1f} min, wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------------------------
# summarize

def _cluster_draws(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Index arrays for each bootstrap draw, resampling PATIENTS with replacement. One shared
    set of draws for every statistic so paired quantities use the same resample."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        draws.append(np.concatenate([idx_by_group[g] for g in pick]))
    return draws


def _ci(stat_fn, draws: list[np.ndarray]) -> tuple[float, float]:
    vals = np.array([stat_fn(d) for d in draws], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _balanced_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    recalls = []
    for label in ("yes", "no"):
        mask = truth == label
        if mask.sum() == 0:
            continue
        recalls.append(float((pred[mask] == label).mean()))
    return float(np.mean(recalls)) if recalls else float("nan")


def cmd_summarize(args: argparse.Namespace) -> None:
    cells = {}
    for cell in CELLS:
        path = args.out_dir / f"cell_{cell}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        cells[cell] = json.loads(path.read_text())
    ref = cells[CELLS[0]]
    case_ids = [r["case_id"] for r in ref["per_case"]]
    for cell, c in cells.items():
        if [r["case_id"] for r in c["per_case"]] != case_ids:
            raise ValueError(f"cell {cell} has a different case order")
        if c["pairs_sha256"] != ref["pairs_sha256"]:
            raise ValueError(f"cell {cell} ran on a different pairs file")
    n = len(case_ids)
    groups = np.array([r["patient"] for r in ref["per_case"]])
    truth = np.array([r["answer"] for r in ref["per_case"]])
    truth_disc = np.array([r["discordant_answer"] for r in ref["per_case"]], dtype=object)
    pred = {cell: np.array([r["pred"] for r in c["per_case"]]) for cell, c in cells.items()}
    draws = _cluster_draws(groups, args.n_boot, args.seed)

    flip_present = (pred["report_concordant"] != pred["report_discordant"]).astype(float)
    flip_absent = (pred["noreport_concordant"] != pred["noreport_discordant"]).astype(float)
    diff = flip_absent - flip_present

    def ratio_of(idx):
        p = flip_present[idx].mean()
        return flip_absent[idx].mean() / p if p > 0 else float("nan")

    metrics: dict[str, float | int] = {
        "n_cases": n,
        "n_patients": int(len(np.unique(groups))),
        "n_boot": args.n_boot,
        "bootstrap_seed": args.seed,
        "majority_baseline_accuracy": MAJORITY_BASELINE,
        "report_present_answer_flip_rate": float(flip_present.mean()),
        "n_flips_report_present": int(flip_present.sum()),
        "report_absent_answer_flip_rate": float(flip_absent.mean()),
        "n_flips_report_absent": int(flip_absent.sum()),
        "flip_rate_absent_minus_present": float(diff.mean()),
        "flip_rate_absent_over_present": ratio_of(np.arange(n)),
    }
    lo, hi = _ci(lambda d: flip_present[d].mean(), draws)
    metrics["report_present_answer_flip_rate_ci95_lo"], metrics["report_present_answer_flip_rate_ci95_hi"] = lo, hi
    lo, hi = _ci(lambda d: flip_absent[d].mean(), draws)
    metrics["report_absent_answer_flip_rate_ci95_lo"], metrics["report_absent_answer_flip_rate_ci95_hi"] = lo, hi
    lo, hi = _ci(lambda d: diff[d].mean(), draws)
    metrics["flip_rate_absent_minus_present_ci95_lo"], metrics["flip_rate_absent_minus_present_ci95_hi"] = lo, hi
    metrics["flip_rate_absent_minus_present_significant"] = not (lo <= 0.0 <= hi)
    lo, hi = _ci(ratio_of, draws)
    metrics["flip_rate_absent_over_present_ci95_lo"], metrics["flip_rate_absent_over_present_ci95_hi"] = lo, hi

    has_gen = all("gen_answer" in r for c in cells.values() for r in c["per_case"][:1])
    gen = {cell: np.array([r.get("gen_answer") for r in c["per_case"]], dtype=object)
           for cell, c in cells.items()} if has_gen else {}
    scoreable = {cell: (g != None) for cell, g in gen.items()}  # noqa: E711

    def _ratio_ci(num, den):
        return list(_ci(lambda d: num[d].sum() / den[d].sum() if den[d].sum() > 0 else float("nan"), draws))

    per_cell = {}
    for cell in CELLS:
        p = pred[cell]
        ok = (p == truth).astype(float)
        row = {
            "cell_letter": CELL_LETTER[cell],
            "accuracy_vs_report_label": float(ok.mean()),
            "accuracy_vs_report_label_ci95": list(_ci(lambda d, ok=ok: ok[d].mean(), draws)),
            "balanced_accuracy_vs_report_label": _balanced_accuracy(p, truth),
            "yes_rate": float((p == "yes").mean()),
            "beats_majority_baseline": bool(ok.mean() > MAJORITY_BASELINE),
            "top1_in_families_rate": cells[cell].get("top1_in_families_rate"),
        }
        if has_gen:
            g, sc = gen[cell], scoreable[cell]
            agree = (g == p) & sc
            ok_g = ((g == truth) & sc).astype(float)
            row["generated"] = {
                "format_compliance": float(sc.mean()),
                "format_compliance_ci95": list(_ci(lambda d, sc=sc: sc[d].mean(), draws)),
                "n_scoreable": int(sc.sum()),
                "n_unscoreable": int((~sc).sum()),
                "yes_rate_scoreable": float((g == "yes").sum() / sc.sum()) if sc.any() else float("nan"),
                "yes_rate_all": float((g == "yes").mean()),
                "agreement_with_family_all": float(agree.mean()),
                "agreement_with_family_all_ci95": list(_ci(lambda d, a=agree: a[d].mean(), draws)),
                "agreement_with_family_scoreable": (
                    float(agree.sum() / sc.sum()) if sc.any() else float("nan")),
                "agreement_with_family_scoreable_ci95": _ratio_ci(agree.astype(float), sc.astype(float)),
                "n_disagree_scoreable": int((sc & ~agree).sum()),
                "accuracy_vs_report_label_all": float(ok_g.mean()),
                "accuracy_vs_report_label_scoreable": (
                    float(ok_g.sum() / sc.sum()) if sc.any() else float("nan")),
                "balanced_accuracy_vs_report_label_scoreable": (
                    _balanced_accuracy(g[sc].astype(str), truth[sc]) if sc.any() else float("nan")),
            }
            if cell.endswith("_discordant"):
                sd = (truth_disc != None) & sc  # noqa: E711
                row["generated"]["accuracy_vs_discordant_label_scoreable"] = (
                    float((g[sd] == truth_disc[sd]).mean()) if sd.any() else float("nan"))
                row["generated"]["balanced_accuracy_vs_discordant_label_scoreable"] = (
                    _balanced_accuracy(g[sd].astype(str), truth_disc[sd].astype(str)) if sd.any() else float("nan"))
            for k, v in row["generated"].items():
                if isinstance(v, (int, float)):
                    metrics[f"generated_{k}_{cell}"] = v
        if cell.endswith("_discordant"):
            scorable = truth_disc != None  # noqa: E711
            td = truth_disc[scorable].astype(str)
            ok_d = (p[scorable] == td).astype(float)
            row["accuracy_vs_discordant_label"] = float(ok_d.mean())
            row["balanced_accuracy_vs_discordant_label"] = _balanced_accuracy(p[scorable], td)
            row["n_discordant_scorable"] = int(scorable.sum())
        per_cell[cell] = row
        metrics[f"accuracy_{cell}"] = row["accuracy_vs_report_label"]
        metrics[f"balanced_accuracy_{cell}"] = row["balanced_accuracy_vs_report_label"]
        metrics[f"yes_rate_{cell}"] = row["yes_rate"]
        if "accuracy_vs_discordant_label" in row:
            metrics[f"accuracy_vs_discordant_label_{cell}"] = row["accuracy_vs_discordant_label"]
            metrics[f"balanced_accuracy_vs_discordant_label_{cell}"] = row["balanced_accuracy_vs_discordant_label"]

    if has_gen:
        def gen_flips(cc, cd):
            both = scoreable[cc] & scoreable[cd]
            flip_g = ((gen[cc] != gen[cd]) & both).astype(float)
            flip_3 = (np.array([str(x) for x in gen[cc]]) != np.array([str(x) for x in gen[cd]])).astype(float)
            return both.astype(float), flip_g, flip_3

        both_p, fg_p, f3_p = gen_flips("report_concordant", "report_discordant")
        both_a, fg_a, f3_a = gen_flips("noreport_concordant", "noreport_discordant")
        both_pa = both_p * both_a
        d_g = (fg_a - fg_p) * both_pa
        d_3 = f3_a - f3_p
        gm: dict[str, float | int | bool] = {
            "readout": "greedy generation parsed as yes/no; flip = parsed answer differs, "
                       "among cases scoreable on both images; 3way = unscoreable is its own category",
            "n_both_scoreable_report_present": int(both_p.sum()),
            "n_flips_report_present": int(fg_p.sum()),
            "report_present_flip_rate": float(fg_p.sum() / both_p.sum()) if both_p.any() else float("nan"),
            "n_both_scoreable_report_absent": int(both_a.sum()),
            "n_flips_report_absent": int(fg_a.sum()),
            "report_absent_flip_rate": float(fg_a.sum() / both_a.sum()) if both_a.any() else float("nan"),
            "report_present_flip_rate_3way": float(f3_p.mean()),
            "report_absent_flip_rate_3way": float(f3_a.mean()),
            "n_both_scoreable_all_four": int(both_pa.sum()),
            "flip_rate_absent_minus_present": float(d_g.sum() / both_pa.sum()) if both_pa.any() else float("nan"),
            "flip_rate_absent_minus_present_3way": float(d_3.mean()),
            "flip_indicator_agreement_family_vs_generated_report_present": (
                float((flip_present == fg_p)[both_p > 0].mean()) if both_p.any() else float("nan")),
            "flip_indicator_agreement_family_vs_generated_report_absent": (
                float((flip_absent == fg_a)[both_a > 0].mean()) if both_a.any() else float("nan")),
        }
        for key, num, den in (("report_present_flip_rate", fg_p, both_p),
                              ("report_absent_flip_rate", fg_a, both_a),
                              ("flip_rate_absent_minus_present", d_g, both_pa)):
            lo, hi = _ratio_ci(num, den)
            gm[f"{key}_ci95_lo"], gm[f"{key}_ci95_hi"] = lo, hi
        for key, arr in (("report_present_flip_rate_3way", f3_p),
                         ("report_absent_flip_rate_3way", f3_a),
                         ("flip_rate_absent_minus_present_3way", d_3)):
            lo, hi = _ci(lambda d, arr=arr: arr[d].mean(), draws)
            gm[f"{key}_ci95_lo"], gm[f"{key}_ci95_hi"] = lo, hi
        gm["flip_rate_absent_minus_present_significant"] = not (
            gm["flip_rate_absent_minus_present_ci95_lo"] <= 0.0 <= gm["flip_rate_absent_minus_present_ci95_hi"])
        gm["flip_rate_absent_minus_present_3way_significant"] = not (
            gm["flip_rate_absent_minus_present_3way_ci95_lo"] <= 0.0 <= gm["flip_rate_absent_minus_present_3way_ci95_hi"])
        for k, v in gm.items():
            if isinstance(v, (int, float, bool)):
                metrics[f"generated_{k}"] = v
        metrics["generated_max_new_tokens"] = int(ref["generation"]["max_new_tokens"])
        summary_generation = {"rule": ref["generation"]["rule"], "decoding": ref["generation"]["decoding"],
                              "max_new_tokens": ref["generation"]["max_new_tokens"], "flips": gm}
    else:
        summary_generation = None

    # agreement with the report label when the report is present vs absent, on the own image
    summary = {
        "experiment": ref["experiment"],
        "model": ref["model"],
        "revision": ref["revision"],
        "pairs_sha256": ref["pairs_sha256"],
        "arch": ref.get("arch", "qwen3vl"),
        "answer_token_ids": ref["answer_token_ids"],
        "answer_token_forms": ref.get("answer_token_forms"),
        "record_notes": ref.get("record_notes"),
        "answer_instruction": ref.get("answer_instruction"),
        "generation": summary_generation,
        "image_processor": ref["image_processor"],
        "cells": per_cell,
        "metrics": metrics,
        "cell_files": {cell: f"cell_{cell}.json" for cell in CELLS},
    }
    out = args.out or (args.out_dir / "summary.json")
    summary_text = json.dumps(summary, indent=2)
    assert_no_raw_mimic_ids(summary_text, context=str(out))
    out.write_text(summary_text)
    for k, v in metrics.items():
        print(f"{k:55s} {v}")
    print(f"DONE, wrote {out}", flush=True)


# ---------------------------------------------------------------------------------------------
# record

def cmd_record(args: argparse.Namespace) -> None:
    summary = json.loads((args.out_dir / "summary.json").read_text())
    cells = {cell: json.loads((args.out_dir / f"cell_{cell}.json").read_text()) for cell in CELLS}
    started = min(c["started_at"] for c in cells.values())
    finished = max(c["finished_at"] for c in cells.values())
    git_commit = args.git_commit
    run_id = (f"{started.replace('-', '').replace(':', '')}-mimic-cxr-{args.run_slug}-"
              f"{git_commit[:8]}-seed0")
    instruction = summary.get("answer_instruction")
    generation = summary.get("generation")
    rec_dir = args.results_root / "mimic-cxr" / run_id
    (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)
    artifacts = []
    for cell in CELLS:
        src = args.out_dir / f"cell_{cell}.json"
        dst = rec_dir / "metrics" / f"cell_{cell}.json"
        cell_text = src.read_text(encoding="utf-8")
        assert_no_raw_mimic_ids(cell_text, context=str(dst))
        dst.write_text(cell_text, encoding="utf-8")
        artifacts.append(("metrics/" + dst.name, dst))
    shutil.copyfile(args.out_dir / "summary.json", rec_dir / "metrics" / "summary.json")
    artifacts.append(("metrics/summary.json", rec_dir / "metrics" / "summary.json"))
    env_dst = rec_dir / "environment.txt"
    shutil.copyfile(args.environment, env_dst)
    artifacts.append(("environment.txt", env_dst))

    metrics = {k: v for k, v in summary["metrics"].items()
               if isinstance(v, (int, float, bool)) and not (isinstance(v, float) and math.isnan(v))}
    fams = summary["answer_token_ids"]
    model_short = summary["model"].split("/")[-1]
    # Older summaries (the Qwen3.5-9B records) predate record_notes; their wording is the default.
    notes = summary.get("record_notes") or {
        "template_note": QwenInputs.template_note,
        "image_note": f"images capped at max_pixels={summary['image_processor']['max_pixels']}",
        "model_note": (f"{model_short} is a general-domain hybrid-thinking model run with "
                       "thinking disabled"),
        "arch_limitations": [
            "The Qwen3VLProcessor could not be instantiated without torchvision, so the image "
            "token expansion is reproduced in scripts/run_second_family.py; the resolution cap "
            "(max_pixels) is a choice of this run, not the model default.",
            "No fla/causal_conv1d kernels in the environment: the Gated DeltaNet layers ran on "
            "the transformers pure-torch fallback, which affects speed only.",
        ],
    }
    task = ("MIMIC-CXR one-question image-swap audit on a second, non-Gemma model family "
            f"({model_short}): the four report-present/absent x concordant/discordant cells of "
            "the MedGemma cell D record, so the paper can say whether the report-presence "
            "effect on the answer-flip rate is specific to MedGemma.")
    if instruction or generation:
        task = (f"Answer-format validation of the {model_short} readout (fourth external review, "
                "item 9), run before its modality dependence is interpreted: the same four "
                "report-present/absent x concordant/discordant cells"
                + (f", every question followed by {instruction!r}" if instruction else "")
                + (f", with {generation['max_new_tokens']} tokens generated greedily per case "
                   "and parsed as yes/no next to the first-position family readout" if generation else "")
                + ". Reports format compliance, yes rate, agreement of the generated answer with "
                "the family readout, flip rates under both readouts and the paired report-absent "
                "minus report-present difference under both.")
    if args.task:
        task = args.task
    prompt_bits = []
    if instruction:
        prompt_bits.append(f"question text followed by one space and {instruction!r}")
    if generation:
        prompt_bits.append(
            f"greedy generation of up to {generation['max_new_tokens']} new tokens from the same "
            f"pass, decoded text parsed by the rule: {generation['rule']}")
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task,
        "started_at": started,
        "finished_at": finished,
        "git_commit": git_commit,
        "command": [args.command],
        "model": {"name": summary["model"], "revision": summary["revision"]},
        "method": {
            "readout": ("forced_choice_family_sum_argmax+greedy_generation_parsed" if generation
                        else "forced_choice_family_sum_argmax"),
            "prompt_version": (
                "image first, then 'Report: <report>\\n\\nQuestion: <question>' (report cells) or "
                f"'Question: <question>' (no-report cells); {notes['template_note']}"
                "; answer = argmax over the summed probabilities of the yes "
                f"family {fams['yes']} and the no family {fams['no']} at the first generated "
                f"position; {notes['image_note']}"
                + "".join(f"; {b}" for b in prompt_bits)),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "MIMIC-CXR via $WORK/pairs/mimic_test.json",
            "manifest_sha256": summary["pairs_sha256"],
            "pairs_sha256": summary["pairs_sha256"],
            "n_cases": int(metrics["n_cases"]),
            "seed": 0,
            "split_policy": ("Held-out test split, 3,199 pairs over 293 patients, identical pair "
                             "set to every other MIMIC arm."),
        },
        "environment": {
            "hardware": args.hardware,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": _sha256(env_dst),
        },
        "artifacts": [
            {"name": Path(rel).name, "path": rel, "sha256": _sha256(p),
             "size_bytes": p.stat().st_size, "committed": True}
            for rel, p in artifacts
        ],
        "metrics": metrics,
        "limitations": [
            (f"{notes['model_note']}; the "
             "family readout is the first-token family probability and the generated readout is "
             "the greedy continuation parsed by a fixed rule, both from one pass; neither is a "
             "free-text eval." if generation else
             f"{notes['model_note']}; its "
             "yes/no readout is the first-token family probability, not a generated answer, so it "
             "is comparable to the MedGemma forced-choice readout but not to a free-text eval."),
            *notes["arch_limitations"][:1],
            "Accuracy is scored against the concordant case's own CheXpert label in every cell "
            "(discordant-label accuracy is reported separately); the discordant-image accuracy "
            "is a consistency measure, not competence on the substituted image.",
            "One finding question per case, the same unit as the MedGemma cell D record and not "
            "the 14-question-per-case headline unit.",
            *notes["arch_limitations"][1:],
        ],
    }
    if instruction:
        record["limitations"].append(
            f"The answer instruction changes the prompt relative to an un-instructed {model_short} "
            "prompt, so its flip rates are a readout check under the instructed prompt, not a "
            "replication of any un-instructed record's numbers.")
    if generation:
        record["limitations"].append(
            "Generated-readout flip rates are computed among cases whose generation is scoreable "
            "on both images (n_both_scoreable in the metrics); the 3way variant keeps unscoreable "
            "as its own category and covers every case.")
    yes_c = summary["cells"]["noreport_concordant"]["yes_rate"]
    yes_d = summary["cells"]["noreport_discordant"]["yes_rate"]
    if max(yes_c, yes_d) >= 0.95:
        record["limitations"].append(
            f"Answer saturation in the no-report cells: the yes rate is {yes_c:.4f} on the own "
            f"image and {yes_d:.4f} on the substituted image, so the report-absent flip rate is "
            "bounded near zero by a yes prior, not by image tracking. The absent-minus-present "
            "comparison is therefore not informative for this model at this prompt; only the "
            "report-present cells (A, B) carry a non-degenerate readout.")
    record["limitations"].extend(args.limitation or [])
    rec_text = json.dumps(record, indent=2) + "\n"
    assert_no_raw_mimic_ids(rec_text, context=str(rec_dir / "run.json"))
    (rec_dir / "run.json").write_text(rec_text, encoding="utf-8")
    with (rec_dir / "checksums.sha256").open("w") as f:
        f.write(f"{_sha256(rec_dir / 'run.json')}  run.json\n")
        for rel, p in artifacts:
            f.write(f"{_sha256(p)}  {rel}\n")
    try:
        from runrecord import schema_errors
        errs = schema_errors(record)
        print(f"schema errors: {len(errs)}")
        for e in errs:
            print("  ", e)
    except Exception as exc:  # pragma: no cover
        print(f"schema validation skipped: {exc}")
    print(f"DONE, wrote {rec_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--pairs", type=Path, required=True)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--revision", default=DEFAULT_REVISION)
    r.add_argument("--device-map", default="cuda")
    r.add_argument("--arch", default="qwen3vl", choices=("qwen3vl", "llava_next", "chexagent", "llava_med"),
                   help="input builder: qwen3vl reproduces the Qwen3-VL image token expansion, "
                        "llava_next uses the checkpoint's own LlavaNextProcessor, chexagent the remote-code "
                        "tokenizer with the image as a path, llava_med the converted LLaVA-Med checkpoint's "
                        "LlavaProcessor with pad-to-square images")
    r.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS,
                   help="qwen3vl only; llava_next uses the checkpoint's anyres grid")
    r.add_argument("--min-pixels", type=int, default=None)
    r.add_argument("--answer-instruction", action="store_true",
                   help=f"append {ANSWER_INSTRUCTION!r} to the question text of every case")
    r.add_argument("--generate", type=int, default=0, metavar="N",
                   help="besides the family readout, greedily generate up to N new tokens per case, "
                        "store the decoded text and its parsed yes/no; the family readout is taken "
                        "from the first step of that same generation")
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="build the first case's inputs, no model")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_summarize)

    c = sub.add_parser("record")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    c.add_argument("--environment", type=Path, required=True)
    c.add_argument("--git-commit", required=True)
    c.add_argument("--hardware", required=True)
    c.add_argument("--command", required=True)
    c.add_argument("--run-slug", default="second-family-qwen35-9b",
                   help="middle of the run id, lowercase letters, digits and hyphens")
    c.add_argument("--task", default=None,
                   help="replace the generated task description (the framing of the arm)")
    c.add_argument("--limitation", action="append", default=None,
                   help="append one more limitation line, repeatable")
    c.set_defaults(fn=cmd_record)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
