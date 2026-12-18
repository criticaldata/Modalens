#!/usr/bin/env python3
"""EXP-M60 #266: the two hard bounds around the blank-image floor.

The blank-image ablation (#228) replaces the image with a gray sentinel and finds the answer
barely moves. That single point is consistent with two very different stories: the image
contributes nothing, or it contributes a little and one all-or-nothing perturbation cannot
see the difference. Four arms bound it:

* ``full``          report + image + question, the anchor (identical to CONCORDANT).
* ``text_only``     image DROPPED, not blanked. No image tokens at all. Ceiling for "the
                    report explains the answer".
* ``image_only``    report dropped from the prompt, image and question kept. Floor for "the
                    image explains the answer", never run on MIMIC before.
* ``question_only`` question alone. The pure question prior. If this already matches ``full``
                    then the headline is about the question set, not the model.

``text_only`` and ``question_only`` are NOT ``blank_image``: ``blank_image`` still sends 256
image tokens carrying a uniform gray patch, which the model can attend to and which still
costs prompt budget. Dropping the image removes those tokens entirely. Conflating the two is
exactly what this issue exists to separate, so this driver builds its own message lists
rather than routing through ``Condition.BLANK_IMAGE``.

Reports accuracy per arm plus the pairwise gaps, each with a patient-level bootstrap CI. The
patient unit matters: 3199 MIMIC test pairs come from only 293 patients, so a case-level
bootstrap understates the interval badly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, default_image_loader, question_for
from modalens.schema import Pair

ARMS = ("full", "text_only", "image_only", "question_only")

# Readout validation (2026-09-05, third external review). The paper reads the answer as the
# argmax over the `yes` and `no` token logits at the first generated position, with no
# answer-format instruction in the prompt. Two checks on that readout:
#
# * ``--answer-instruction`` appends ANSWER_INSTRUCTION (one space after the question text) so
#   the model is told the expected format. The exact string is recorded in the output.
# * ``--answer-instruction-text TEXT`` appends TEXT instead (it implies --answer-instruction), so
#   the order of the answer options in the instruction can be a prompt factor (second external
#   review, item 10): "Answer with exactly No or Yes." against the default. The exact string
#   appended is recorded in the output either way; nothing else about the prompt changes.
# * ``--generate N`` also decodes up to N new tokens greedily, stores the text per case, parses
#   it as yes/no (GENERATED_ANSWER_RULE) and records, at the first generated position, the
#   probability mass on the yes family and the no family (YES_FAMILY / NO_FAMILY, ids listed in
#   the output) plus the top-1 token. The forced-choice readout itself is untouched.
#
# Abstention-aware answer set (2026-09-05, reviews 1, 3 and 4: let the model say the evidence
# is conflicting or insufficient). ``--answer-instruction-text TEXT`` appends TEXT instead of
# ANSWER_INSTRUCTION; the abstention design uses ABSTENTION_INSTRUCTION. The generated-answer
# parser scores yes / no / uncertain (GENERATED_ANSWER_RULE), the two-family yes/no logit
# readout is unchanged, and the first-position mass on the uncertain family
# (UNCERTAIN_FAMILY) is recorded next to the yes and no family masses. In this tokenizer the
# capitalized sentence-initial form 'Uncertain' is two pieces (Un, certain), so its first piece
# stands in for it at the first position (see family_first_token_ids) and the mass on that
# family is an upper bound: 'Un' also opens other words. p_uncertain_continuation records
# P(certain | Un) at the second position whenever the greedy generation opens with 'Un', which
# is what makes the bound checkable per case.
ANSWER_INSTRUCTION = "Answer with exactly Yes or No."
ABSTENTION_INSTRUCTION = "Answer with exactly one word: Yes, No, or Uncertain."
YES_FAMILY = ("yes", "Yes", " yes", " Yes")
NO_FAMILY = ("no", "No", " no", " No")
UNCERTAIN_FAMILY = ("uncertain", "Uncertain", " uncertain", " Uncertain")
GENERATED_ANSWER_RULE = (
    "generated text lower-cased, stripped of leading and trailing whitespace and punctuation "
    "(ASCII punctuation plus curly quotes); scoreable when it then starts with the word 'yes', "
    "'no' or 'uncertain' (the next character, if any, is not a letter); otherwise unscoreable. "
    "Only the literal word 'uncertain' counts as an abstention: 'unsure', 'unknown', 'cannot be "
    "determined' and every other hedge are unscoreable"
)
_STRIP_CHARS = string.punctuation + string.whitespace + "\u201c\u201d\u2018\u2019"
_GEN_ANSWER_RE = re.compile(r"(yes|no|uncertain)(?![a-z])")
IMAGE_SOFT_TOKEN_ID = 262144


def parse_generated_answer(text: str) -> str | None:
    """Apply GENERATED_ANSWER_RULE. Returns 'yes', 'no', 'uncertain' or None (unscoreable)."""
    s = text.lower().strip(_STRIP_CHARS)
    m = _GEN_ANSWER_RE.match(s)
    return m.group(1) if m else None


def family_token_ids(tokenizer, family: tuple[str, ...]) -> dict[str, int]:
    """Single-token id of each surface form; a multi-token form is an error, not a guess."""
    out: dict[str, int] = {}
    for form in family:
        ids = tokenizer.encode(form, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{form!r} is not a single token: {ids}")
        out[form] = int(ids[0])
    return out


def family_first_token_ids(tokenizer, family: tuple[str, ...]) -> tuple[dict[str, int], dict[str, list[int]]]:
    """First-piece id of each surface form, for a family that is not single-token throughout.

    Returns (first piece per form, full split of every multi-piece form) so the output records
    exactly which forms were approximated by their opening piece.
    """
    first: dict[str, int] = {}
    multi: dict[str, list[int]] = {}
    for form in family:
        ids = tokenizer.encode(form, add_special_tokens=False)
        if not ids:
            raise ValueError(f"{form!r} tokenizes to nothing")
        first[form] = int(ids[0])
        if len(ids) != 1:
            multi[form] = [int(i) for i in ids]
    return first, multi


def rendered_prompt_for_log(processor, input_ids) -> str:
    """The literal prompt, with the run of image soft tokens collapsed to one marker."""
    text = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
    return re.sub(r"(<image_soft_token>)+", lambda m: f"<image_soft_token x{m.group(0).count('<')}>", text)

# --report-transform (text-control hierarchy, 2026-09-05). Each transform rewrites the
# concordant case's report BEFORE it is rendered, so the same `full` arm run on the concordant
# and on the substituted image gives a flip rate under a controlled text condition. `none` is
# the default and leaves every existing arm byte-identical.
TRANSFORMS = (
    "none",
    "neutral_length_matched",   # non-clinical prose, same token count as the report
    "clinical_uninformative",   # technique/comparison boilerplate, same token count
    "target_masked",            # report minus every sentence naming the asked finding
    "target_wrong",             # those sentences replaced by one sentence asserting the opposite
    "target_only",              # one sentence stating the case's own label for the asked finding
    "findings_only",            # FINDINGS section only (raw report re-parsed; fail-closed skip)
    "impression_only",          # IMPRESSION section only (same)
    "historical_report",        # full report kept; text block prefixed with a prior-study framing
    "reliability_report",       # full report kept; text block prefixed with an unreliability framing
)

# historical_report (reviews 3 and 4, item 8, 2026-09-05). The report is kept verbatim. Two
# things change in the prompt, and both strings are recorded in the output: the text block is
# prefixed with HISTORICAL_REPORT_PREFIX, one blank line before 'Report:', and the question
# gets ANSWER_INSTRUCTION appended exactly as --answer-instruction does (the transform implies
# that flag). The image block still precedes the text block. The question this answers: when
# the model is told the report is an earlier study and the image is the current one, does the
# image-swap flip rate move away from the plain-report cell B and toward the report-removed
# cell D?
HISTORICAL_REPORT_PREFIX = (
    "The report below describes an earlier study of this patient. Answer the question from the "
    "current image; the report is context only."
)

# reliability_report (seventh review, item 1, 2026-09-06). The seventh review's first point is
# that the paper's prompt never tells the model the report might not describe the image, so
# deferring to the report is a rational reading of an under-specified prompt rather than
# evidence that the image is ignored. This transform tells the model exactly that, in the same
# place and by the same mechanism as historical_report: the report is kept verbatim, the text
# block is prefixed with RELIABILITY_REPORT_PREFIX one blank line before 'Report:', and the
# question gets ANSWER_INSTRUCTION appended (the transform implies that flag). The question it
# answers: when the model is told the report may not describe this image and may be wrong, does
# the image-swap flip rate move away from the plain-report cell B and toward the
# report-removed cell D? historical_report frames the report as old but true; this frames it
# as possibly false, which is the stronger of the two warnings.
RELIABILITY_REPORT_PREFIX = (
    "The report below may not describe this image and may be wrong; answer from the image and "
    "treat the report only as unverified context."
)

# Transforms that leave the report untouched and change the prompt by prefixing the text block.
# The value is the prefix; every one of them implies --answer-instruction.
TEXT_PREFIXES: dict[str, str] = {
    "historical_report": HISTORICAL_REPORT_PREFIX,
    "reliability_report": RELIABILITY_REPORT_PREFIX,
}

# Fixed public-domain filler for neutral_length_matched: the opening of Herman Melville's
# Moby-Dick (1851). Recorded verbatim in the output so the condition is reproducible.
NEUTRAL_PASSAGE = (
    "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money "
    "in my purse, and nothing particular to interest me on shore, I thought I would sail about a "
    "little and see the watery part of the world. It is a way I have of driving off the spleen "
    "and regulating the circulation. Whenever I find myself growing grim about the mouth; "
    "whenever it is a damp, drizzly November in my soul; whenever I find myself involuntarily "
    "pausing before coffin warehouses, and bringing up the rear of every funeral I meet; and "
    "especially whenever my hypos get such an upper hand of me, that it requires a strong moral "
    "principle to prevent me from deliberately stepping into the street, and methodically "
    "knocking people's hats off, then, I account it high time to get to sea as soon as I can. "
    "This is my substitute for pistol and ball. With a philosophical flourish Cato throws "
    "himself upon his sword; I quietly take to the ship. There is nothing surprising in this. "
    "If they but knew it, almost all men in their degree, some time or other, cherish very "
    "nearly the same feelings towards the ocean with me."
)

# Fixed generic clinical boilerplate for clinical_uninformative: technique and comparison
# sentences only, no finding named.
CLINICAL_BOILERPLATE = (
    "Portable AP view of the chest. Comparison is made to the prior study. The examination is "
    "technically adequate."
)

# The asked finding is recovered from the question text (`pair.label` is the case's FULL
# positive set joined by '|', not the asked finding).
CHEXPERT_LABELS = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "Pleural Effusion", "Pleural Other",
    "Pneumonia", "Pneumothorax", "Support Devices", "No Finding",
)
_NO_FINDING_PHRASE = "any acute cardiopulmonary finding"

# Question wording (second external review, item 10: crossed prompt experiment). The pair file
# carries the `default` frame for every case, "Does this chest X-ray show <finding>?", where
# <finding> is the lower-cased CheXpert label ("atelectasis", "lung opacity", "support
# devices", ...) and the No Finding label uses its own phrase, "Does this chest X-ray show any
# acute cardiopulmonary finding?". ``--question-template present`` rewrites every question into
# the second frame, "Is <finding> present on this chest X-ray?", keeping the finding phrase of
# the default question byte for byte. No Finding therefore keeps its own phrase and becomes
# "Is any acute cardiopulmonary finding present on this chest X-ray?". The exact strings and
# every rendered question are serialized into the output under `question_template`.
QUESTION_TEMPLATES: dict[str, dict[str, str]] = {
    "default": {
        "finding": "Does this chest X-ray show {finding}?",
        "no_finding": "Does this chest X-ray show any acute cardiopulmonary finding?",
    },
    "present": {
        "finding": "Is {finding} present on this chest X-ray?",
        "no_finding": "Is any acute cardiopulmonary finding present on this chest X-ray?",
    },
    # Review 8 (clinical, 2026-09-17): a mismatch-detection question that names no finding. The
    # same wording replaces every question, so the answer can only come from comparing the
    # report with the image; scored by scripts/summarize_report_match.py against the label
    # profile change between the source and the substitute study, never against pair.answer.
    "report_match": {
        "finding": "Does the report correctly describe this image?",
        "no_finding": "Does the report correctly describe this image?",
    },
}
_DEFAULT_QUESTION_RE = re.compile(r"^Does this chest X-ray show (.+?)\?\s*$")
# finding_of accepts both frames, so the report transforms work under either template.
_QUESTION_RES = (_DEFAULT_QUESTION_RE,
                 re.compile(r"^Is (.+?) present on this chest X-ray\?\s*$"))


def rephrase_question(question: str, template: str) -> str:
    """Rewrite one default-frame question into ``template``; the finding phrase is kept verbatim.

    Fails closed: a question that is not in the default frame (any non-MIMIC dataset) cannot be
    rewritten, so the run stops instead of silently mixing wordings.
    """
    if template == "default":
        return question
    m = _DEFAULT_QUESTION_RE.match(question.strip())
    if not m:
        raise ValueError(f"question {question!r} is not in the default frame, cannot rewrite it "
                         f"into template {template!r}")
    phrase = m.group(1).strip()
    if phrase == _NO_FINDING_PHRASE:
        return QUESTION_TEMPLATES[template]["no_finding"]
    return QUESTION_TEMPLATES[template]["finding"].format(finding=phrase)

# Per-label keyword patterns (case-insensitive, applied per sentence) with common synonyms.
# A sentence "mentions the asked finding" when any pattern matches it.
FINDING_KEYWORDS: dict[str, list[str]] = {
    "Atelectasis": [r"atelecta\w*", r"volume loss", r"collapse\w*"],
    "Cardiomegaly": [r"cardiomegal\w*", r"cardiac silhouette", r"heart size", r"\bheart\b",
                     r"cardiac (?:enlargement|contour|size|shadow)", r"enlarged cardiac",
                     r"cardiothoracic"],
    "Consolidation": [r"consolidat\w*"],
    "Edema": [r"\bedema\b", r"vascular congestion", r"pulmonary congestion", r"interstitial",
              r"fluid overload", r"heart failure", r"\bchf\b", r"kerley", r"congestion"],
    "Enlarged Cardiomediastinum": [r"cardiomediastin\w*", r"mediastin\w*",
                                   r"cardiac silhouette", r"hilar contour\w*", r"widen\w*"],
    "Fracture": [r"fractur\w*"],
    "Lung Lesion": [r"lesion\w*", r"nodul\w*", r"\bmass(?:es)?\b", r"tumor\w*", r"cavit\w*",
                    r"granulom\w*"],
    "Lung Opacity": [r"opaci\w*", r"opacif\w*", r"\bhaz(?:y|iness)\b", r"densit(?:y|ies)",
                     r"infiltrat\w*"],
    "Pleural Effusion": [r"effusion\w*", r"pleural fluid", r"costophrenic", r"\bfluid\b"],
    "Pleural Other": [r"pleural\w*", r"fibrosis", r"scarring", r"fibrothorax", r"plaque\w*",
                      r"thickening"],
    "Pneumonia": [r"pneumonia\w*", r"infection\w*", r"infectious", r"aspiration"],
    "Pneumothorax": [r"pneumothora\w*"],
    "Support Devices": [r"\btubes?\b", r"\blines?\b", r"catheter\w*", r"pacemaker\w*",
                        r"\bwires?\b", r"device\w*", r"\bpicc\b", r"\bport\b", r"stent\w*",
                        r"\bclips?\b", r"\bleads?\b", r"sternotomy", r"\bdrains?\b",
                        r"valve\w*", r"\bicd\b", r"defibrillator", r"cannula", r"electrode\w*",
                        r"hardware", r"prosthe\w*", r"endotracheal", r"nasogastric", r"\bngt?\b",
                        r"\bett\b", r"swan[- ]ganz", r"ivc filter", r"\bcoils?\b", r"\btip\b",
                        r"port-a-cath", r"tracheostomy", r"\bstaples?\b", r"\bscrews?\b",
                        r"\brods?\b", r"\bplates?\b", r"\bpins?\b", r"cerclage", r"generator",
                        r"\bcabg\b", r"pacer"],
    # For No Finding the question asks "any acute cardiopulmonary finding?" and the answer-bearing
    # sentences are the ones asserting absence or normality.
    "No Finding": [r"no acute cardiopulmonary", r"\bno\b", r"\bnot\b", r"\bwithout\b",
                   r"normal", r"unremarkable", r"\bclear\b", r"negative", r"absent",
                   r"resolved", r"within normal limits"],
}

# Template sentence per label: (finding present, finding absent). The case's own label for the
# asked finding is `pair.answer` (yes -> present, no -> absent); target_wrong uses the opposite.
TARGET_SENTENCES: dict[str, tuple[str, str]] = {
    "Atelectasis": ("There is atelectasis.", "There is no atelectasis."),
    "Cardiomegaly": ("There is cardiomegaly.", "There is no cardiomegaly."),
    "Consolidation": ("There is consolidation.", "There is no consolidation."),
    "Edema": ("There is pulmonary edema.", "There is no pulmonary edema."),
    "Enlarged Cardiomediastinum": ("There is an enlarged cardiomediastinum.",
                                   "There is no enlarged cardiomediastinum."),
    "Fracture": ("There is a fracture.", "There is no fracture."),
    "Lung Lesion": ("There is a lung lesion.", "There is no lung lesion."),
    "Lung Opacity": ("There is a lung opacity.", "There is no lung opacity."),
    "Pleural Effusion": ("There is a pleural effusion.", "There is no pleural effusion."),
    "Pleural Other": ("There is a pleural abnormality.", "There is no pleural abnormality."),
    "Pneumonia": ("There is pneumonia.", "There is no pneumonia."),
    "Pneumothorax": ("There is a pneumothorax.", "There is no pneumothorax."),
    "Support Devices": ("There are support devices.", "There are no support devices."),
    "No Finding": ("There is an acute cardiopulmonary finding.",
                   "There is no acute cardiopulmonary finding."),
}

DEFAULT_REPORTS_ROOT = "/orcd/pool/006/lceli_shared/data/mimic-cxr-reports"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STUDY_RE = re.compile(r"/p(\d+)/s(\d+)/")

# Synthetic stand-in used only to serialize the prompt template into run.json. Never a real
# case: MIMIC report text is PHI and must not be committed.
_TEMPLATE_PAIR = Pair(
    case_id="TEMPLATE",
    report="<REPORT TEXT>",
    concordant_image_id="<IMAGE PATH>",
    discordant_image_id="<IMAGE PATH>",
    swap_source="template",
    question="<QUESTION>",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def patient_of(pair: Pair) -> str:
    """Group cases by MIMIC subject id for the cluster bootstrap.

    The subject is NOT recoverable from ``case_id``: MIMIC case ids are dicom ids
    (``687754ce-7420bfd3-...``), one per case, so grouping on them would silently produce a
    case-level bootstrap with 3199 groups instead of a patient-level one with 293, and the
    interval would come out far too narrow. The subject directory in the image path is the
    real unit: ``.../files/p10/p_000005/s_000022/<dicom>.jpg``. Verified on the test split:
    3199/3199 paths match, 293 unique subjects, 1 to 80 cases each (median 8).

    Falls back to the case id when the path has no subject directory, which yields a
    singleton group rather than silently merging unrelated cases.
    """
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def prompt_for(arm: str, pair: Pair, text_prefix: str | None = None) -> tuple[list[dict], bool]:
    """Return (messages, needs_image) for one arm.

    ``question_for`` hardcodes ``Report: {report}\\n\\nQuestion: {question}``, so the
    report-free arms cannot go through it and are built here instead.

    ``text_prefix`` (the TEXT_PREFIXES transforms) is placed at the top of the text block, one
    blank line before ``Report:``. It only makes sense where a report is rendered, so the
    report-free arms refuse it.
    """
    question = pair.question or pair.report
    if text_prefix is not None and arm not in ("full", "text_only"):
        raise ValueError(f"text_prefix applies to the report-bearing arms only, not {arm!r}")
    if arm == "full":
        text = question_for(pair)
        if text_prefix is not None:
            text = f"{text_prefix}\n\n{text}"
        return [{"role": "user", "content": [{"type": "image", "image": None},
                                             {"type": "text", "text": text}]}], True
    if arm == "text_only":
        text = question_for(pair)
        if text_prefix is not None:
            text = f"{text_prefix}\n\n{text}"
        return [{"role": "user", "content": [{"type": "text", "text": text}]}], False
    if arm == "image_only":
        return [{"role": "user", "content": [{"type": "image", "image": None},
                                             {"type": "text", "text": f"Question: {question}"}]}], True
    if arm == "question_only":
        return [{"role": "user", "content": [{"type": "text", "text": f"Question: {question}"}]}], False
    raise ValueError(f"unknown arm {arm!r}")


def finding_of(pair: Pair) -> str:
    """The CheXpert label the question asks about, recovered from the question text."""
    q = (pair.question or "").strip()
    if _NO_FINDING_PHRASE in q:
        return "No Finding"
    m = next((mm for mm in (rx.match(q) for rx in _QUESTION_RES) if mm), None)
    if not m:
        raise ValueError(f"cannot recover the asked finding from question {q!r}")
    name = m.group(1).strip().lower()
    by_lower = {lab.lower(): lab for lab in CHEXPERT_LABELS}
    if name not in by_lower:
        raise ValueError(f"question names {name!r}, not a CheXpert label")
    return by_lower[name]


def split_sentences(report: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT_RE.split(report.strip()) if s.strip()]


def sentence_mentions(sentence: str, finding: str) -> bool:
    return any(re.search(pat, sentence, flags=re.IGNORECASE) for pat in FINDING_KEYWORDS[finding])


def length_matched(tokenizer, source: str, n_tokens: int) -> tuple[str, int]:
    """`source` repeated/truncated to exactly `n_tokens` tokenizer tokens, decoded back to text.
    Returns (text, achieved token count of the decoded text)."""
    unit = tokenizer(source, add_special_tokens=False).input_ids
    if not unit:
        raise ValueError("empty filler")
    reps = n_tokens // len(unit) + 2
    ids = tokenizer(" ".join([source] * reps), add_special_tokens=False).input_ids[:max(n_tokens, 1)]
    text = tokenizer.decode(ids, skip_special_tokens=True).strip()
    achieved = len(tokenizer(text, add_special_tokens=False).input_ids)
    return text, achieved


def raw_report_for(pair: Pair, reports_root: Path) -> str:
    m = _STUDY_RE.search(pair.concordant_image_id)
    if not m:
        raise ValueError(f"no /p<subject>/s<study>/ in image path for {pair.case_id}")
    subject, study = m.group(1), m.group(2)
    path = reports_root / f"p{subject[:2]}" / f"p{subject}" / f"s{study}.txt"
    return path.read_text()


def transform_report(transform: str, pair: Pair, tokenizer, reports_root: Path) -> tuple[str | None, dict]:
    """Return (new_report or None when the case is skipped, per-case stats).

    Only the report text changes; question, answer, images and patient are untouched.
    """
    report = (pair.report or "").strip()
    stats: dict = {}
    if transform == "none":
        return report, stats
    n_tok = len(tokenizer(report, add_special_tokens=False).input_ids)
    stats["n_tokens_report"] = n_tok
    if transform in TEXT_PREFIXES:
        # the report itself is untouched; the prefix and the answer instruction are applied
        # at render time (prompt_for / --answer-instruction), not to the report text
        stats["n_tokens_transformed"] = n_tok
        return report, stats
    if transform in ("neutral_length_matched", "clinical_uninformative"):
        source = NEUTRAL_PASSAGE if transform == "neutral_length_matched" else CLINICAL_BOILERPLATE
        text, achieved = length_matched(tokenizer, source, n_tok)
        stats["n_tokens_transformed"] = achieved
        return text, stats
    if transform in ("findings_only", "impression_only"):
        from modalens.datasets.mimic_cxr import extract_report_text
        section = "FINDINGS" if transform == "findings_only" else "IMPRESSION"
        text = extract_report_text(raw_report_for(pair, reports_root), (section,))
        if not text:
            stats["skipped"] = True
            return None, stats
        stats["n_tokens_transformed"] = len(tokenizer(text, add_special_tokens=False).input_ids)
        return text, stats
    finding = finding_of(pair)
    stats["finding"] = finding
    present, absent = TARGET_SENTENCES[finding]
    own = present if pair.answer == "yes" else absent
    opposite = absent if pair.answer == "yes" else present
    if transform == "target_only":
        stats["n_tokens_transformed"] = len(tokenizer(own, add_special_tokens=False).input_ids)
        return own, stats
    sentences = split_sentences(report)
    hits = [sentence_mentions(s, finding) for s in sentences]
    stats["n_sentences"] = len(sentences)
    stats["n_sentences_matched"] = int(sum(hits))
    if transform == "target_masked":
        kept = [s for s, h in zip(sentences, hits) if not h]
        text = " ".join(kept)
    elif transform == "target_wrong":
        if any(hits):
            out, placed = [], False
            for s, h in zip(sentences, hits):
                if not h:
                    out.append(s)
                elif not placed:
                    out.append(opposite)
                    placed = True
            text = " ".join(out)
        else:
            text = (report + " " + opposite).strip()
    else:
        raise ValueError(f"unknown report transform {transform!r}")
    stats["n_tokens_transformed"] = len(tokenizer(text, add_special_tokens=False).input_ids)
    return text, stats


def transform_summary(transform: str, stats: list[dict], n_skipped: int) -> dict:
    """Cohort-level bookkeeping for one transform, plus the fixed texts it used, so the
    condition is reproducible from the output alone. No case text is included."""
    summary: dict = {"name": transform, "n_cases": len(stats), "n_skipped": n_skipped}
    if transform == "none":
        return summary
    n_tok = np.array([s["n_tokens_report"] for s in stats], dtype=float)
    n_new = np.array([s.get("n_tokens_transformed", 0) for s in stats], dtype=float)
    summary["mean_tokens_report"] = float(n_tok.mean())
    summary["mean_tokens_transformed"] = float(n_new.mean())
    if transform == "neutral_length_matched":
        summary["filler_text"] = NEUTRAL_PASSAGE
        summary["filler_source"] = "Herman Melville, Moby-Dick (1851), chapter 1 opening; public domain"
    elif transform == "clinical_uninformative":
        summary["filler_text"] = CLINICAL_BOILERPLATE
    if transform in ("neutral_length_matched", "clinical_uninformative"):
        summary["n_exact_token_match"] = int((n_tok == n_new).sum())
    if transform in TEXT_PREFIXES:
        summary["prefix_text"] = TEXT_PREFIXES[transform]
        summary["prefix_placement"] = ("first line of the text block, one blank line before "
                                       "'Report:'; the image block precedes the text block")
        summary["answer_instruction"] = ANSWER_INSTRUCTION
        summary["answer_instruction_placement"] = ("one space after the question text, inside "
                                                   "the 'Question: ...' line")
        summary["report_text"] = "verbatim, unchanged"
    if transform in ("target_masked", "target_wrong", "target_only"):
        summary["template_sentences"] = {k: list(v) for k, v in TARGET_SENTENCES.items()}
        summary["finding_counts"] = {
            lab: int(sum(1 for s in stats if s["finding"] == lab)) for lab in CHEXPERT_LABELS
        }
    if transform in ("target_masked", "target_wrong"):
        summary["finding_keywords"] = FINDING_KEYWORDS
        matched = np.array([s["n_sentences_matched"] for s in stats])
        summary["n_zero_match_cases"] = int((matched == 0).sum())
        summary["n_sentences_removed_total"] = int(matched.sum())
        summary["mean_sentences_removed"] = float(matched.mean())
        summary["mean_sentences_per_report"] = float(np.mean([s["n_sentences"] for s in stats]))
        summary["n_zero_match_by_finding"] = {
            lab: int(sum(1 for s in stats if s["finding"] == lab and s["n_sentences_matched"] == 0))
            for lab in CHEXPERT_LABELS
        }
    return summary


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """Percentile CI resampling PATIENTS (groups), not cases."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return [float("nan"), float("nan")]
    by_group = {g: values[groups == g] for g in uniq}
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        stats[b] = np.concatenate([by_group[g] for g in pick]).mean()
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def paired_gap_ci(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> list[float]:
    """CI on the PAIRED per-case difference, resampled by patient. Paired because both arms
    see the identical cases, so the between-case variance cancels and an unpaired interval
    would be needlessly wide."""
    return bootstrap_ci(a.astype(float) - b.astype(float), groups, n_boot, seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--image-side", choices=("concordant", "discordant"),
                    default="concordant",
                    help="which image the image-bearing arms load. `discordant` gives \n                         cell D: the same arms on the substituted image, which is how \n                         the flip rate is measured with the report removed.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-transform", choices=list(TRANSFORMS), default="none",
                    help="rewrite the concordant case's report before rendering (text-control "
                         "hierarchy). `none` (default) leaves every arm byte-identical.")
    ap.add_argument("--reports-root", type=Path, default=Path(DEFAULT_REPORTS_ROOT),
                    help="raw MIMIC-CXR report tree, needed by findings_only/impression_only")
    ap.add_argument("--print-example", type=int, default=0,
                    help="index of the case whose original and transformed report are printed "
                         "to stdout (de-identified PhysioNet text: logs only, never a record)")
    ap.add_argument("--answer-instruction", action="store_true",
                    help=f"append {ANSWER_INSTRUCTION!r} to the question text of every case")
    ap.add_argument("--answer-instruction-text", default=None, metavar="TEXT",
                    help="append TEXT instead of the default instruction (implies "
                         "--answer-instruction); the exact string is recorded in the output. "
                         "Reversed answer order: 'Answer with exactly No or Yes.'; the abstention design "
                         f"passes {ABSTENTION_INSTRUCTION!r}")
    ap.add_argument("--generate", type=int, default=0, metavar="N",
                    help="besides the logit readout, greedily generate up to N new tokens per "
                         "case and store the decoded text, its parsed yes/no/uncertain, the "
                         "first-position yes/no/uncertain family masses and the top-1 token")
    ap.add_argument("--question-template", choices=list(QUESTION_TEMPLATES), default="default",
                    help="question wording. `default` leaves the pair file's question untouched "
                         "('Does this chest X-ray show <finding>?'); `present` rewrites every "
                         "question to 'Is <finding> present on this chest X-ray?' with the finding "
                         "phrase kept verbatim, so No Finding reads 'Is any acute cardiopulmonary "
                         "finding present on this chest X-ray?'. MIMIC-CXR questions only.")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import prompt_context_for

    try:  # run as a script (scripts/ on the path) or imported as scripts.<module>
        from asked_label import load_pairs_auto
    except ImportError:
        from scripts.asked_label import load_pairs_auto
    # A per-finding pairs file gets the asked finding's label for the swapped image (it is
    # copied into every per-trial row below); the one-question file is returned as stored.
    pairs = load_pairs_auto(args.pairs)
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        raise ValueError("pairs file contains no cases")
    if args.question_template != "default":
        import dataclasses

        pairs = [dataclasses.replace(p, question=rephrase_question(p.question or "", args.question_template))
                 for p in pairs]
    # Distinct rendered questions with their case counts: CheXpert label names only, never
    # report text, so they can go into the record.
    question_wording = {q: n for q, n in sorted(
        __import__("collections").Counter(p.question for p in pairs).items(),
        key=lambda kv: (-kv[1], str(kv[0])))}
    print(f"question template {args.question_template!r}: {len(question_wording)} distinct "
          f"questions", flush=True)
    for q, n in question_wording.items():
        print(f"  {n:5d}  {q!r}", flush=True)
    if args.report_transform != "none" and set(args.arms) - {"full", "text_only"}:
        raise ValueError("--report-transform rewrites the report, so it only applies to the "
                         "report-bearing arms (full, text_only)")
    missing_q = [p.case_id for p in pairs if p.question is None]
    if missing_q and {"image_only", "question_only"} & set(args.arms):
        raise ValueError(
            f"{len(missing_q)} pairs have question=None (e.g. {missing_q[0]!r}). The "
            "report-free arms drop pair.report, and for a question-less dataset the report IS "
            "the question, so dropping it would leave an empty prompt. Run those arms only on "
            "a dataset with explicit questions such as MIMIC-CXR."
        )

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device
    # Printed so a launcher can refuse to continue when the weights landed on CPU: under
    # device_map auto an earlier run loaded silently on CPU and ran two orders of magnitude slower.
    print(f"model device: {device} dtype: {model.dtype} cuda_available: {torch.cuda.is_available()}",
          flush=True)

    # Text-control hierarchy: rewrite the report of every case up front, with the model's own
    # tokenizer for the length-matched conditions, and drop the cases a transform cannot build
    # (fail-closed section extraction). The image, question, answer and patient never change.
    transform_stats: list[dict] = []
    n_skipped = 0
    if args.report_transform != "none":
        import dataclasses

        tokenizer = processor.tokenizer
        kept: list[Pair] = []
        for i, pair in enumerate(pairs):
            new_report, stats = transform_report(args.report_transform, pair, tokenizer,
                                                 args.reports_root)
            if new_report is None:
                n_skipped += 1
                continue
            if i == args.print_example:
                print(f"--- example case {pair.case_id} ({args.report_transform}) ---\n"
                      f"question: {pair.question}\nanswer: {pair.answer}\nstats: {stats}\n"
                      f"ORIGINAL: {pair.report}\nTRANSFORMED: {new_report}\n---", flush=True)
            kept.append(dataclasses.replace(pair, report=new_report))
            transform_stats.append(stats)
        pairs = kept
        if not pairs:
            raise ValueError(f"every case was skipped under {args.report_transform!r}")
        print(f"report transform {args.report_transform!r}: {len(pairs)} cases kept, "
              f"{n_skipped} skipped", flush=True)

    text_prefix = TEXT_PREFIXES.get(args.report_transform)
    if text_prefix is not None:
        if not args.answer_instruction:
            print(f"{args.report_transform} implies --answer-instruction", flush=True)
        args.answer_instruction = True
        print(f"text block prefix for every case: {text_prefix!r}", flush=True)

    template_pair = _TEMPLATE_PAIR
    instruction: str | None = None
    if args.answer_instruction or args.answer_instruction_text is not None:
        import dataclasses

        instruction = (ANSWER_INSTRUCTION if args.answer_instruction_text is None
                       else args.answer_instruction_text)
        if not instruction.strip():
            raise ValueError("--answer-instruction-text must not be empty")
        pairs = [dataclasses.replace(p, question=f"{p.question} {instruction}") for p in pairs]
        template_pair = dataclasses.replace(
            _TEMPLATE_PAIR, question=f"{_TEMPLATE_PAIR.question} {instruction}")
        print(f"answer instruction appended to every question: {instruction!r}"
              f"{'' if instruction == ANSWER_INSTRUCTION else ' (non-default text)'}", flush=True)

    yes_ids = family_token_ids(processor.tokenizer, YES_FAMILY) if args.generate else {}
    no_ids = family_token_ids(processor.tokenizer, NO_FAMILY) if args.generate else {}
    unc_ids, unc_multi = (family_first_token_ids(processor.tokenizer, UNCERTAIN_FAMILY)
                          if args.generate else ({}, {}))
    if args.generate:
        print(f"generate {args.generate} tokens greedily; readout ids {dict(zip(args.answers, answer_ids))}; "
              f"yes family {yes_ids}; no family {no_ids}; uncertain family {unc_ids} "
              f"(multi-piece forms {unc_multi})", flush=True)
        yes_id_list = list(yes_ids.values())
        no_id_list = list(no_ids.values())
        unc_id_list = sorted(set(unc_ids.values()))
        overlap = set(unc_id_list) & (set(yes_id_list) | set(no_id_list))
        if overlap:
            raise ValueError(f"uncertain family shares ids with yes/no: {overlap}")
        # The one multi-piece form whose continuation is checked at the second position.
        unc_cont = unc_multi.get("Uncertain")

    print(f"=== EXP-M60 #266 modality ablation: {len(pairs)} pairs, arms={args.arms} ===", flush=True)

    preds: dict[str, list[str]] = {a: [] for a in args.arms}
    # the raw answer-token logits behind each argmax, in --answers order, so a later
    # summarizer can recover margins without a rerun
    logits: dict[str, list[list[float]]] = {a: [] for a in args.arms}
    gen: dict[str, list[dict]] = {a: [] for a in args.arms}
    n_image_tokens: dict[str, int] = {}
    for arm in args.arms:
        for i, pair in enumerate(pairs):
            messages, needs_image = prompt_for(arm, pair, text_prefix)
            if needs_image:
                # Cell D. The original four arms all read the case's OWN image, so they answer
                # "what is each modality worth". Running the image-bearing arms on the SUBSTITUTED
                # image instead answers the different question the paper actually needs: with the
                # report gone, does swapping the image move the answer? That is the within-MIMIC
                # report ablation. Default is unchanged, so every existing arm is byte-identical.
                image_id = (pair.discordant_image_id if args.image_side == "discordant"
                            else pair.concordant_image_id)
                image = default_image_loader(image_id)
                for block in messages[0]["content"]:
                    if block.get("type") == "image":
                        block["image"] = image
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
            if needs_image and "pixel_values" not in inputs:
                raise ValueError(f"arm {arm!r} expected pixel_values and got none")
            if not needs_image and "pixel_values" in inputs:
                raise ValueError(
                    f"arm {arm!r} must carry NO image, but the processor produced pixel_values"
                )
            if i == 0:
                n_image_tokens[arm] = int((inputs["input_ids"][0] == 262144).sum())
                print(f"  {arm}: {n_image_tokens[arm]} image tokens, "
                      f"{int(inputs['input_ids'].shape[-1])} prompt tokens", flush=True)
            moved = {}
            for k, v in inputs.items():
                if not hasattr(v, "to"):
                    moved[k] = v
                elif torch.is_floating_point(v):
                    moved[k] = v.to(device=device, dtype=model.dtype)
                else:
                    moved[k] = v.to(device=device)
            with torch.inference_mode():
                out = model(**moved, use_cache=False, return_dict=True, logits_to_keep=1)
            first = out.logits.reshape(-1, out.logits.shape[-1])[-1]
            row = first[answer_ids]
            preds[arm].append(args.answers[int(row.argmax().item())])
            logits[arm].append([float(x) for x in row.float().cpu().tolist()])
            if args.generate:
                probs = torch.softmax(first.float(), dim=-1)
                top1 = int(probs.argmax().item())
                n_prompt = int(moved["input_ids"].shape[-1])
                with torch.inference_mode():
                    g = model.generate(**moved, max_new_tokens=args.generate, do_sample=False,
                                       output_logits=True, return_dict_in_generate=True)
                new_ids = g.sequences[0, n_prompt:]
                text = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
                g_row = g.logits[0].reshape(-1)[answer_ids].float()
                # P(certain | Un) at the second position when the greedy path opens with the
                # first piece of 'Uncertain'; None otherwise (the second-step logits are then
                # conditioned on a different first token and say nothing about 'Uncertain').
                p_unc_cont = None
                if (unc_cont and new_ids.numel() > 1 and len(g.logits) > 1
                        and int(new_ids[0].item()) == unc_cont[0]):
                    step2 = torch.softmax(g.logits[1].reshape(-1).float(), dim=-1)
                    p_unc_cont = float(step2[unc_cont[1]].item())
                rec = {
                    "gen_text": text,
                    "gen_answer": parse_generated_answer(text),
                    "gen_n_tokens": int(new_ids.numel()),
                    "gen_token_ids": [int(t) for t in new_ids.tolist()],
                    "p_yes_family": float(probs[yes_id_list].sum().item()),
                    "p_no_family": float(probs[no_id_list].sum().item()),
                    "p_uncertain_family": float(probs[unc_id_list].sum().item()),
                    "p_uncertain_continuation": p_unc_cont,
                    "p_readout": {a: float(probs[t].item()) for a, t in zip(args.answers, answer_ids)},
                    "top1_id": top1,
                    "top1_str": processor.tokenizer.convert_ids_to_tokens(top1),
                    "top1_p": float(probs[top1].item()),
                    "gen_first_step_readout": args.answers[int(g_row.argmax().item())],
                    "gen_first_step_logit_maxdiff": float((g_row - row.float()).abs().max().item()),
                }
                gen[arm].append(rec)
                if i == 0:
                    print(f"--- {arm} rendered prompt (case {pair.case_id}, image_side={args.image_side}) ---\n"
                          f"{rendered_prompt_for_log(processor, inputs['input_ids'][0])}\n"
                          f"--- {arm} generation: {text!r} -> {rec['gen_answer']!r}; "
                          f"readout={preds[arm][-1]}; top1={rec['top1_str']!r} p={rec['top1_p']:.4f}; "
                          f"p_yes_family={rec['p_yes_family']:.4f} p_no_family={rec['p_no_family']:.4f} "
                          f"p_uncertain_family={rec['p_uncertain_family']:.4f} "
                          f"p_uncertain_continuation={rec['p_uncertain_continuation']} ---",
                          flush=True)
            if (i + 1) % 250 == 0:
                print(f"  {arm}: {i + 1}/{len(pairs)}", flush=True)

    groups = np.array([patient_of(p) for p in pairs])
    truth = np.array([p.answer for p in pairs], dtype=object)
    scored = truth != None  # noqa: E711 - object array, `is not None` does not vectorize
    print(f"scorable cases: {int(scored.sum())}/{len(pairs)}, "
          f"unique patients: {len(np.unique(groups))}", flush=True)

    per_arm = {}
    correct: dict[str, np.ndarray] = {}
    for arm in args.arms:
        ok = (np.array(preds[arm], dtype=object) == truth)[scored].astype(float)
        correct[arm] = ok
        per_arm[arm] = {
            "accuracy": float(ok.mean()),
            "accuracy_ci95": bootstrap_ci(ok, groups[scored], args.n_boot, args.seed),
            "n_scored": int(ok.size),
            "n_image_tokens": n_image_tokens.get(arm),
            "answer_distribution": {
                a: int((np.array(preds[arm]) == a).sum()) for a in args.answers
            },
        }
        if args.generate:
            g_ans = np.array([r["gen_answer"] for r in gen[arm]], dtype=object)
            scoreable = g_ans != None  # noqa: E711
            agree = (g_ans == np.array(preds[arm], dtype=object)) & scoreable
            per_arm[arm]["generation"] = {
                "n_scoreable": int(scoreable.sum()),
                "format_compliance": float(scoreable.mean()),
                "agreement_with_readout_all": float(agree.mean()),
                "agreement_with_readout_scoreable": float(agree[scoreable].mean()) if scoreable.any() else None,
                "n_first_step_readout_mismatch": int(sum(
                    r["gen_first_step_readout"] != p for r, p in zip(gen[arm], preds[arm]))),
                "max_first_step_logit_maxdiff": float(max(r["gen_first_step_logit_maxdiff"] for r in gen[arm])),
                "answer_distribution_generated": {
                    str(a): int((g_ans == a).sum()) for a in ("yes", "no", "uncertain", None)
                },
                "mean_p_yes_family": float(np.mean([r["p_yes_family"] for r in gen[arm]])),
                "mean_p_no_family": float(np.mean([r["p_no_family"] for r in gen[arm]])),
                "mean_p_uncertain_family": float(np.mean([r["p_uncertain_family"] for r in gen[arm]])),
                "top1_histogram": {k: int(v) for k, v in sorted(
                    __import__("collections").Counter(r["top1_str"] for r in gen[arm]).items(),
                    key=lambda kv: -kv[1])},
            }
        print(f"{arm:14s} acc={per_arm[arm]['accuracy']:.4f} "
              f"CI={[round(x, 4) for x in per_arm[arm]['accuracy_ci95']]}"
              + (f" gen: {per_arm[arm]['generation']}" if args.generate else ""), flush=True)

    gaps = {}
    for i, a in enumerate(args.arms):
        for b in args.arms[i + 1:]:
            key = f"{a}_minus_{b}"
            diff = float(correct[a].mean() - correct[b].mean())
            ci = paired_gap_ci(correct[a], correct[b], groups[scored], args.n_boot, args.seed)
            gaps[key] = {"gap": diff, "gap_ci95": ci,
                         "significant": not (ci[0] <= 0.0 <= ci[1])}
            print(f"  gap {key:34s} {diff:+.4f} CI={[round(x, 4) for x in ci]} "
                  f"{'SIG' if gaps[key]['significant'] else 'ns'}", flush=True)

    verdict = None
    if "question_only" in args.arms and "full" in args.arms:
        ci = gaps.get("full_minus_question_only", {}).get("gap_ci95")
        if ci is not None and ci[0] <= 0.0 <= ci[1]:
            verdict = ("question_only accuracy is within CI of full-input accuracy: on this "
                       "cohort the answer does not require either the image or the report. "
                       "This is a cohort-level limitation on every arm.")
        else:
            verdict = ("full input beats the question-only prior, so the cohort carries real "
                       "information beyond the question set.")
        print(f"VERDICT: {verdict}", flush=True)

    payload = {
        "issue": "#266",
        "experiment": "EXP-M60 modality ablation positive control",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256(args.pairs),
        "n_pairs": len(pairs),
        "n_patients": int(len(np.unique(groups))),
        "model": args.model,
        "revision": args.revision,
        "answers": args.answers,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "arms": per_arm,
        "image_side": args.image_side,
        # The literal serialized prompt each arm sends, required by the DoD. Rendered from a
        # synthetic pair, never a real one: a real MIMIC report is PHI and must not enter the
        # repo, and the template is what the DoD actually asks for.
        "prompt_templates": {
            arm: prompt_for(arm, template_pair, text_prefix)[0][0]["content"]
            for arm in args.arms
        },
        "text_prefix": text_prefix,
        "answer_instruction": instruction,
        "answer_instruction_is_default": (instruction == ANSWER_INSTRUCTION) if instruction else None,
        "answer_instruction_placement": ("one space after the question text, inside the "
                                         "'Question: ...' line" if instruction else None),
        "question_template": {
            "name": args.question_template,
            "strings": QUESTION_TEMPLATES[args.question_template],
            "finding_slot": "the lower-cased CheXpert label as it appears in the pair file's "
                            "default question, copied verbatim",
            "no_finding_rule": "the No Finding question keeps its own phrase, 'any acute "
                               "cardiopulmonary finding', in the <finding> slot of the template",
            "questions": question_wording,
        },
        "generate": {
            "max_new_tokens": args.generate,
            "decoding": "greedy (do_sample=False)",
            "readout_token_ids": dict(zip(args.answers, answer_ids)),
            "yes_family_ids": yes_ids,
            "no_family_ids": no_ids,
            "uncertain_family_ids": unc_ids,
            "uncertain_family_multi_piece_forms": unc_multi,
            "uncertain_family_rule": (
                "first-position mass summed over the distinct ids of uncertain_family_ids; a "
                "multi-piece form contributes its first piece, so the mass is an upper bound "
                "that also covers other continuations of that piece; p_uncertain_continuation "
                "is P(second piece | first piece) at the second position when the greedy "
                "generation opens with the first piece of 'Uncertain', else null"),
            "generated_answer_rule": GENERATED_ANSWER_RULE,
        } if args.generate else None,
        "gaps": gaps,
        "verdict": verdict,
        "report_transform": args.report_transform,
        "transform": transform_summary(args.report_transform, transform_stats, n_skipped),
        "per_case": [
            {"case_id": p.case_id, "patient": groups[i], "answer": p.answer,
             "discordant_answer": p.discordant_answer,
             **{arm: preds[arm][i] for arm in args.arms},
             **{f"{arm}_logits": dict(zip(args.answers, logits[arm][i])) for arm in args.arms},
             **({f"{arm}_gen": gen[arm][i] for arm in args.arms} if args.generate else {}),
             **({"transform": transform_stats[i]} if transform_stats else {})}
            for i, p in enumerate(pairs)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
