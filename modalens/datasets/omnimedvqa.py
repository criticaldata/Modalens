"""OmniMedVQA ingest adapter.  Owner: @sebasmos.

OmniMedVQA (Hu et al., arXiv:2402.09181; HF ``foreverbeliever/OmniMedVQA``): a large medical
VQA benchmark drawn from 73 source datasets, ~118k images / ~128k QA items, spanning 12
imaging modalities. Its role here is external validity (GE-03 #39): does the commitment layer
generalize across imaging types, or is it a chest-X-ray artifact. ``Case.label`` therefore
carries the modality so per-modality breakdowns are possible.

Raw layout (the HF release, unzipped)::

    <raw_root>/Images/<source dataset>/<...>.png
    <raw_root>/QA_information/Open-access/<source dataset>.json
    <raw_root>/QA_information/Restricted-access/<source dataset>.json

Each QA item is a multiple-choice question::

    {"question_id": "Covid CT_0082", "question": "What anatomical area is shown?",
     "gt_answer": "Chest region.", "option_A": "...", ..., "option_D": "...",
     "image_path": "Images/Covid CT/.../x.png", "modality_type": "CT(Computed Tomography)",
     "dataset": "Covid CT", "question_type": "Anatomy Identification"}

Only the open-access split ships images; restricted-access items give a relative path into the
original dataset, so their images are usually absent here and those rows are skipped (logged).

Readout (GL-02 #49): the answer space is the option **letter** ``A/B/C/D`` (a single token, the
same closed framing MEDSYN's FDx uses); the raw option texts are multi-token and would break
``lens.answer_token_ids_for`` (the #131 lesson). ``Case.report`` is the question rendered with
its options in a fixed order so the letter is meaningful, ``Case.answer`` is the correct letter.

Pairing (parallel to VQA-RAD / SLAKE's cross-image pilot): a discordant swap holds the question
fixed and swaps in a *different image with a different correct answer*, so a grounded model's
answer should change. ``patient_id`` is a swap-group id (the question + its option set), not a
real patient. See :func:`build_pairs_for_omnimedvqa` and CONTRIBUTING.md §7.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..schema import Case, Pair, PairingReport
from .base import DatasetSpec, finalize

SOURCE_URL = "https://arxiv.org/abs/2402.09181"

SPEC = DatasetSpec(
    name="omnimedvqa",
    owner="sebasmos",
    raw_hint="HF foreverbeliever/OmniMedVQA (Images/ + QA_information/{Open,Restricted}-access/*.json)",
    answer_space=["A", "B", "C", "D"],  # MCQ letter (GL-02 #49); option texts are multi-token
    notes=(
        "External validity across imaging modalities (GE-03 #39). Case.label = modality_type for "
        "per-modality breakdowns; answer space is the MCQ letter; discordant swap is a same-question "
        "different-answer cross-image counterfactual (build_pairs_for_omnimedvqa)."
    ),
    # The convention every published OmniMedVQA number was produced under. The lane's drivers
    # render a system message and put the TEXT BEFORE THE IMAGE; caching under the default
    # (no system, image first) moved 269/427 predictions and the image-ignoring rate
    # 0.9227 -> 0.7494 (#391). Stated here so the caching path reproduces the lane instead of
    # quietly substituting the VQA-RAD/MIMIC convention.
    system_prompt=("You are answering a multiple-choice question about a medical image. "
                   "Reply with exactly one letter: A, B, C, or D."),
    modality_order="text_first",
    extra={
        "paper": SOURCE_URL,
        "hf": "foreverbeliever/OmniMedVQA",
        "note": "open-access split ships images; restricted-access rows skipped when the image is absent",
    },
)

_OPTION_KEYS = ("option_A", "option_B", "option_C", "option_D")
OPTION_KEYS = _OPTION_KEYS
_SWAP_SOURCE = "cross_image_counterfactual"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(" ?.").strip()


def normalize_option(text: str) -> str:
    """Public wrapper normalizing an OmniMedVQA option or answer string (#436)."""
    return _normalize(text)


def _swap_group(question: str, options: Sequence[str]) -> str:
    """Deterministic swap-group id: the normalized question plus its option set.

    Two items share a group only if they ask the same question over the same options, so a
    within-group swap keeps the question/options fixed and only the image (and its correct
    answer) changes -- the counterfactual VQA-RAD/SLAKE use.
    """
    key = _normalize(question) + "\0" + "|".join(sorted(_normalize(o) for o in options))
    return "omnimedvqa-q-" + hashlib.sha256(key.encode()).hexdigest()[:16]


def _render(question: str, options: Sequence[str]) -> str:
    lines = [str(question).strip()]
    for i, opt in enumerate(options):
        lines.append(f"{chr(ord('A') + i)}. {opt}")
    return "\n".join(lines)


def render_options(question: str, options: Sequence[str]) -> str:
    """Public wrapper rendering an OmniMedVQA multiple-choice prompt (#436)."""
    return _render(question, options)


def item_to_case(item: dict) -> Case | None:
    """Public wrapper converting a raw OmniMedVQA QA dict into a Case (#436)."""
    return _item_to_case(item)


def _item_to_case(item: dict) -> Case | None:
    """One QA item -> a Case, or None if it is unusable (bad options / answer not among them).

    Options are taken in a fixed sorted order so every item in a swap group assigns the same
    letters; the correct letter is ``gt_answer``'s position in that order.
    """
    present = [str(item[k]).strip() for k in _OPTION_KEYS if item.get(k) not in (None, "")]
    if len(present) < 2:
        return None
    options = sorted(present)
    gt = str(item.get("gt_answer", "")).strip()
    match = [i for i, opt in enumerate(options) if _normalize(opt) == _normalize(gt)]
    if len(match) != 1:  # gt missing, ambiguous, or not one of the options
        return None
    answer = chr(ord("A") + match[0])
    question = str(item["question"])
    return Case(
        case_id=str(item["question_id"]),
        patient_id=_swap_group(question, options),
        image_id="",  # filled by the caller once the image path is resolved
        report=_render(question, options),
        label=str(item.get("modality_type") or "") or None,
        answer=answer,
    )


def build_manifest(raw_root: str | Path, out_csv: str | Path, limit: int | None = None) -> Path:
    """Map OmniMedVQA's QA JSONs to the shared manifest.

    Reads every ``QA_information/{Open,Restricted}-access/*.json``, maps each multiple-choice
    item to a ``Case``, and keeps only rows whose image is actually present under ``raw_root``
    (restricted-access images are usually absent). ``limit`` caps the number of output cases.
    """
    root = Path(raw_root).expanduser()
    qa_dir = root / "QA_information"
    json_paths = sorted(qa_dir.glob("*/*.json"))
    if not json_paths:
        raise FileNotFoundError(
            f"no OmniMedVQA QA JSONs under {qa_dir}; expected QA_information/"
            "{Open-access,Restricted-access}/*.json (see SPEC.raw_hint)"
        )

    cases: list[Case] = []
    seen_ids: set[str] = set()
    n_unusable = n_missing_image = n_dup = 0

    for jp in json_paths:
        for item in json.loads(jp.read_text()):
            case = _item_to_case(item)
            if case is None:
                n_unusable += 1
                continue
            if case.case_id in seen_ids:
                n_dup += 1
                continue
            image_path = (root / str(item["image_path"])).resolve()
            if not image_path.is_file():
                n_missing_image += 1
                continue
            seen_ids.add(case.case_id)
            cases.append(replace(case, image_id=str(image_path)))
            if limit is not None and len(cases) >= limit:
                break
        if limit is not None and len(cases) >= limit:
            break

    if n_unusable or n_missing_image or n_dup:
        print(
            f"omnimedvqa: skipped {n_unusable} items with <2 options or no matching gt_answer, "
            f"{n_missing_image} with no image on disk (restricted-access split), "
            f"{n_dup} duplicate question_ids"
        )
    return finalize(cases, out_csv)


def build_pairs_for_omnimedvqa(
    cases: Sequence[Case],
    seed: int = 0,
    allow_random_fallback: bool = False,
) -> tuple[list[Pair], PairingReport]:
    """Cross-image, same-question counterfactual pairs (OmniMedVQA policy, #15/#39).

    Within a swap group (same question + options, so the same letters), the discordant image is
    one whose correct ``answer`` letter differs -- a genuine counterfactual, since the question
    is unchanged but the right answer is not. A case with no different-answer partner in its
    group is skipped (a random cross-question swap is not a counterfactual), unless
    ``allow_random_fallback`` is set. ``label`` (modality) is untouched so the per-modality
    external-validity breakdown still works.
    """
    rng = np.random.default_rng(seed)
    report = PairingReport(n_cases=len(cases))

    by_group: dict[str, list[Case]] = defaultdict(list)
    for c in cases:
        by_group[c.patient_id].append(c)
    all_image_ids = [c.image_id for c in cases]

    pairs: list[Pair] = []
    for c in cases:
        counterfactual = [
            o for o in by_group[c.patient_id] if o.answer != c.answer and o.image_id != c.image_id
        ]
        if counterfactual:
            swap_id = counterfactual[int(rng.integers(len(counterfactual)))].image_id
            source = _SWAP_SOURCE
        elif allow_random_fallback:
            others = [iid for iid in all_image_ids if iid != c.image_id]
            if not others:
                swap_id, source = None, "none"
            else:
                swap_id, source = others[int(rng.integers(len(others)))], "random"
        else:
            swap_id, source = None, "none"

        if swap_id is None:
            report.n_skipped += 1
            report.skipped_case_ids.append(c.case_id)
            continue
        pairs.append(
            Pair(
                case_id=c.case_id,
                report=c.report,
                concordant_image_id=c.image_id,
                discordant_image_id=swap_id,
                swap_source=source,
                label=c.label,
                question=c.question,
                answer=c.answer,
            )
        )
        report.n_paired += 1
        if source == _SWAP_SOURCE:
            report.n_different_label += 1  # closest existing bucket: a matched, different-answer swap
        else:
            report.n_random += 1

    return pairs, report
