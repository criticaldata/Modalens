"""VQA-RAD ingest adapter. Owner: @maximinl.

The canonical release is Lau et al. (2018), archived at https://osf.io/89kps/
under CC0-1.0. It contains open and closed questions, but a random image swap does not
necessarily change the correct answer to an arbitrary question. This adapter therefore
builds a conservative, image-decisive pilot subset:

* closed questions whose normalized answer is exactly yes/no;
* the same normalized question occurs on distinct images with both answers;
* one deterministic yes/no image pair is retained per question; and
* each source image is used in at most one pair, preventing image leakage.

``Case.patient_id`` is a deterministic *swap-group id* derived from the normalized question,
not a real patient identifier (VQA-RAD does not publish patient ids). Each group contains
exactly two cases with opposite labels, so ``build_pairs(..., allow_random_fallback=False)``
must choose the other image while preserving the same question.

Expected raw layout (the original OSF archive)::

    <raw_root>/VQA_RAD Dataset Public.json
    <raw_root>/VQA_RAD Image Folder/<image_name>.jpg

The JSON file itself may also be passed as ``raw_root`` when the image folder is beside it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from ..schema import Case
from .base import DatasetSpec, finalize

SOURCE_URL = "https://doi.org/10.17605/OSF.IO/89KPS"
LICENSE = "CC0-1.0"
_JSON_NAME = "VQA_RAD Dataset Public.json"
JSON_NAME = _JSON_NAME
_IMAGE_DIR_NAME = "VQA_RAD Image Folder"

SPEC = DatasetSpec(
    name="vqa-rad",
    owner="maximinl",
    raw_hint=f"Canonical OSF release: {SOURCE_URL}",
    answer_space=["yes", "no"],
    notes=(
        "Image-decisive binary pilot: one unique-image yes/no counterfactual pair per "
        "normalized question. patient_id is a swap-group id, not a patient identifier."
    ),
    extra={
        "license": LICENSE,
        "source_url": SOURCE_URL,
        "image_decisive_only": True,
        "split_unit": "patient_id (question-level swap group); never split a group",
    },
)


def build_manifest(raw_root: str | Path, out_csv: str | Path, limit: int | None = None) -> Path:
    """Build the leakage-resistant binary counterfactual manifest.

    ``limit`` counts output cases, not raw QA rows. Because cases are emitted in complete
    yes/no pairs, it must be at least two; an odd value is rounded down to the preceding
    complete pair.
    """
    metadata_path, image_dir = _resolve_layout(raw_root)
    rows = _load_rows(metadata_path)
    pairs = _select_counterfactual_pairs(rows, image_dir)

    if limit is not None:
        if limit < 2:
            raise ValueError("VQA-RAD limit must be >=2 because one smoke pair needs two images")
        pairs = pairs[: limit // 2]
    if not pairs:
        raise ValueError(
            "no image-decisive VQA-RAD yes/no pairs found; provide the canonical JSON and "
            "at least two available images for the same normalized question with opposite answers"
        )

    cases: list[Case] = []
    for question, yes_row, no_row in pairs:
        swap_group = "vqarad-question-" + hashlib.sha256(question.encode()).hexdigest()[:16]
        for row in (yes_row, no_row):
            answer = _normalize_answer(row["answer"])
            image_path = (image_dir / str(row["image_name"])).resolve()
            cases.append(
                Case(
                    case_id=_case_id(row, question, answer),
                    patient_id=swap_group,
                    image_id=str(image_path),
                    report=str(row["question"]).strip(),
                    label=answer,
                )
            )
    return finalize(cases, out_csv)


def _resolve_layout(raw_root: str | Path) -> tuple[Path, Path]:
    root = Path(raw_root).expanduser()
    if root.is_file():
        metadata_path = root
        base = root.parent
    else:
        metadata_path = root / _JSON_NAME
        base = root
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"VQA-RAD metadata not found: {metadata_path}. Download the canonical JSON from "
            f"{SOURCE_URL}."
        )
    image_dir = base / _IMAGE_DIR_NAME
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"VQA-RAD image folder not found: {image_dir}. Expected the original OSF layout."
        )
    return metadata_path, image_dir


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise ValueError(f"{path}: expected a JSON list of VQA-RAD records")
    required = {"qid", "image_name", "question", "answer", "answer_type"}
    for index, row in enumerate(data):
        missing = sorted(required - row.keys())
        if missing:
            raise ValueError(f"{path}: row {index} missing required fields {missing}")
    return data


def _select_counterfactual_pairs(
    rows: list[dict],
    image_dir: Path,
) -> list[tuple[str, dict, dict]]:
    """Return deterministic ``(question, yes_row, no_row)`` pairs with unique images."""
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    seen_rows: set[tuple[str, str, str]] = set()
    for row in rows:
        answer = _normalize_answer(row["answer"])
        if str(row["answer_type"]).strip().upper() != "CLOSED" or answer not in {"yes", "no"}:
            continue
        question = _normalize_question(row["question"])
        image_name = str(row["image_name"]).strip()
        if not question or not image_name or not (image_dir / image_name).is_file():
            continue
        dedupe_key = (question, image_name, answer)
        if dedupe_key in seen_rows:
            continue
        seen_rows.add(dedupe_key)
        grouped[question][answer].append(row)

    used_images: set[str] = set()
    selected: list[tuple[str, dict, dict]] = []
    for question in sorted(grouped):
        yes_rows = sorted(grouped[question]["yes"], key=_row_sort_key)
        no_rows = sorted(grouped[question]["no"], key=_row_sort_key)
        choice = next(
            (
                (yes_row, no_row)
                for yes_row in yes_rows
                for no_row in no_rows
                if str(yes_row["image_name"]) != str(no_row["image_name"])
                and str(yes_row["image_name"]) not in used_images
                and str(no_row["image_name"]) not in used_images
            ),
            None,
        )
        if choice is None:
            continue
        yes_row, no_row = choice
        used_images.update((str(yes_row["image_name"]), str(no_row["image_name"])))
        selected.append((question, yes_row, no_row))
    return selected


def _normalize_question(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return text.rstrip(" ?").strip()


def _normalize_answer(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _row_sort_key(row: dict) -> tuple[str, str]:
    return str(row["image_name"]), str(row["qid"])


def _case_id(row: dict, question: str, answer: str) -> str:
    raw_qid = str(row["qid"]).strip()
    digest = hashlib.sha256(
        f"{raw_qid}\0{row['image_name']}\0{question}\0{answer}".encode()
    ).hexdigest()[:12]
    return f"vqarad-{raw_qid}-{digest}"


def select_relaxed_pairs(rows: list[dict], image_dir: Path) -> list[tuple]:
    """The #338 relaxation: one pair per normalized question, images may serve several questions.

    ``_select_counterfactual_pairs`` additionally spends each image at most once in the whole
    pool, which throws away every other question that image could answer. Dropping that second
    constraint is the VQA-RAD analogue of MIMIC #162's all-14-findings-per-study, and takes the
    pool from 52 to 64 cases -- see ``image_sharing_components`` for the grouping it costs.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        answer = _normalize_answer(row["answer"])
        if str(row["answer_type"]).strip().upper() != "CLOSED" or answer not in {"yes", "no"}:
            continue
        image = str(row["image_name"]).strip()
        question = _normalize_question(row["question"])
        if not question or not image or not (image_dir / image).is_file():
            continue
        key = (question, image, answer)
        if key in seen:
            continue
        seen.add(key)
        grouped[question][answer].append(row)

    out = []
    for question in sorted(grouped):
        yes_rows = sorted(grouped[question]["yes"], key=_row_sort_key)
        no_rows = sorted(grouped[question]["no"], key=_row_sort_key)
        choice = next(((y, n) for y in yes_rows for n in no_rows
                       if str(y["image_name"]) != str(n["image_name"])), None)
        if choice:
            out.append((question, choice[0], choice[1]))
    return out


def image_sharing_components(pairs: list[tuple]) -> list[int]:
    """Union-find over pairs joined by a shared image; component ids, one per pair.

    Under the relaxed rule an image can sit in two different question groups, so splitting those
    groups across CV folds would still train and test on the same picture (the #120 hazard). The
    honest split unit is therefore the connected component, not the question swap group.
    """
    parent: dict[int, int] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_image = defaultdict(list)
    for i, (_, yes_row, no_row) in enumerate(pairs):
        find(i)
        for row in (yes_row, no_row):
            by_image[str(row["image_name"])].append(i)
    for members in by_image.values():
        for j in members[1:]:
            ra, rb = find(members[0]), find(j)
            if ra != rb:
                parent[ra] = rb
    return [find(i) for i in range(len(pairs))]
