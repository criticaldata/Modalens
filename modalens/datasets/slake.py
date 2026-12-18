"""SLAKE ingest adapter. Owner: @maximinl.

SLAKE (Liu et al., ISBI 2021) is a bilingual medical VQA set with per-image organ/disease
region annotations. Hugging Face release: ``BoKelvin/SLAKE`` (CC-BY-4.0).

This adapter builds an English-only, image-decisive yes/no pilot parallel to VQA-RAD:

* ``q_lang == "en"`` and closed questions whose normalized answer is exactly yes/no;
* the same normalized question occurs on distinct images with both answers;
* one deterministic yes/no image pair is retained per question; and
* each source image is used in at most one pair.

``Case.patient_id`` is a deterministic *swap-group id* from the normalized question, not a
real patient id. Cross-image yes/no pairing is the default ingest path. For the in-case
region-mask manipulation (issue #121), use ``build_region_mask_pairs``: same image and
question, discordant image has the annotated organ blacked out.

Expected raw layout (HF clone with ``imgs.zip`` extracted)::

    <raw_root>/train.json
    <raw_root>/validation.json   # optional
    <raw_root>/test.json         # optional
    <raw_root>/mask.txt          # optional; pixel-id -> organ name for mask.png
    <raw_root>/imgs/<img_name>   # e.g. imgs/xmlab1/source.jpg (+ mask.png, detection.json)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from ..schema import Case, Pair
from .base import DatasetSpec, finalize

SOURCE_URL = "https://huggingface.co/datasets/BoKelvin/SLAKE"
LICENSE = "CC-BY-4.0"
_SPLIT_FILES = ("train.json", "validation.json", "test.json")
_IMAGE_DIR_NAME = "imgs"
_CONTAIN_RE = re.compile(r"does the picture contain ([a-z ]+)", re.IGNORECASE)
# Map question organ phrase -> SLAKE detection / mask.txt labels to union when masking.
# Bilateral organs (lung, kidney) and multi-region brain labels are all applied together
# (#132); do not stop at the first hit.
_ORGAN_LABELS: dict[str, tuple[str, ...]] = {
    "liver": ("Liver", "Liver Cancer"),
    "lung": ("Left Lung", "Right Lung", "Lung Cancer"),
    "spleen": ("Spleen",),
    "kidney": ("Left Kidney", "Right Kidney", "Kidney Cancer"),
    "heart": ("Heart",),
    "brain": ("Brain Stem", "Brain Edema", "Brain Non-enhancing Tumor", "Brain Enhancing Tumor"),
    "brian": ("Brain Stem", "Brain Edema", "Brain Non-enhancing Tumor", "Brain Enhancing Tumor"),
    "spinal cord": ("Spinal Cord",),
    "colon": ("Colon",),
    "stomach": ("Stomach",),
    "bladder": ("Bladder",),
}

SPEC = DatasetSpec(
    name="slake",
    owner="maximinl",
    raw_hint=f"Hugging Face {SOURCE_URL} (extract imgs.zip beside the JSON splits)",
    answer_space=["yes", "no"],
    notes=(
        "English-only image-decisive binary pilot via cross-image yes/no pairs; "
        "build_region_mask_pairs adds the in-case organ-mask manipulation (#121)."
    ),
    extra={
        "license": LICENSE,
        "source_url": SOURCE_URL,
        "language": "en",
        "image_decisive_only": True,
        "split_unit": "patient_id (question-level swap group); never split a group",
        "region_mask": "build_region_mask_pairs -> Pair.swap_source=region_mask",
    },
)


def build_manifest(raw_root: str | Path, out_csv: str | Path, limit: int | None = None) -> Path:
    """Build the English image-decisive yes/no counterfactual manifest.

    ``limit`` counts output cases (complete pairs); odd values round down.
    """
    root = Path(raw_root).expanduser()
    rows = _load_rows(root)
    image_root = _resolve_image_root(root)
    pairs = _select_counterfactual_pairs(rows, image_root)

    if limit is not None:
        if limit < 2:
            raise ValueError("SLAKE limit must be >=2 because one smoke pair needs two images")
        pairs = pairs[: limit // 2]
    if not pairs:
        raise ValueError(
            "no image-decisive SLAKE English yes/no pairs found; provide the HF JSON splits "
            "and extracted imgs/ matching img_name paths"
        )

    cases: list[Case] = []
    for question, yes_row, no_row in pairs:
        swap_group = "slake-question-" + hashlib.sha256(question.encode()).hexdigest()[:16]
        for row in (yes_row, no_row):
            answer = _normalize_answer(row["answer"])
            image_path = (image_root / str(row["img_name"])).resolve()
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


def build_region_mask_pairs(
    raw_root: str | Path,
    masked_dir: str | Path,
    limit: int | None = None,
) -> list[Pair]:
    """Build in-case organ-mask pairs for English ``contain <organ>?`` yes-answers.

    Concordant = original ``source.jpg``. Discordant = the same image with the annotated
    organ region blacked out (segmentation mask when ``mask.png`` + ``mask.txt`` resolve
    the organ; otherwise the ``detection.json`` bounding box). ``Pair.swap_source`` is
    ``\"region_mask\"``.

    Requires Pillow (``modalens[models]``).
    """
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "build_region_mask_pairs requires Pillow; install modalens[models]"
        ) from exc

    root = Path(raw_root).expanduser()
    image_root = _resolve_image_root(root)
    mask_ids = _load_mask_ids(root)
    out_dir = Path(masked_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[Pair] = []
    used_images: set[str] = set()
    for row in sorted(_load_rows(root), key=_row_sort_key):
        if str(row.get("q_lang", "")).strip().lower() != "en":
            continue
        if str(row.get("answer_type", "")).strip().upper() != "CLOSED":
            continue
        if _normalize_answer(row["answer"]) != "yes":
            continue
        organ = _organ_from_question(row["question"])
        if organ is None:
            continue
        image_name = str(row["img_name"]).strip()
        if not image_name or image_name in used_images:
            continue
        source = image_root / image_name
        if not source.is_file():
            continue
        labels = _ORGAN_LABELS[organ]
        masked = _write_masked_image(
            source=source,
            out_path=out_dir / f"{Path(image_name).parent.name}__{organ.replace(' ', '_')}.jpg",
            organ_labels=labels,
            mask_ids=mask_ids,
            image_cls=Image,
        )
        if masked is None:
            continue
        question = _normalize_question(row["question"])
        case_id = _case_id(row, question, "yes")
        pairs.append(
            Pair(
                case_id=case_id,
                report=str(row["question"]).strip(),
                concordant_image_id=str(source.resolve()),
                discordant_image_id=str(masked.resolve()),
                swap_source="region_mask",
                label="yes",
            )
        )
        used_images.add(image_name)
        if limit is not None and len(pairs) >= limit:
            break

    if not pairs:
        raise ValueError(
            "no SLAKE region-mask pairs found; need English CLOSED yes 'contain <organ>' "
            "questions with matching detection.json / mask.png annotations"
        )
    return pairs


def _write_masked_image(
    source: Path,
    out_path: Path,
    organ_labels: tuple[str, ...],
    mask_ids: dict[str, int],
    image_cls: type,
) -> Path | None:
    """Black out every matching organ region; return path or None if none matched.

    For bilateral / multi-label organs (lung, kidney, brain), union all matching
    ``mask.txt`` pixel ids or ``detection.json`` boxes rather than stopping at the
    first hit (#132).
    """
    import numpy as np

    image = image_cls.open(source).convert("RGB")
    arr = np.asarray(image).copy()
    applied = False

    mask_path = source.parent / "mask.png"
    if mask_path.is_file():
        mask = np.asarray(image_cls.open(mask_path))
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        for label in organ_labels:
            pixel_id = mask_ids.get(label)
            if pixel_id is None:
                continue
            hit = mask == pixel_id
            if hit.any():
                arr[hit] = 0
                applied = True

    if not applied:
        detection_path = source.parent / "detection.json"
        if not detection_path.is_file():
            return None
        detections = json.loads(detection_path.read_text())
        if not isinstance(detections, list):
            return None
        for entry in detections:
            if not isinstance(entry, dict):
                continue
            for label in organ_labels:
                box = entry.get(label)
                if box is None or len(box) != 4:
                    continue
                x, y, w, h = (round(float(v)) for v in box)
                x0, y0 = max(x, 0), max(y, 0)
                x1, y1 = min(x + w, arr.shape[1]), min(y + h, arr.shape[0])
                if x1 <= x0 or y1 <= y0:
                    continue
                arr[y0:y1, x0:x1] = 0
                applied = True

    if not applied:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image_cls.fromarray(arr).save(out_path, format="JPEG", quality=95)
    return out_path


def _organ_from_question(question: object) -> str | None:
    match = _CONTAIN_RE.search(_normalize_question(question))
    if not match:
        return None
    organ = match.group(1).strip()
    return organ if organ in _ORGAN_LABELS else None


def _load_mask_ids(root: Path) -> dict[str, int]:
    """Parse ``mask.txt`` lines like ``70:Liver`` into label -> pixel id."""
    base = root.parent if root.is_file() else root
    path = base / "mask.txt"
    if not path.is_file():
        return {}
    mapping: dict[str, int] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        left, right = line.split(":", 1)
        try:
            mapping[right.strip()] = int(left.strip())
        except ValueError:
            continue
    return mapping


def _load_rows(root: Path) -> list[dict]:
    if root.is_file():
        paths = [root]
        base = root.parent
    else:
        base = root
        paths = [base / name for name in _SPLIT_FILES if (base / name).is_file()]
    if not paths:
        raise FileNotFoundError(
            f"SLAKE JSON splits not found under {base}. Expected one of {_SPLIT_FILES} "
            f"(download from {SOURCE_URL})."
        )

    rows: list[dict] = []
    for path in paths:
        data = json.loads(path.read_text())
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            raise ValueError(f"{path}: expected a JSON list of SLAKE records")
        required = {"qid", "img_name", "question", "answer", "answer_type", "q_lang"}
        for index, row in enumerate(data):
            missing = sorted(required - row.keys())
            if missing:
                raise ValueError(f"{path}: row {index} missing required fields {missing}")
        rows.extend(data)
    return rows


def _resolve_image_root(root: Path) -> Path:
    base = root.parent if root.is_file() else root
    image_root = base / _IMAGE_DIR_NAME
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"SLAKE image folder not found: {image_root}. Extract imgs.zip from {SOURCE_URL} "
            f"so paths like imgs/xmlab1/source.jpg resolve."
        )
    return image_root


def _select_counterfactual_pairs(
    rows: list[dict],
    image_root: Path,
) -> list[tuple[str, dict, dict]]:
    """Return deterministic ``(question, yes_row, no_row)`` pairs with unique images."""
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    seen_rows: set[tuple[str, str, str]] = set()
    for row in rows:
        if str(row.get("q_lang", "")).strip().lower() != "en":
            continue
        answer = _normalize_answer(row["answer"])
        if str(row["answer_type"]).strip().upper() != "CLOSED" or answer not in {"yes", "no"}:
            continue
        question = _normalize_question(row["question"])
        image_name = str(row["img_name"]).strip()
        if not question or not image_name or not (image_root / image_name).is_file():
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
                if str(yes_row["img_name"]) != str(no_row["img_name"])
                and str(yes_row["img_name"]) not in used_images
                and str(no_row["img_name"]) not in used_images
            ),
            None,
        )
        if choice is None:
            continue
        yes_row, no_row = choice
        used_images.update((str(yes_row["img_name"]), str(no_row["img_name"])))
        selected.append((question, yes_row, no_row))
    return selected


def _normalize_question(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return text.rstrip(" ?").strip()


def _normalize_answer(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _row_sort_key(row: dict) -> tuple[str, str]:
    return str(row["img_name"]), str(row["qid"])


def _case_id(row: dict, question: str, answer: str) -> str:
    raw_qid = str(row["qid"]).strip()
    digest = hashlib.sha256(
        f"{raw_qid}\0{row['img_name']}\0{question}\0{answer}".encode()
    ).hexdigest()[:12]
    return f"slake-{raw_qid}-{digest}"
