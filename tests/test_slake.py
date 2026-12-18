"""Tests for the SLAKE English image-decisive ingest adapter."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from modalens.data import load_cases
from modalens.datasets.slake import build_manifest
from modalens.pairing import build_pairs


def _row(
    qid: int,
    img_name: str,
    question: str,
    answer: str,
    *,
    q_lang: str = "en",
    answer_type: str = "CLOSED",
) -> dict:
    return {
        "qid": qid,
        "img_id": qid,
        "img_name": img_name,
        "question": question,
        "answer": answer,
        "q_lang": q_lang,
        "answer_type": answer_type,
        "base_type": "vqa",
        "content_type": "Organ",
    }


def _raw_dataset(tmp_path: Path, rows: list[dict]) -> Path:
    raw_root = tmp_path / "slake"
    image_dir = raw_root / "imgs"
    for image_name in {str(row["img_name"]) for row in rows}:
        path = image_dir / image_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test-image")
    (raw_root / "train.json").write_text(json.dumps(rows))
    return raw_root


def test_build_manifest_english_yes_no_pairs_only(tmp_path):
    rows = [
        _row(1, "xmlab1/source.jpg", "Does the picture contain liver?", "Yes"),
        _row(2, "xmlab2/source.jpg", " does the picture contain liver ? ", "NO"),
        _row(3, "xmlab3/source.jpg", "Does the picture contain spleen?", "yes"),
        _row(4, "xmlab4/source.jpg", "Does the picture contain spleen?", "no"),
        _row(5, "xmlab5/source.jpg", "Does the picture contain liver?", "Yes", q_lang="zh"),
        _row(6, "xmlab6/source.jpg", "What modality?", "MRI", answer_type="OPEN"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    assert len(cases) == 4
    assert all(case.label in {"yes", "no"} for case in cases)
    assert len({case.image_id for case in cases}) == 4
    assert all(Path(case.image_id).is_file() for case in cases)

    groups = defaultdict(list)
    for case in cases:
        groups[case.patient_id].append(case)
    assert len(groups) == 2
    assert all({case.label for case in group} == {"yes", "no"} for group in groups.values())

    pairs, report = build_pairs(cases, seed=0, allow_random_fallback=False)
    assert report.n_paired == len(cases)
    assert report.n_same_patient == len(cases)
    assert {pair.swap_source for pair in pairs} == {"same_patient"}


def test_limit_preserves_complete_pair(tmp_path):
    rows = [
        _row(1, "a/source.jpg", "Question A?", "yes"),
        _row(2, "b/source.jpg", "Question A?", "no"),
        _row(3, "c/source.jpg", "Question B?", "yes"),
        _row(4, "d/source.jpg", "Question B?", "no"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)
    cases = load_cases(build_manifest(raw_root, tmp_path / "m.csv", limit=2))
    assert len(cases) == 2
    assert {c.label for c in cases} == {"yes", "no"}


def test_requires_images_and_json(tmp_path):
    raw_root = tmp_path / "empty"
    raw_root.mkdir()
    with pytest.raises(FileNotFoundError, match="JSON splits"):
        build_manifest(raw_root, tmp_path / "m.csv")

    (raw_root / "train.json").write_text("[]")
    with pytest.raises(FileNotFoundError, match="image folder"):
        build_manifest(raw_root, tmp_path / "m.csv")
