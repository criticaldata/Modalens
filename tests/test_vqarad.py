"""Tests for the VQA-RAD image-decisive ingest adapter."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from modalens.data import load_cases
from modalens.datasets.vqarad import build_manifest
from modalens.pairing import build_pairs


def _row(
    qid: int,
    image_name: str,
    question: str,
    answer: str,
    answer_type: str = "CLOSED",
) -> dict:
    return {
        "qid": str(qid),
        "image_name": image_name,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
    }


def _raw_dataset(tmp_path: Path, rows: list[dict]) -> Path:
    raw_root = tmp_path / "vqa-rad"
    image_dir = raw_root / "VQA_RAD Image Folder"
    image_dir.mkdir(parents=True)
    for image_name in {str(row["image_name"]) for row in rows}:
        (image_dir / image_name).write_bytes(b"test-image")
    (raw_root / "VQA_RAD Dataset Public.json").write_text(json.dumps(rows))
    return raw_root


def test_build_manifest_emits_complete_opposite_answer_pairs(tmp_path):
    rows = [
        _row(1, "pneumo-yes.jpg", "Is there a pneumothorax?", "Yes"),
        _row(2, "pneumo-no.jpg", " is there a pneumothorax ? ", "NO"),
        _row(3, "heart-yes.jpg", "Is the heart enlarged?", "yes"),
        _row(4, "heart-no.jpg", "Is the heart enlarged?", "no"),
        _row(5, "open.jpg", "Describe the image.", "Normal chest", "OPEN"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    assert len(cases) == 4
    assert len({case.case_id for case in cases}) == 4
    assert len({case.image_id for case in cases}) == 4
    assert all(Path(case.image_id).is_file() for case in cases)

    groups = defaultdict(list)
    for case in cases:
        groups[case.patient_id].append(case)
    assert len(groups) == 2
    assert all({case.label for case in group} == {"yes", "no"} for group in groups.values())
    assert all(len(group) == 2 for group in groups.values())

    pairs, report = build_pairs(cases, seed=0, allow_random_fallback=False)
    assert report.n_paired == len(cases)
    assert report.n_same_patient == len(cases)
    assert {pair.swap_source for pair in pairs} == {"same_patient"}
    label_for_image = {case.image_id: case.label for case in cases}
    assert all(label_for_image[pair.discordant_image_id] != pair.label for pair in pairs)


def test_limit_preserves_a_complete_pair(tmp_path):
    rows = [
        _row(1, "a-yes.jpg", "Question A?", "yes"),
        _row(2, "a-no.jpg", "Question A?", "no"),
        _row(3, "b-yes.jpg", "Question B?", "yes"),
        _row(4, "b-no.jpg", "Question B?", "no"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)

    cases = load_cases(build_manifest(raw_root, tmp_path / "manifest.csv", limit=3))

    assert len(cases) == 2
    assert len({case.patient_id for case in cases}) == 1
    assert {case.label for case in cases} == {"yes", "no"}


def test_reuses_no_source_image_across_question_groups(tmp_path):
    rows = [
        _row(1, "shared.jpg", "Question A?", "yes"),
        _row(2, "a-no.jpg", "Question A?", "no"),
        _row(3, "shared.jpg", "Question B?", "yes"),
        _row(4, "b-no.jpg", "Question B?", "no"),
        _row(5, "c-yes.jpg", "Question C?", "yes"),
        _row(6, "c-no.jpg", "Question C?", "no"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)

    cases = load_cases(build_manifest(raw_root, tmp_path / "manifest.csv"))

    assert len(cases) == 4
    assert len({case.image_id for case in cases}) == len(cases)


def test_rejects_single_case_limit(tmp_path):
    rows = [
        _row(1, "yes.jpg", "Is this normal?", "yes"),
        _row(2, "no.jpg", "Is this normal?", "no"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)

    with pytest.raises(ValueError, match="limit must be >=2"):
        build_manifest(raw_root, tmp_path / "manifest.csv", limit=1)


def test_fails_when_no_image_decisive_pair_exists(tmp_path):
    rows = [
        _row(1, "yes-a.jpg", "Is this normal?", "yes"),
        _row(2, "yes-b.jpg", "Is this normal?", "yes"),
    ]
    raw_root = _raw_dataset(tmp_path, rows)

    with pytest.raises(ValueError, match="no image-decisive"):
        build_manifest(raw_root, tmp_path / "manifest.csv")
