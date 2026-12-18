"""CPU-only tests for the leakage-clean ProbMed #311 cohort preparation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_probmed_frozen_cohort import prepare
from split_probmed_frozen_cohort import split_manifest


def row(index: int, image: str, qa_type: str, question: str, answer: str, image_group: int) -> dict:
    return {
        "id": image_group,
        "image": image,
        "image_type": "ct",
        "qa_type": qa_type,
        "question": question,
        "answer": answer,
        "index": index,
    }


def test_prepare_excludes_abnormality_and_cached_image_groups(tmp_path: Path):
    dataset = tmp_path / "release" / "test"
    (dataset / "probmed").mkdir(parents=True)
    for name in ("cached.png", "fresh.png", "fresh2.png"):
        (dataset / "probmed" / name).write_bytes(b"png")
    raw = [
        row(0, "probmed/cached.png", "modality_gt", "Is this CT?", "yes", 1),
        row(1, "probmed/cached.png", "modality_hallu", "Is this MRI?", "no", 1),
        row(2, "probmed/fresh.png", "entity_gt_0", "Is there a mass?", "yes", 2),
        row(3, "probmed/fresh.png", "entity_hallu_0", "Is there a fracture?", "no", 2),
        row(4, "probmed/fresh.png", "abnormality", "Is anything abnormal?", "yes", 2),
        row(5, "probmed/one-sided.png", "entity_hallu", "Is there a fracture?", "no", 3),
        # The same raw id may name a distinct image in the release.  These
        # rows must form a second independent image-field pair.
        row(6, "probmed/fresh2.png", "modality_gt", "Is this CT?", "yes", 2),
        row(7, "probmed/fresh2.png", "modality_hallu", "Is this MRI?", "no", 2),
    ]
    raw_path = dataset / "test.json"
    raw_path.write_text(json.dumps(raw))
    cached = tmp_path / "cached.npz"
    np.savez(cached, case_ids=np.asarray(["1::modality_gt#0"]))
    cached_object = tmp_path / "cached-object.npz"
    np.savez(cached_object, case_ids=np.asarray(["1::modality_hallu#1"], dtype=object))
    manifest = tmp_path / "cohort.csv"
    summary_path = tmp_path / "cohort.json"

    summary = prepare(raw_path, dataset, [cached, cached_object], manifest, summary_path)
    assert summary["selection"]["raw_paired_group_key_count"] == 3
    assert summary["selection"]["selected_group_key_count"] == 2
    assert summary["source"]["unpaired_family_row_count"] == 1
    assert summary["selection"]["unpaired_group_key_count"] == 1
    assert summary["selection"]["unpaired_row_count"] == 1
    assert summary["selection"]["selected_image_group_count"] == 2
    text = manifest.read_text()
    assert "entity_gt_0" in text and "entity_hallu_0" in text
    assert "1::modality_gt" not in text
    assert "2::modality_gt" in text
    assert ",probmed/fresh.png," in text and ",probmed/fresh2.png," in text
    assert "abnormality" not in text


def test_split_keeps_pair_together_and_is_deterministic(tmp_path: Path):
    manifest = tmp_path / "cohort.csv"
    manifest.write_text(
        "case_id,patient_id,image_id,report,label,question,answer\n"
        "2::entity_gt_0#0,2,/x,yes,entity|gt|2::entity::0,yes,yes\n"
        "2::entity_hallu_0#1,2,/x,no,entity|adversarial|2::entity::0,no,no\n"
        "1::modality_gt#2,1,/y,yes,modality|gt|1::modality,yes,yes\n"
        "1::modality_hallu#3,1,/y,no,modality|adversarial|1::modality,no,no\n"
    )
    out = tmp_path / "slices"
    summary = split_manifest(manifest, out, n_slices=2)
    assert summary["n_group_keys"] == 2
    slice_text = [(out / item["manifest"]).read_text() for item in summary["slices"]]
    assert all(text.count("\n") in (1, 3) for text in slice_text)
    # A pair's two rows must occur in one slice, never one row in each.
    assert sum("1::modality_gt" in text for text in slice_text) == 1
    assert sum("1::modality_hallu" in text for text in slice_text) == 1
    assert sum("2::entity_gt" in text for text in slice_text) == 1
    assert sum("2::entity_hallu" in text for text in slice_text) == 1
