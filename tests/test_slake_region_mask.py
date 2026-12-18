"""Tests for SLAKE in-case region-mask pairs (#121)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pil = pytest.importorskip("PIL")
from PIL import Image

from modalens.datasets.slake import build_region_mask_pairs


def _write_case(raw: Path, *, img_id: str, organ: str, pixel_id: int, box: list[float]) -> None:
    img_dir = raw / "imgs" / img_id
    img_dir.mkdir(parents=True)
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    Image.fromarray(rgb).save(img_dir / "source.jpg")
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 10:30] = pixel_id
    Image.fromarray(mask, mode="L").save(img_dir / "mask.png")
    (img_dir / "detection.json").write_text(json.dumps([{organ: box}]))
    (raw / "mask.txt").write_text(f"{pixel_id}:{organ}\n")
    (raw / "train.json").write_text(
        json.dumps(
            [
                {
                    "qid": 1,
                    "img_id": 1,
                    "img_name": f"{img_id}/source.jpg",
                    "question": f"Does the picture contain {organ.lower()}?",
                    "answer": "Yes",
                    "q_lang": "en",
                    "answer_type": "CLOSED",
                    "base_type": "vqa",
                    "content_type": "Organ",
                },
                {
                    "qid": 2,
                    "img_id": 1,
                    "img_name": f"{img_id}/source.jpg",
                    "question": "What modality?",
                    "answer": "MRI",
                    "q_lang": "en",
                    "answer_type": "OPEN",
                    "base_type": "vqa",
                    "content_type": "Modality",
                },
            ]
        )
    )


def test_region_mask_pair_blacks_out_organ(tmp_path: Path):
    raw = tmp_path / "slake"
    _write_case(raw, img_id="xmlab1", organ="Liver", pixel_id=70, box=[10, 10, 20, 20])
    pairs = build_region_mask_pairs(raw, tmp_path / "masked", limit=1)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.swap_source == "region_mask"
    assert pair.label == "yes"
    assert Path(pair.concordant_image_id).is_file()
    assert Path(pair.discordant_image_id).is_file()
    assert pair.discordant_image_id != pair.concordant_image_id

    original = np.asarray(Image.open(pair.concordant_image_id))
    masked = np.asarray(Image.open(pair.discordant_image_id))
    assert original.shape == masked.shape
    assert not np.array_equal(original, masked)
    # organ patch should be near-black after JPEG
    assert masked[15:25, 15:25].mean() < 40


def test_region_mask_falls_back_to_bbox_without_mask_txt(tmp_path: Path):
    raw = tmp_path / "slake"
    _write_case(raw, img_id="xmlab2", organ="Spleen", pixel_id=230, box=[40, 40, 15, 15])
    (raw / "mask.txt").unlink()
    (raw / "imgs" / "xmlab2" / "mask.png").unlink()
    pairs = build_region_mask_pairs(raw, tmp_path / "masked")
    assert len(pairs) == 1
    masked = np.asarray(Image.open(pairs[0].discordant_image_id))
    assert masked[40:55, 40:55].mean() < 40


def test_bilateral_lung_masks_both_sides(tmp_path: Path):
    """#132: 'contain lung?' must black out left and right, not stop at Left Lung."""
    raw = tmp_path / "slake"
    img_dir = raw / "imgs" / "xmlab3"
    img_dir.mkdir(parents=True)
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    Image.fromarray(rgb).save(img_dir / "source.jpg")
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[5:20, 5:25] = 215   # Left Lung
    mask[5:20, 40:60] = 225  # Right Lung
    Image.fromarray(mask, mode="L").save(img_dir / "mask.png")
    (raw / "mask.txt").write_text("215:Left Lung\n225:Right Lung\n")
    (img_dir / "detection.json").write_text("[]")
    (raw / "train.json").write_text(
        json.dumps(
            [
                {
                    "qid": 10,
                    "img_id": 3,
                    "img_name": "xmlab3/source.jpg",
                    "question": "Does the picture contain lung?",
                    "answer": "Yes",
                    "q_lang": "en",
                    "answer_type": "CLOSED",
                    "base_type": "vqa",
                    "content_type": "Organ",
                }
            ]
        )
    )
    pairs = build_region_mask_pairs(raw, tmp_path / "masked", limit=1)
    assert len(pairs) == 1
    masked = np.asarray(Image.open(pairs[0].discordant_image_id))
    assert masked[8:18, 8:22].mean() < 40
    assert masked[8:18, 42:58].mean() < 40


def test_bilateral_bbox_fallback_unions_both_boxes(tmp_path: Path):
    raw = tmp_path / "slake"
    img_dir = raw / "imgs" / "xmlab4"
    img_dir.mkdir(parents=True)
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    Image.fromarray(rgb).save(img_dir / "source.jpg")
    (img_dir / "detection.json").write_text(
        json.dumps(
            [
                {"Left Kidney": [5.0, 5.0, 15.0, 15.0]},
                {"Right Kidney": [40.0, 5.0, 15.0, 15.0]},
            ]
        )
    )
    (raw / "train.json").write_text(
        json.dumps(
            [
                {
                    "qid": 11,
                    "img_id": 4,
                    "img_name": "xmlab4/source.jpg",
                    "question": "Does the picture contain kidney?",
                    "answer": "Yes",
                    "q_lang": "en",
                    "answer_type": "CLOSED",
                    "base_type": "vqa",
                    "content_type": "Organ",
                }
            ]
        )
    )
    pairs = build_region_mask_pairs(raw, tmp_path / "masked", limit=1)
    masked = np.asarray(Image.open(pairs[0].discordant_image_id))
    assert masked[5:20, 5:20].mean() < 40
    assert masked[5:20, 40:55].mean() < 40
