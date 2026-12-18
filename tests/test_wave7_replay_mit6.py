"""Unit tests for Wave 7 G11 Multi-Task Replay MIT-6 LoRA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# The driver imports Pillow at module level; skip the file, not error, without it.
pytest.importorskip("PIL")

from scripts.run_wave7_g11_replay_mit6 import load_strict_disjoint_vqa_replay  # noqa: E402


def test_load_strict_disjoint_vqa_replay_blocks_test_image_leakage(tmp_path: Path):
    vr_imgs = tmp_path / "vr_imgs"
    sl_imgs = tmp_path / "sl_imgs"
    vr_imgs.mkdir()
    sl_imgs.mkdir()
    for i in range(10):
        (vr_imgs / f"img_{i}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (sl_imgs / f"sl_{i}.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    # img_0 and img_1 appear in both test and train -> MUST be excluded from replay!
    vr_data = [
        {"qid": 1, "phrase_type": "test_freeform", "image_name": "img_0.jpg", "question": "Q0?", "answer": "yes", "answer_type": "CLOSED"},
        {"qid": 2, "phrase_type": "test_para", "image_name": "img_1.jpg", "question": "Q1?", "answer": "no", "answer_type": "CLOSED"},
        {"qid": 3, "phrase_type": "freeform", "image_name": "img_0.jpg", "question": "Leak0?", "answer": "yes", "answer_type": "CLOSED"},
        {"qid": 4, "phrase_type": "freeform", "image_name": "img_1.jpg", "question": "Leak1?", "answer": "brain", "answer_type": "OPEN"},
        {"qid": 5, "phrase_type": "freeform", "image_name": "img_2.jpg", "question": "CleanC1?", "answer": "yes", "answer_type": "CLOSED"},
        {"qid": 6, "phrase_type": "freeform", "image_name": "img_3.jpg", "question": "CleanC2?", "answer": "no", "answer_type": "CLOSED"},
        {"qid": 7, "phrase_type": "freeform", "image_name": "img_4.jpg", "question": "CleanO1?", "answer": "liver", "answer_type": "OPEN"},
        {"qid": 8, "phrase_type": "freeform", "image_name": "img_5.jpg", "question": "CleanO2?", "answer": "ct", "answer_type": "OPEN"},
    ]
    vr_json = tmp_path / "vr.json"
    vr_json.write_text(json.dumps(vr_data), encoding="utf-8")

    sl_test = [
        {"qid": 10, "q_lang": "en", "img_name": "sl_0.jpg", "question": "T0?", "answer": "yes", "answer_type": "CLOSED"},
    ]
    sl_train = [
        {"qid": 11, "q_lang": "en", "img_name": "sl_0.jpg", "question": "LeakSL?", "answer": "yes", "answer_type": "CLOSED"},
        {"qid": 12, "q_lang": "zh", "img_name": "sl_1.jpg", "question": "Chinese?", "answer": "是", "answer_type": "CLOSED"},
        {"qid": 13, "q_lang": "en", "img_name": "sl_2.jpg", "question": "SC1?", "answer": "yes", "answer_type": "CLOSED"},
        {"qid": 14, "q_lang": "en", "img_name": "sl_3.jpg", "question": "SO1?", "answer": "lung", "answer_type": "OPEN"},
    ]
    sl_te_json = tmp_path / "sl_te.json"
    sl_tr_json = tmp_path / "sl_tr.json"
    sl_te_json.write_text(json.dumps(sl_test), encoding="utf-8")
    sl_tr_json.write_text(json.dumps(sl_train), encoding="utf-8")

    pool, audit = load_strict_disjoint_vqa_replay(
        n_vqarad=4,
        n_slake=2,
        seed=0,
        vqarad_json=vr_json,
        vqarad_img_dir=vr_imgs,
        slake_train_json=sl_tr_json,
        slake_test_json=sl_te_json,
        slake_img_dir=sl_imgs,
    )
    assert audit["vqarad_train_test_image_overlap"] == 0
    assert audit["slake_train_test_image_overlap"] == 0
    assert audit["vqarad_replay_items"] == 4
    assert audit["slake_replay_items"] == 2
    assert len(pool) == 6
    imgs = {x["image_id"] for x in pool}
    assert "img_0.jpg" not in imgs and "img_1.jpg" not in imgs
    assert "sl_0.jpg" not in imgs and "sl_1.jpg" not in imgs


def test_summarize_mimic_arms_and_format_helpers():
    from scripts.run_wave6_gpu_g1_antiforgetting import score_vqa_pair
    from scripts.run_wave7_g11_replay_mit6 import (
        extract_top_metrics,
        format_tables_tex,
        summarize_mimic_arms,
    )

    full_rows = [
        {
            "patient": f"p{i}",
            "answer": "yes" if i % 2 == 0 else "no",
            "discordant_answer": "no" if i % 2 == 0 else "yes",
            "concordant": {"generated": "yes" if i % 2 == 0 else "no", "family": "yes" if i % 2 == 0 else "no"},
            "discordant": {"generated": "no" if i % 2 == 0 else "yes", "family": "no" if i % 2 == 0 else "yes"},
        }
        for i in range(6)
    ]
    nr_rows = [
        {
            "patient": f"p{i}",
            "answer": "yes" if i % 2 == 0 else "no",
            "discordant_answer": "no" if i % 2 == 0 else "yes",
            "concordant": {"generated": "yes" if i % 2 == 0 else "no", "family": "yes" if i % 2 == 0 else "no"},
            "discordant": {"generated": "no" if i % 2 == 0 else "yes", "family": "no" if i % 2 == 0 else "yes"},
        }
        for i in range(6)
    ]
    mimic = summarize_mimic_arms(
        full_rows, nr_rows, swapped_labels=[r["discordant_answer"] for r in full_rows],
        n_boot=50, seed=0,
    )
    assert mimic["n_trials"] == 6
    assert mimic["readouts"]["generated"]["full"]["flip_rate"]["point"] == 1.0

    vqa_base = [
        {"qid": "1", "image_id": "i1", "answer_type": "CLOSED", "closed_acc": 1.0, "token_f1": 1.0, "token_recall": 1.0, "exact_match": 1.0},
        {"qid": "2", "image_id": "i2", "answer_type": "OPEN", "closed_acc": 0.0, "token_f1": 0.5, "token_recall": 0.5, "exact_match": 0.0},
    ]
    vqa_rep = [
        {"qid": "1", "image_id": "i1", "answer_type": "CLOSED", "closed_acc": 1.0, "token_f1": 1.0, "token_recall": 1.0, "exact_match": 1.0},
        {"qid": "2", "image_id": "i2", "answer_type": "OPEN", "closed_acc": 0.0, "token_f1": 0.75, "token_recall": 0.75, "exact_match": 0.0},
    ]
    vr_pair = score_vqa_pair(vqa_base, vqa_rep, n_boot=50, seed=0)

    summary = {
        "model_id": "google/medgemma-4b-it",
        "replay_audit": {"total_replay_items": 500},
        "mimic_6f": mimic,
        "iuxray_3900": {
            "generated": {
                "full_flip_rate": {"point": 0.42},
                "no_report_flip_rate": {"point": 0.45},
            }
        },
        "general_vqa_retention": {
            "vqarad_vs_base": vr_pair,
            "slake_en_vs_base": vr_pair,
        },
    }
    tm = extract_top_metrics(summary)
    assert tm["mimic_6f_full_flip"] == 1.0
    assert tm["vqarad_closed_acc"] == 1.0
    assert tm["vqarad_open_f1"] == 0.75
    tex = format_tables_tex(summary)
    assert "MIMIC 6f +R flip=100.00%" in tex
    assert "VQA-RAD closed=100.00%" in tex
