"""OmniMedVQA adapter tests (#15 ingest, GE-03 #39 modality tag + counterfactual pairing).

Builds a tiny raw layout in the real OmniMedVQA on-disk shape (QA_information/*/*.json +
Images/...) and runs the real build_manifest against it, the same way test_mimic_cxr exercises
its adapter without the multi-GB download. The real-data smoke lives in test_dataset_smoke.
"""

from __future__ import annotations

import json

from modalens.data import load_cases
from modalens.datasets.omnimedvqa import (
    SPEC,
    build_manifest,
    build_pairs_for_omnimedvqa,
)


def _item(qid, question, options, gt, image_path, modality="CT(Computed Tomography)"):
    keys = ["option_A", "option_B", "option_C", "option_D"]
    row = {
        "question_id": qid,
        "dataset": "DS",
        "question_type": "T",
        "question": question,
        "gt_answer": gt,
        "image_path": image_path,
        "modality_type": modality,
    }
    for k, opt in zip(keys, options):
        row[k] = opt
    return row


def _write_raw(root, items, split="Open-access", make_images=True):
    qa = root / "QA_information" / split
    qa.mkdir(parents=True, exist_ok=True)
    (qa / "DS.json").write_text(json.dumps(items))
    if make_images:
        for it in items:
            p = root / it["image_path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"\x89PNG\r\n")
    return root


_Q = "What is the imaging modality of this picture?"
_OPTS = ["MRI", "CT", "X-Ray", "Ultrasound"]


def test_answer_space_is_the_mcq_letter():
    assert SPEC.answer_space == ["A", "B", "C", "D"]


def test_build_manifest_maps_modality_letter_and_group(tmp_path):
    items = [
        _item("q1", _Q, _OPTS, "CT", "Images/DS/a.png", modality="CT(Computed Tomography)"),
        _item("q2", _Q, _OPTS, "MRI", "Images/DS/b.png", modality="MRI(Magnetic Resonance Imaging)"),
    ]
    _write_raw(tmp_path, items)
    cases = load_cases(build_manifest(tmp_path, tmp_path / "m.csv"))
    by_id = {c.case_id: c for c in cases}

    assert by_id["q1"].label == "CT(Computed Tomography)"       # modality kept (GE-03)
    assert by_id["q1"].patient_id == by_id["q2"].patient_id     # same question+options -> one group
    assert by_id["q1"].answer != by_id["q2"].answer             # different correct letters
    assert "A. CT" in by_id["q1"].report                        # options rendered, sorted order
    # the letter round-trips to the ground-truth option
    opts_sorted = sorted(_OPTS)
    assert opts_sorted[ord(by_id["q1"].answer) - ord("A")] == "CT"


def test_build_manifest_skips_unusable_and_missing(tmp_path):
    items = [
        _item("ok", _Q, _OPTS, "CT", "Images/DS/a.png"),
        _item("one_option", _Q, ["CT"], "CT", "Images/DS/b.png"),          # <2 options
        _item("bad_gt", _Q, _OPTS, "Nonsense", "Images/DS/c.png"),         # gt not an option
    ]
    _write_raw(tmp_path, items)
    # a restricted-access item whose image is not on disk
    restricted = [_item("restr", _Q, _OPTS, "MRI", "Images/DS/missing.png")]
    (tmp_path / "QA_information" / "Restricted-access").mkdir(parents=True)
    (tmp_path / "QA_information" / "Restricted-access" / "R.json").write_text(json.dumps(restricted))

    cases = load_cases(build_manifest(tmp_path, tmp_path / "m.csv"))
    assert {c.case_id for c in cases} == {"ok"}  # the other three are dropped


def test_pairs_are_same_question_different_answer_counterfactuals(tmp_path):
    items = [
        _item("q1", _Q, _OPTS, "CT", "Images/DS/a.png"),
        _item("q2", _Q, _OPTS, "MRI", "Images/DS/b.png"),
        # a different question -> its own group, no counterfactual partner
        _item("q3", "What body part is this?", ["Chest", "Head", "Knee", "Foot"], "Chest",
              "Images/DS/c.png"),
    ]
    _write_raw(tmp_path, items)
    cases = load_cases(build_manifest(tmp_path, tmp_path / "m.csv"))
    by_id = {c.case_id: c for c in cases}

    pairs, report = build_pairs_for_omnimedvqa(cases, seed=0)
    by_case = {p.case_id: p for p in pairs}

    swap = by_case["q1"]
    assert swap.swap_source == "cross_image_counterfactual"
    assert swap.discordant_image_id == by_id["q2"].image_id   # the only different-answer sibling
    assert "q3" in report.skipped_case_ids                    # lone question, no counterfactual


def test_no_counterfactual_partner_is_skipped_unless_fallback(tmp_path):
    # two images, same question, SAME answer -> no counterfactual (would be a no-op swap)
    items = [
        _item("q1", _Q, _OPTS, "CT", "Images/DS/a.png"),
        _item("q2", _Q, _OPTS, "CT", "Images/DS/b.png"),
    ]
    _write_raw(tmp_path, items)
    cases = load_cases(build_manifest(tmp_path, tmp_path / "m.csv"))

    pairs, report = build_pairs_for_omnimedvqa(cases, seed=0)
    assert pairs == []
    assert set(report.skipped_case_ids) == {"q1", "q2"}

    pairs, _ = build_pairs_for_omnimedvqa(cases, seed=0, allow_random_fallback=True)
    assert {p.swap_source for p in pairs} == {"random"}
