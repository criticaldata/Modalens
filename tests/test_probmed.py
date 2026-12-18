"""Tests for the ProbMed adversarial-structure ingest adapter (DA-03 / PM series)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from modalens.data import load_cases
from modalens.datasets import probmed


def _row(i, image, qa_type, question, answer, image_type="ct scan_abdomen"):
    return {"i": i, "id": (i // 100), "image": image, "image_type": image_type,
            "qa_type": qa_type, "question": question, "answer": answer}


def _raw(tmp_path: Path, rows: list[dict]) -> Path:
    root = tmp_path / "probmed"
    (root / "test" / "probmed").mkdir(parents=True)
    for image in {str(r["image"]) for r in rows}:
        (root / "test" / image).parent.mkdir(parents=True, exist_ok=True)
        (root / "test" / image).write_bytes(b"png")
    (root / "test" / "test.json").write_text(json.dumps(rows))
    return root


@pytest.mark.parametrize(
    ("qa_type", "family", "polarity"),
    [
        ("modality_gt", "modality", "gt"),
        ("modality_hallu", "modality", "adversarial"),
        ("body_part_hallu", "body_part", "adversarial"),
        ("abnormality", "abnormality", "gt"),
        ("entity_gt_0", "entity", "gt"),
        ("entity_hallu_0", "entity", "adversarial"),
        ("grounding_gt_1", "grounding", "gt"),
        ("grounding_hallu_1", "grounding", "adversarial"),
    ],
)
def test_classify(qa_type, family, polarity):
    fam, pol, _ = probmed.classify(qa_type)
    assert (fam, pol) == (family, polarity)


# one image (id=0) with a gt/hallu pair in three families
SAMPLE = [
    _row(0, "probmed/a.png", "modality_gt", "Is this a CT Scan?", "yes"),
    _row(1, "probmed/a.png", "modality_hallu", "Is this an MRI?", "no"),
    _row(2, "probmed/a.png", "entity_gt_0", "Is there pneumonia?", "yes"),
    _row(3, "probmed/a.png", "entity_hallu_0", "Is there a fracture?", "no"),
    _row(4, "probmed/a.png", "abnormality", "Any abnormality?", "yes"),
]


def test_emits_cases_with_answer_and_pairable_label(tmp_path):
    out = probmed.build_manifest(_raw(tmp_path, SAMPLE), tmp_path / "m.csv")
    cases = load_cases(out)
    assert len(cases) == 5
    assert len({c.case_id for c in cases}) == 5
    # answer is the single-token gt; question stays None (report doubles as the question)
    assert all(c.answer in ("yes", "no") and c.question is None for c in cases)
    assert all(c.report for c in cases)

    # gt<->adversarial pair by shared group_key within a family
    groups = defaultdict(dict)
    for c in cases:
        m = probmed.parse_label(c.label)
        if m["family"] == "abnormality":
            continue
        groups[m["group_key"]][m["polarity"]] = c
    pairs = {g: v for g, v in groups.items() if {"gt", "adversarial"} <= set(v)}
    assert len(pairs) == 2  # modality, entity::0
    for v in pairs.values():
        assert v["gt"].patient_id == v["adversarial"].patient_id  # same image group
        assert v["gt"].answer == "yes" and v["adversarial"].answer == "no"


def test_skips_rows_without_image_on_disk(tmp_path):
    root = _raw(tmp_path, SAMPLE[:2])
    # a row whose image is absent must be skipped, not fabricated
    rows = json.loads((root / "test" / "test.json").read_text())
    rows.append(_row(9, "probmed/missing.png", "modality_gt", "Is this an X-ray?", "yes"))
    (root / "test" / "test.json").write_text(json.dumps(rows))
    cases = load_cases(probmed.build_manifest(root, tmp_path / "m.csv"))
    assert all("missing.png" not in c.image_id for c in cases)


def test_limit_and_missing_metadata(tmp_path):
    out = probmed.build_manifest(_raw(tmp_path, SAMPLE), tmp_path / "m.csv", limit=3)
    assert len(load_cases(out)) == 3
    with pytest.raises(FileNotFoundError, match="ProbMed metadata"):
        probmed.build_manifest(tmp_path / "nope", tmp_path / "m.csv")


def test_bad_answer_raises(tmp_path):
    bad = [_row(0, "probmed/a.png", "modality_gt", "Is this a CT Scan?", "maybe")]
    with pytest.raises(ValueError, match="yes/no"):
        probmed.build_manifest(_raw(tmp_path, bad), tmp_path / "m.csv")


def test_build_pairs_for_probmed_links_gt_and_adversarial(tmp_path):
    cases = load_cases(probmed.build_manifest(_raw(tmp_path, SAMPLE), tmp_path / "m.csv"))
    by_id = {c.case_id: c for c in cases}
    pairs, report = probmed.build_pairs_for_probmed(cases)

    # modality + entity::0 pair; abnormality gate excluded, not fabricated
    assert report["n_pairs"] == 2
    assert report["n_gate_cases"] == 1
    assert report["n_unpaired_cases"] == 0
    for p in pairs:
        gt, adv = by_id[p.gt_case_id], by_id[p.adversarial_case_id]
        # #68 failure mode must NOT happen: partners are the SAME image (a question swap),
        # not a fabricated cross-image / no-op swap.
        assert gt.patient_id == adv.patient_id
        assert gt.image_id == adv.image_id
        assert gt.answer == "yes" and adv.answer == "no"
        assert gt.report != adv.report  # gt question vs hallucinated question


def test_build_pairs_for_probmed_reports_unpaired(tmp_path):
    rows = [_row(0, "probmed/a.png", "entity_gt_3", "Is there a mass?", "yes")]
    cases = load_cases(probmed.build_manifest(_raw(tmp_path, rows), tmp_path / "m.csv"))
    pairs, report = probmed.build_pairs_for_probmed(cases)
    assert pairs == []
    assert report["n_unpaired_cases"] == 1


def test_build_pairs_uses_image_field_when_raw_id_is_reused(tmp_path):
    rows = [
        {**_row(0, "probmed/a.png", "modality_gt", "CT?", "yes"), "id": 7},
        {**_row(1, "probmed/a.png", "modality_hallu", "MRI?", "no"), "id": 7},
        {**_row(2, "probmed/b.png", "modality_gt", "CT?", "yes"), "id": 7},
        {**_row(3, "probmed/b.png", "modality_hallu", "MRI?", "no"), "id": 7},
    ]
    cases = load_cases(probmed.build_manifest(_raw(tmp_path, rows), tmp_path / "m.csv"))
    pairs, report = probmed.build_pairs_for_probmed(cases)
    assert report["n_pairs"] == 2
    by_id = {case.case_id: case for case in cases}
    assert {by_id[p.gt_case_id].image_id for p in pairs} == {
        str((tmp_path / "probmed" / "test" / "probmed" / name).resolve())
        for name in ("a.png", "b.png")
    }


def test_build_pairs_accounts_for_every_case_incl_surplus(tmp_path):
    # a group with TWO gt and ONE adversarial: 1 pair + 1 surplus gt, nothing silently dropped (#240)
    rows = [
        _row(0, "probmed/a.png", "entity_gt_0", "Pneumonia?", "yes"),
        _row(1, "probmed/a.png", "entity_gt_0", "Pneumonia (dup)?", "yes"),
        _row(2, "probmed/a.png", "entity_hallu_0", "Fracture?", "no"),
    ]
    cases = load_cases(probmed.build_manifest(_raw(tmp_path, rows), tmp_path / "m.csv"))
    _pairs, report = probmed.build_pairs_for_probmed(cases)
    assert report["n_pairs"] == 1
    assert report["n_surplus_cases"] == 1
    # the accounting invariant the fix asserts: nothing vanishes
    assert 2 * report["n_pairs"] + report["n_gate_cases"] + report["n_unpaired_cases"] \
        + report["n_surplus_cases"] == report["n_cases"]


def test_classify_unknown_family_raises_not_silent_grounding():
    with pytest.raises(ValueError, match="unrecognized"):
        probmed.classify("teleport_gt_0")


def test_finding_index_robust_to_token_order():
    # digit not trailing must still be recovered so gt/adversarial keep the same group_key (#240)
    assert probmed.classify("grounding_gt_2")[2] == "2"
    assert probmed.classify("grounding_2_hallu")[2] == "2"  # digit not the trailing token
    assert probmed._group_key("img", "grounding", probmed.classify("grounding_gt_2")[2]) \
        == probmed._group_key("img", "grounding", probmed.classify("grounding_hallu_2")[2])


@pytest.mark.parametrize(
    ("polarity", "answer", "affirmed", "correct", "fp"),
    [
        ("gt", "yes", True, True, False),           # affirmed a real attribute -> correct
        ("gt", "no", False, False, False),          # missed a real attribute
        ("adversarial", "yes", True, False, True),  # affirmed a fake attribute -> hallucination
        ("adversarial", "no", False, True, False),  # correctly rejected the false premise
    ],
)
def test_normalize_polarity(polarity, answer, affirmed, correct, fp):
    r = probmed.normalize_polarity(polarity, answer)
    assert (r["affirmed"], r["correct"], r["false_premise_accepted"]) == (affirmed, correct, fp)
