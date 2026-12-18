"""Tests for the MIMIC-CXR ingest adapter (DA-07, synthetic shape-contract check).

Real-data behavioral validation is the DA-07 smoke:
    MODALENS_MIMIC_CXR_MANIFEST=/path/to/mimic_1row.csv pytest tests/test_dataset_smoke.py -k mimic
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from modalens.data import load_cases
from modalens.datasets import mimic_cxr
from modalens.datasets.mimic_cxr import (
    CHEXPERT_LABELS,
    QUESTION_TEMPLATES,
    SPEC,
    build_manifest,
    build_pairs_for_mimic_cxr,
    cacheable_pairs,
    extract_report_text,
    question_for_finding,
)
from modalens.pairing import build_pairs

_HEADER = ["dicom_id", "subject_id_x", "study_id", "ViewPosition", *CHEXPERT_LABELS]


def _row(
    dicom_id: str,
    subject_id: str,
    study_id: str,
    positive: str | None = None,
    view_position: str = "PA",
) -> dict:
    row = {
        "dicom_id": dicom_id,
        "subject_id_x": subject_id,
        "study_id": study_id,
        "ViewPosition": view_position,
    }
    for name in CHEXPERT_LABELS:
        row[name] = "1.0" if name == positive else ""
    return row


def _write_split_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_HEADER)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _touch_image(images_root: Path, subject_id: str, study_id: str, dicom_id: str) -> None:
    study_dir = images_root / f"p{subject_id[:2]}" / f"p{subject_id}" / f"s{study_id}"
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / f"{dicom_id}.jpg").write_bytes(b"test-image")


def _write_report(reports_root: Path, subject_id: str, study_id: str, text: str) -> None:
    patient_dir = reports_root / f"p{subject_id[:2]}" / f"p{subject_id}"
    patient_dir.mkdir(parents=True, exist_ok=True)
    (patient_dir / f"s{study_id}.txt").write_text(text)


def _raw_root(tmp_path: Path) -> Path:
    raw_root = tmp_path / "data"
    (raw_root / "mimic-cxr-gemma").mkdir(parents=True)
    (raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files").mkdir(
        parents=True
    )
    (raw_root / "mimic-cxr-reports").mkdir(parents=True)
    return raw_root


def test_build_manifest_joins_images_reports_and_labels(tmp_path):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    rows = [
        _row("dicomA1", "10000001", "50000001", positive="Cardiomegaly"),
        _row("dicomA2", "10000001", "50000002"),  # same patient, second study -> same_patient swap
        _row("dicomB1", "10000002", "50000003", positive="No Finding"),
    ]
    for row in rows:
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(
            reports_root, row["subject_id_x"], row["study_id"],
            "FINAL REPORT\n FINDINGS: test report for " + row["dicom_id"] + ".\n",
        )
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", rows)

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    assert len(cases) == 3
    assert len({c.case_id for c in cases}) == 3
    by_id = {c.case_id: c for c in cases}
    pat1 = "p" + f"{10_000_001}"
    pat2 = "p" + f"{10_000_002}"
    assert by_id["dicomA1"].patient_id == pat1
    assert by_id["dicomA2"].patient_id == pat1
    assert by_id["dicomB1"].patient_id == pat2
    assert by_id["dicomA1"].label == "Cardiomegaly"
    assert by_id["dicomB1"].label == "No Finding"
    # question/answer (issue #131 / GL-06 #74): real per-finding yes/no, not the prose report
    assert by_id["dicomA1"].question == "Does this chest X-ray show cardiomegaly?"
    assert by_id["dicomA1"].answer == "yes"
    assert by_id["dicomB1"].question == "Does this chest X-ray show any acute cardiopulmonary finding?"
    assert by_id["dicomB1"].answer == "no"
    # dicomA2 has no positive CheXpert column: stays in the manifest as a swap-image
    # source (see below) but gets no question/answer, since there is nothing to ask
    assert by_id["dicomA2"].label is None
    assert by_id["dicomA2"].question is None
    assert by_id["dicomA2"].answer is None
    # only FINDINGS/IMPRESSION survive extraction, not the preamble ("FINAL REPORT")
    assert "FINAL REPORT" not in by_id["dicomA1"].report
    assert "test report for dicomA1" in by_id["dicomA1"].report
    assert "\n" not in by_id["dicomA1"].report  # whitespace collapsed
    for c in cases:
        assert Path(c.image_id).is_file()

    # same-patient swap must actually be available for A1/A2
    pairs, report = build_pairs(cases, seed=0, allow_random_fallback=False)
    assert report.n_same_patient >= 1
    a1_pair = next(p for p in pairs if p.case_id == "dicomA1")
    assert a1_pair.discordant_image_id == by_id["dicomA2"].image_id
    assert a1_pair.swap_source == "same_patient"


def test_build_manifest_skips_rows_missing_image_or_report(tmp_path):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    present = _row("present1", "10000003", "50000004", positive="Pneumonia")
    missing_image = _row("missingimg", "10000003", "50000005")
    missing_report = _row("missingrep", "10000003", "50000006")
    present2 = _row("present2", "10000003", "50000007")

    for row in (present, missing_report, present2):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
    for row in (present, missing_image, present2):
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")

    _write_split_csv(
        raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv",
        [present, missing_image, missing_report, present2],
    )

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    assert {c.case_id for c in cases} == {"present1", "present2"}


def test_build_manifest_respects_split_and_limit(tmp_path):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    train_rows = [_row(f"train{i}", "10000004", f"5000001{i}") for i in range(2)]
    val_rows = [_row("val0", "10000005", "50000020")]
    for row in (*train_rows, *val_rows):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")

    gemma_dir = raw_root / "mimic-cxr-gemma"
    _write_split_csv(gemma_dir / "insurance_train_medgemmaChecked.csv", train_rows)
    _write_split_csv(gemma_dir / "insurance_val_medgemmaChecked.csv", val_rows)

    val_manifest = build_manifest(raw_root, tmp_path / "val.csv", split="val")
    assert {c.case_id for c in load_cases(val_manifest)} == {"val0"}

    limited_manifest = build_manifest(raw_root, tmp_path / "train_1.csv", split="train", limit=1)
    assert len(load_cases(limited_manifest)) == 1


def test_extract_report_text_findings_only():
    raw = "FINAL REPORT\n FINDINGS: The lungs are clear.\n"
    assert extract_report_text(raw) == "The lungs are clear."


def test_extract_report_text_impression_only():
    raw = "FINAL REPORT\n IMPRESSION: No acute process.\n"
    assert extract_report_text(raw) == "No acute process."


def test_extract_report_text_both_sections_joined_in_order():
    raw = "FINAL REPORT\n FINDINGS: Lungs clear.\n IMPRESSION: No acute process.\n"
    assert extract_report_text(raw) == "Lungs clear. No acute process."


def test_extract_report_text_neither_section_returns_empty():
    raw = "FINAL REPORT\n COMPARISON: prior study.\n"
    assert extract_report_text(raw) == ""


def test_extract_report_text_strips_deid_placeholders():
    raw = "FINAL REPORT\n FINDINGS: ___ year old man, exam ___ done.\n"
    assert extract_report_text(raw) == "year old man, exam done."


def test_build_manifest_drops_case_with_no_findings_or_impression(tmp_path, capsys):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    has_section = _row("hassection", "10000006", "50000030")
    no_section = _row("nosection", "10000006", "50000031")
    for row in (has_section, no_section):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
    _write_report(
        reports_root, has_section["subject_id_x"], has_section["study_id"],
        "FINAL REPORT\n FINDINGS: ok\n",
    )
    _write_report(
        reports_root, no_section["subject_id_x"], no_section["study_id"],
        "FINAL REPORT\n COMPARISON: prior study only, no findings section.\n",
    )
    _write_split_csv(
        raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv",
        [has_section, no_section],
    )

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    assert {c.case_id for c in cases} == {"hassection"}
    assert "1 rows with none of [FINDINGS or IMPRESSION]" in capsys.readouterr().out


def test_build_manifest_drops_non_frontal_view(tmp_path, capsys):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    frontal = _row("frontal1", "10000007", "50000040", view_position="PA")
    lateral = _row("lateral1", "10000007", "50000041", view_position="LATERAL")
    for row in (frontal, lateral):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(
        raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv",
        [frontal, lateral],
    )

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    assert {c.case_id for c in cases} == {"frontal1"}
    assert "1 rows with a non-frontal ViewPosition" in capsys.readouterr().out


def test_build_pairs_for_mimic_cxr_excludes_siblings_and_prefers_different_label(tmp_path):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    subject = "10000008"
    # under test: same patient, study S1
    case = _row("case1", subject, "50000050", positive="Cardiomegaly")
    # same-study sibling (second view of the same exam) -- must never be picked
    sibling = _row("sibling1", subject, "50000050", positive="Cardiomegaly")
    # different study, same primary label -- a valid but non-preferred fallback
    same_label = _row("samelabel1", subject, "50000051", positive="Cardiomegaly")
    # different study, different primary label -- the preferred pick
    diff_label = _row("difflabel1", subject, "50000052", positive="Pneumonia")

    rows = [case, sibling, same_label, diff_label]
    for row in rows:
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", rows)

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)
    by_id = {c.case_id: c for c in cases}

    pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
    case_pair = next(p for p in pairs if p.case_id == "case1")

    assert case_pair.swap_source == "same_patient"
    assert case_pair.discordant_image_id == by_id["difflabel1"].image_id
    assert report.n_same_patient >= 1


def test_build_pairs_for_mimic_cxr_skips_when_only_sibling_available(tmp_path):
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    subject = "10000009"
    case = _row("case2", subject, "50000060")
    sibling = _row("sibling2", subject, "50000060")

    for row in (case, sibling):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", [case, sibling])

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)

    pairs, report = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)

    assert "case2" not in {p.case_id for p in pairs}
    assert "case2" in report.skipped_case_ids


def test_answer_space_is_closed_yes_no_not_the_14_way_labels():
    """SPEC.answer_space must be single-token-compatible (issue #131); CHEXPERT_LABELS
    names are not (verified against the real tokenizer in #131's own investigation)."""
    assert SPEC.answer_space == ["yes", "no"]


def test_cacheable_pairs_filters_pairs_with_no_question(tmp_path):
    """A case with no usable label stays in the manifest as a swap-image source (so the
    same-patient tier still works), but must not itself be handed to `modalens cache` --
    its `question` is unset, and falling back to the prose report would reproduce #131."""
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    subject = "10000010"
    labeled = _row("labeled1", subject, "50000070", positive="Pneumothorax")
    unlabeled = _row("unlabeled1", subject, "50000071")  # no positive column at all

    for row in (labeled, unlabeled):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", [labeled, unlabeled])

    manifest = build_manifest(raw_root, tmp_path / "manifest.csv")
    cases = load_cases(manifest)
    assert len(cases) == 2  # both stay in the manifest

    pairs, _ = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=True)
    assert {p.case_id for p in pairs} == {"labeled1", "unlabeled1"}  # both get paired

    cacheable = cacheable_pairs(pairs)
    assert {p.case_id for p in cacheable} == {"labeled1"}  # only the real question survives
    assert all(p.question is not None for p in cacheable)


def _multi_row(dicom_id, subject_id, study_id, positives, view_position="PA"):
    row = _row(dicom_id, subject_id, study_id, view_position=view_position)
    for name in positives:
        row[name] = "1.0"
    return row


def test_discordant_answer_uses_full_positive_set_not_primary_finding(tmp_path):
    """#135: the swap must be scored against the swapped image's real findings. A multi-positive
    swap image whose primary label is NOT the question's finding would be mislabeled by the
    primary-finding shortcut; the full positive set fixes it."""
    from modalens.datasets.mimic_cxr import _discordant_answer

    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    subject = "10000020"
    # question case: asks about Pneumonia (its only positive -> its primary)
    q = _row("q", subject, "50000001", positive="Pneumonia")
    # swap image: positive for BOTH Cardiomegaly and Pneumonia; Cardiomegaly is first in
    # CHEXPERT_LABELS, so the primary-finding shortcut would report only "Cardiomegaly".
    s = _multi_row("s", subject, "50000002", ["Cardiomegaly", "Pneumonia"])
    for row in (q, s):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", [q, s])

    cases = load_cases(build_manifest(raw_root, tmp_path / "manifest.csv"))
    by_id = {c.case_id: c for c in cases}

    # DoD 1: full positive set carried, primary-first, round-tripping through the CSV manifest
    assert by_id["s"].label == "Cardiomegaly|Pneumonia"
    assert by_id["s"].label.split("|")[0] == "Cardiomegaly"  # primary still recoverable

    pairs, _ = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
    q_pair = next(p for p in pairs if p.case_id == "q")

    # DoD 2/3: pneumonia IS present on the swapped image, so the truth is "yes"...
    assert q_pair.discordant_image_id == by_id["s"].image_id
    assert q_pair.discordant_answer == "yes"
    # ...but the primary-finding shortcut (swapped primary = Cardiomegaly) would have said "no"
    assert _discordant_answer("Pneumonia", ["Cardiomegaly"]) == "no"
    assert _discordant_answer("Pneumonia", ["Cardiomegaly", "Pneumonia"]) == "yes"


def test_condition_accuracy_scores_each_condition_against_its_own_truth(tmp_path):
    """#135 DoD 4: concordant vs discordant accuracy, each against the correct per-condition truth."""
    from modalens.eval import condition_accuracy

    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"
    subject = "10000021"
    q = _row("q", subject, "50000001", positive="Pneumonia")               # concordant answer "yes"
    s = _multi_row("s", subject, "50000002", ["Cardiomegaly", "Pneumonia"])  # discordant answer "yes"
    for row in (q, s):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", [q, s])
    cases = load_cases(build_manifest(raw_root, tmp_path / "manifest.csv"))
    pairs, _ = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
    q_pair = next(p for p in pairs if p.case_id == "q")

    # a text-dominant model: right on concordant, wrong on discordant (stuck with the report answer)
    acc = condition_accuracy([q_pair], concordant_pred=["yes"], discordant_pred=["no"])
    assert acc.concordant == 1.0 and acc.discordant == 0.0
    assert acc.n_concordant == 1 and acc.n_discordant == 1


def test_build_manifest_sections_kwarg_selects_report_variant(tmp_path):
    """EXP-M24 #81: build_manifest(sections=...) must thread through to
    extract_report_text so FINDINGS-only / IMPRESSION-only manifest variants can be
    built directly, without monkeypatching extract_report_text (as
    slurm/21-condition-recache.sh used to)."""
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    findings_only = _row("findingsonly1", "10000011", "50000080", positive="Edema")
    impression_only = _row("impressiononly1", "10000011", "50000081", positive="Edema")
    for row in (findings_only, impression_only):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
    _write_report(
        reports_root, findings_only["subject_id_x"], findings_only["study_id"],
        "FINAL REPORT\n FINDINGS: mild edema.\n",
    )
    _write_report(
        reports_root, impression_only["subject_id_x"], impression_only["study_id"],
        "FINAL REPORT\n IMPRESSION: mild edema.\n",
    )
    _write_split_csv(
        raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv",
        [findings_only, impression_only],
    )

    both = load_cases(build_manifest(raw_root, tmp_path / "both.csv"))
    assert {c.case_id for c in both} == {"findingsonly1", "impressiononly1"}

    findings_variant = load_cases(
        build_manifest(raw_root, tmp_path / "findings.csv", sections=("FINDINGS",))
    )
    assert {c.case_id for c in findings_variant} == {"findingsonly1"}

    impression_variant = load_cases(
        build_manifest(raw_root, tmp_path / "impression.csv", sections=("IMPRESSION",))
    )
    assert {c.case_id for c in impression_variant} == {"impressiononly1"}


def test_build_manifest_finding_kwarg_asks_every_case_the_same_question(tmp_path):
    """EXP-M52 #162: `finding=` asks every case about ONE fixed finding, with ground truth
    from each case's full positive set -- so a case without that finding answers "no".

    This is the point of the issue: the default (primary-finding) path makes almost every
    answer "yes" by construction, because a case is only ever asked about a finding it has.
    Fixing the finding is what produces a genuinely balanced yes/no split, which is what the
    probe and the steering direction need."""
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    subject = "10000030"
    has_it = _multi_row("hasit", subject, "50000001", ["Cardiomegaly", "Pneumonia"])
    lacks_it = _row("lacksit", subject, "50000002", positive="Edema")
    for row in (has_it, lacks_it):
        _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
        _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv",
                     [has_it, lacks_it])

    cases = load_cases(build_manifest(raw_root, tmp_path / "pneumonia.csv", finding="Pneumonia"))
    by_id = {c.case_id: c for c in cases}

    # same question for both cases, regardless of what each case's primary finding is
    assert by_id["hasit"].question == "Does this chest X-ray show pneumonia?"
    assert by_id["lacksit"].question == by_id["hasit"].question

    # ...but opposite ground truth, from each case's FULL positive set
    assert by_id["hasit"].answer == "yes"    # Pneumonia is in {Cardiomegaly, Pneumonia}
    assert by_id["lacksit"].answer == "no"   # Pneumonia is not in {Edema}

    # label still carries the full positive set, so #135 discordant scoring is unaffected
    assert by_id["hasit"].label == "Cardiomegaly|Pneumonia"

    # contrast: the default path asks each case about its OWN primary finding, so both "yes"
    default = load_cases(build_manifest(raw_root, tmp_path / "default.csv"))
    assert {c.answer for c in default} == {"yes"}


def test_build_manifest_rejects_a_finding_outside_chexpert_labels(tmp_path):
    raw_root = _raw_root(tmp_path)
    with pytest.raises(ValueError, match="must be one of CHEXPERT_LABELS"):
        build_manifest(raw_root, tmp_path / "x.csv", finding="Not A Real Finding")


def test_question_for_finding_default_is_unchanged():
    """Backward compatibility: no template/answer_order args must reproduce the exact
    original phrasing (issue #131), since this is already relied on by cached results."""
    assert question_for_finding("Pneumonia") == "Does this chest X-ray show pneumonia?"
    assert question_for_finding("No Finding") == (
        "Does this chest X-ray show any acute cardiopulmonary finding?"
    )


def test_question_for_finding_templates_are_distinct_phrasings():
    """EXP-M42 #97: three benign rephrasings of the same clinical ask, all distinct."""
    questions = {t: question_for_finding("Pneumonia", template=t) for t in QUESTION_TEMPLATES}
    assert len(set(questions.values())) == len(QUESTION_TEMPLATES)
    for q in questions.values():
        assert "pneumonia" in q.lower()


def test_question_for_finding_rejects_unknown_template():
    with pytest.raises(ValueError, match="template must be one of"):
        question_for_finding("Pneumonia", template="not-a-template")


def test_question_for_finding_answer_order_appends_explicit_hint():
    """EXP-M42 #97: the order hint is opt-in (None appends nothing) and states the given
    order, not a fixed one."""
    base = question_for_finding("Pneumonia")
    assert question_for_finding("Pneumonia", answer_order=None) == base
    assert question_for_finding("Pneumonia", answer_order=("yes", "no")) == base + " Answer yes or no."
    assert question_for_finding("Pneumonia", answer_order=("no", "yes")) == base + " Answer no or yes."


def test_build_manifest_question_template_and_answer_order_kwargs(tmp_path):
    """EXP-M42 #97: build_manifest threads template/answer_order through to the per-case
    question, on both the primary-finding path and the fixed-finding (#162) path."""
    raw_root = _raw_root(tmp_path)
    images_root = raw_root / "mimic-cxr-images" / "files" / "mimic-cxr-jpg" / "2.0.0" / "files"
    reports_root = raw_root / "mimic-cxr-reports"

    row = _row("case1", "10000031", "50000010", positive="Pneumonia")
    _touch_image(images_root, row["subject_id_x"], row["study_id"], row["dicom_id"])
    _write_report(reports_root, row["subject_id_x"], row["study_id"], "FINAL REPORT\n FINDINGS: ok\n")
    _write_split_csv(raw_root / "mimic-cxr-gemma" / "insurance_train_medgemmaChecked.csv", [row])

    default = load_cases(build_manifest(raw_root, tmp_path / "default.csv"))[0]
    assert default.question == "Does this chest X-ray show pneumonia?"

    clinical = load_cases(
        build_manifest(raw_root, tmp_path / "clinical.csv", question_template="clinical")
    )[0]
    assert clinical.question == "Is there radiographic evidence of pneumonia in this chest X-ray?"
    assert clinical.answer == default.answer  # phrasing changes, ground truth does not

    ordered = load_cases(
        build_manifest(raw_root, tmp_path / "ordered.csv", answer_order=("no", "yes"))
    )[0]
    assert ordered.question == "Does this chest X-ray show pneumonia? Answer no or yes."


# --- official PhysioNet label source (issue #170) -------------------------------------

def _write_gz(path, header, rows):
    import csv as _csv
    import gzip
    with gzip.open(path, "wt", newline="") as f:
        w = _csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _fake_labels_dir(tmp_path):
    """Minimal stand-in for the three official CSVs, with real finding variation."""
    d = tmp_path / "mimic-cxr-labels"
    d.mkdir()
    _write_gz(
        d / mimic_cxr._CHEXPERT_CSV,
        ["subject_id", "study_id"] + mimic_cxr.CHEXPERT_LABELS,
        [
            # s1: Cardiomegaly positive.  s2: No Finding.  s3: no chexpert row at all.
            ["1", "10"] + ["", "1.0"] + [""] * 12,
            ["1", "20"] + [""] * 13 + ["1.0"],
        ],
    )
    _write_gz(
        d / mimic_cxr._METADATA_CSV,
        ["dicom_id", "subject_id", "study_id", "ViewPosition"],
        [
            ["d1", "1", "10", "PA"],
            ["d2", "1", "20", "AP"],
            ["d3", "1", "30", "PA"],
            ["d4", "1", "10", "LATERAL"],
        ],
    )
    _write_gz(
        d / mimic_cxr._SPLIT_CSV,
        ["dicom_id", "study_id", "subject_id", "split"],
        [
            ["d1", "10", "1", "train"],
            ["d2", "20", "1", "validate"],
            ["d3", "30", "1", "train"],
            ["d4", "10", "1", "train"],
        ],
    )
    return d


def test_official_rows_joins_labels_metadata_and_split(tmp_path):
    d = _fake_labels_dir(tmp_path)
    rows = {r["dicom_id"]: r for r in mimic_cxr._official_rows(d, None)}

    assert set(rows) == {"d1", "d2", "d3", "d4"}
    # labels join on (subject_id, study_id), not dicom_id
    assert rows["d1"]["Cardiomegaly"] == "1.0"
    assert rows["d2"]["No Finding"] == "1.0"
    # a study with no chexpert row survives as a swap-image source, with blank labels
    assert all(rows["d3"][name] == "" for name in mimic_cxr.CHEXPERT_LABELS)
    # ViewPosition comes through so the frontal filter (DA-09 #75) can actually fire
    assert rows["d4"]["ViewPosition"] == "LATERAL"
    assert rows["d1"]["ViewPosition"] == "PA"


def test_official_rows_split_filter_maps_val_to_validate(tmp_path):
    d = _fake_labels_dir(tmp_path)
    # our CLI says "val"; the official split column says "validate"
    assert {r["dicom_id"] for r in mimic_cxr._official_rows(d, "val")} == {"d2"}
    assert {r["dicom_id"] for r in mimic_cxr._official_rows(d, "train")} == {"d1", "d3", "d4"}
    assert {r["dicom_id"] for r in mimic_cxr._official_rows(d, "test")} == set()


def test_official_labels_carry_real_finding_variation(tmp_path):
    """The regression #170 is about: the deprecated gemma subset was all No Finding."""
    d = _fake_labels_dir(tmp_path)
    positives = [mimic_cxr._positive_findings(r) for r in mimic_cxr._official_rows(d, None)]
    findings = {f for p in positives for f in p}
    assert "Cardiomegaly" in findings, "a real positive finding must survive the join"
    assert findings != {"No Finding"}, "cohort must not collapse to normal-only again"
