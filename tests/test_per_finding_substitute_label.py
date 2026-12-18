"""The swapped image's label must follow the asked finding (synthetic records, no real data).

Regression for the per-finding pairs files. They are built from manifests that keep each
case's ``label`` (its full positive set) and change only the question. Until 2026-12-09
``build_pairs_for_mimic_cxr`` scored ``discordant_answer`` against the case's primary finding,
so all the per-finding records of one pair carried the same value, the one-question file's.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, replace

import pytest

from modalens.data import load_cases
from modalens.datasets.mimic_cxr import (
    CHEXPERT_LABELS,
    answer_for_finding,
    build_pairs_for_mimic_cxr,
    cacheable_pairs,
    finding_for_question,
    finding_name,
    label_positives,
    load_positives_by_image,
    question_for_finding,
    substitute_asked_label,
)
from modalens.schema import Case

FINDINGS = ("Atelectasis", "Cardiomegaly", "Edema", "Pleural Effusion", "Pneumothorax")

# Two patients, two studies each. Within a patient the two studies differ on some findings and
# agree on others, so a correct per-finding label is "yes" for some questions and "no" for others.
_STUDIES = {
    # case_id: (patient, study, positives)
    "a1": ("p1", "s101", ["Cardiomegaly", "Edema"]),
    "a2": ("p1", "s102", ["Atelectasis", "Edema", "Pneumothorax"]),
    "b1": ("p2", "s201", ["Pleural Effusion"]),
    "b2": ("p2", "s202", ["Cardiomegaly", "Pleural Effusion"]),
}


def _image_id(patient: str, study: str, case_id: str) -> str:
    return f"/data/files/p10/{patient}/{study}/{case_id}.jpg"


def _cases(finding: str | None) -> list[Case]:
    """One manifest. ``finding=None`` is the one-question design (each case's primary finding)."""
    cases = []
    for case_id, (patient, study, positives) in _STUDIES.items():
        asked = finding or positives[0]
        cases.append(
            Case(
                case_id=case_id,
                patient_id=patient,
                image_id=_image_id(patient, study, case_id),
                report="FINDINGS: text.",
                label="|".join(positives),
                question=question_for_finding(asked),
                answer=answer_for_finding(asked, positives),
            )
        )
    return cases


def _per_finding_records(explicit: bool) -> dict[str, dict[str, dict]]:
    """finding -> case_id -> pairs-file row, built the way slurm/14 builds a pairs file."""
    out = {}
    for finding in FINDINGS:
        pairs, _ = build_pairs_for_mimic_cxr(
            _cases(finding), seed=0, allow_random_fallback=False,
            finding=finding if explicit else None,
        )
        out[finding] = {p.case_id: asdict(p) for p in cacheable_pairs(pairs)}
    return out


def assert_label_follows_asked_finding(records: dict[str, dict[str, dict]], positives_by_image):
    """Fail if a pair's ``discordant_answer`` does not vary with the asked finding.

    ``records`` maps finding -> case_id -> pairs-file row for the same pairs. Whenever the
    swapped study's own labels differ between two asked findings, the stored field must differ
    too, and it must equal the swapped study's label for each asked finding.
    """
    case_ids = set.intersection(*(set(rows) for rows in records.values()))
    assert case_ids, "no pair is present under every finding"
    n_varying = 0
    for case_id in sorted(case_ids):
        expected, stored = {}, {}
        for finding, rows in records.items():
            row = rows[case_id]
            expected[finding] = answer_for_finding(
                finding, positives_by_image[row["discordant_image_id"]]
            )
            stored[finding] = row["discordant_answer"]
        if len(set(expected.values())) > 1:
            n_varying += 1
            assert len(set(stored.values())) > 1, (
                f"pair {case_id}: discordant_answer is {set(stored.values())} for every asked "
                f"finding, but the swapped study's labels differ across findings: {expected}"
            )
        assert stored == expected, f"pair {case_id}: stored {stored}, swapped study has {expected}"
    assert n_varying, "the synthetic set must contain a pair whose swapped labels vary"


def _positives_by_image() -> dict[str, list[str]]:
    return {c.image_id: label_positives(c.label) for c in _cases(None)}


@pytest.mark.parametrize("explicit", [True, False], ids=["finding-passed", "finding-from-question"])
def test_per_finding_pairs_carry_the_asked_finding_label(explicit):
    """The same four pairs under five questions: the swapped label changes with the question."""
    records = _per_finding_records(explicit)
    # the swap is the same for every finding, so the records really are "the same pair"
    for case_id in _STUDIES:
        assert len({records[f][case_id]["discordant_image_id"] for f in FINDINGS}) == 1
    assert_label_follows_asked_finding(records, _positives_by_image())


def test_the_check_rejects_a_field_copied_from_the_one_question_file():
    """What the pairs files on disk look like: one value per pair, copied to every finding."""
    base, _ = build_pairs_for_mimic_cxr(_cases(None), seed=0, allow_random_fallback=False)
    base_flag = {p.case_id: p.discordant_answer for p in base}
    stale = {
        finding: {cid: {**row, "discordant_answer": base_flag[cid]} for cid, row in rows.items()}
        for finding, rows in _per_finding_records(True).items()
    }
    with pytest.raises(AssertionError, match="for every asked finding"):
        assert_label_follows_asked_finding(stale, _positives_by_image())


def test_one_question_design_is_unchanged():
    """Each case asked its own primary finding: the question's finding is the primary finding."""
    cases = _cases(None)
    pairs, _ = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False)
    positives = _positives_by_image()
    for p in pairs:
        primary = label_positives(p.label)[0]
        assert finding_for_question(p.question) == primary
        assert p.discordant_answer == answer_for_finding(primary, positives[p.discordant_image_id])


def test_unlabelled_case_is_not_scored_even_when_a_finding_is_passed():
    cases = _cases("Edema")
    cases.append(Case(case_id="a3", patient_id="p1", image_id=_image_id("p1", "s103", "a3"),
                      report="FINDINGS: text.", label=None, question=None, answer=None))
    pairs, _ = build_pairs_for_mimic_cxr(cases, seed=0, allow_random_fallback=False, finding="Edema")
    by_id = {p.case_id: p for p in pairs}
    assert by_id["a3"].discordant_answer is None
    assert by_id["a3"] not in cacheable_pairs(pairs)


def test_finding_for_question_covers_every_question_the_module_writes():
    for finding in CHEXPERT_LABELS:
        assert finding_for_question(question_for_finding(finding)) == finding
        assert finding_for_question(
            question_for_finding(finding, template="clinical", answer_order=("no", "yes"))
        ) == finding
    assert finding_for_question("Is the heart enlarged?") is None
    assert finding_for_question(None) is None


def test_finding_name_accepts_names_and_slugs_and_rejects_the_rest():
    assert finding_name("pleural_effusion") == finding_name("Pleural Effusion") == "Pleural Effusion"
    assert finding_name("no_finding") == "No Finding"
    with pytest.raises(ValueError):
        finding_name("pleural_efusion")


def test_helper_ignores_a_stale_flag_on_pairs_and_per_trial_rows():
    """A stale ``discordant_answer`` on the record never reaches the returned label."""
    positives = _positives_by_image()
    for finding in FINDINGS:
        pairs, _ = build_pairs_for_mimic_cxr(_cases(finding), seed=0, allow_random_fallback=False)
        rows = []
        for p in pairs:
            truth = answer_for_finding(finding, positives[p.discordant_image_id])
            wrong = "no" if truth == "yes" else "yes"
            rows.append((replace(p, discordant_answer=wrong), truth))
        stale_pairs = [p for p, _ in rows]
        for index, (pair, truth) in enumerate(rows):
            assert substitute_asked_label(pair, finding, positives) == truth
            assert substitute_asked_label(asdict(pair), finding_name(finding).lower(), positives) == truth
            # a per-trial output row: no image ids, only the index of its pair
            trial = {"pair_index": index, "answer": pair.answer, "discordant_answer": "stale"}
            assert substitute_asked_label(trial, finding, positives, pairs=stale_pairs) == truth
            assert substitute_asked_label(
                trial, finding, positives, pairs=[asdict(p) for p in stale_pairs]
            ) == truth


def test_helper_raises_instead_of_guessing():
    positives = _positives_by_image()
    pairs, _ = build_pairs_for_mimic_cxr(_cases("Edema"), seed=0, allow_random_fallback=False)
    with pytest.raises(ValueError, match="pair_index"):
        substitute_asked_label({"answer": "yes"}, "Edema", positives)
    with pytest.raises(ValueError, match="pair_index"):
        substitute_asked_label({"pair_index": 0, "answer": "yes"}, "Edema", positives)
    with pytest.raises(KeyError):
        substitute_asked_label(pairs[0], "Edema", {})
    with pytest.raises(ValueError, match="CheXpert"):
        substitute_asked_label(pairs[0], "Oedema", positives)
    # a per-trial row whose original-image label contradicts the pair at that index
    flipped = "no" if pairs[0].answer == "yes" else "yes"
    with pytest.raises(ValueError, match="not aligned"):
        substitute_asked_label({"pair_index": 0, "answer": flipped}, "Edema", positives, pairs=pairs)


def test_positive_sets_round_trip_through_a_manifest(tmp_path):
    """A derived per-finding manifest carries the positive sets the helper needs."""
    path = tmp_path / "mimic_test_edema.csv"
    fields = ["case_id", "patient_id", "image_id", "report", "label", "question", "answer"]
    cases = _cases("Edema")
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for c in cases:
            writer.writerow(asdict(c))
        writer.writerow({"case_id": "a3", "patient_id": "p1", "report": "FINDINGS: text.",
                         "image_id": _image_id("p1", "s103", "a3"), "label": "",
                         "question": "", "answer": ""})
    positives = load_positives_by_image(path)
    assert positives[_image_id("p1", "s103", "a3")] == []
    assert positives == {**_positives_by_image(), _image_id("p1", "s103", "a3"): []}
    # and pairs built from the file on disk, with no finding passed, are scored on the question
    pairs, _ = build_pairs_for_mimic_cxr(load_cases(path), seed=0, allow_random_fallback=False)
    for p in cacheable_pairs(pairs):
        assert p.discordant_answer == substitute_asked_label(p, "Edema", positives)


# --- scripts/asked_label.py: the file handling the drivers share --------------------------------


def _write_tree(tmp_path, stale: bool = True):
    """pairs/ and manifests/ as the drivers expect them, with the stale flag in every pairs file."""
    import json

    (tmp_path / "pairs").mkdir()
    (tmp_path / "manifests").mkdir()
    base_cases = _cases(None)
    fields = ["case_id", "patient_id", "image_id", "report", "label", "question", "answer"]
    with (tmp_path / "manifests" / "mimic_test.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for c in base_cases:
            writer.writerow(asdict(c))
    base, _ = build_pairs_for_mimic_cxr(base_cases, seed=0, allow_random_fallback=False)
    (tmp_path / "pairs" / "mimic_test.json").write_text(json.dumps([asdict(p) for p in base]))
    flag = {p.case_id: p.discordant_answer for p in base}
    for finding in FINDINGS:
        pairs, _ = build_pairs_for_mimic_cxr(_cases(finding), seed=0, allow_random_fallback=False)
        rows = [asdict(p) for p in pairs]
        if stale:
            rows = [{**r, "discordant_answer": flag[r["case_id"]]} for r in rows]
        slug = finding.lower().replace(" ", "_")
        (tmp_path / "pairs" / f"mimic_test_{slug}.json").write_text(json.dumps(rows))
    return tmp_path / "pairs", tmp_path / "manifests" / "mimic_test.csv"


def test_driver_loaders_relabel_per_finding_files_and_leave_the_one_question_file(tmp_path):
    from scripts import asked_label

    pairs_dir, manifest = _write_tree(tmp_path)
    positives = _positives_by_image()
    assert asked_label.manifest_beside(pairs_dir, "test") == manifest
    assert asked_label.per_finding_file(pairs_dir / "mimic_test.json") is None
    assert asked_label.per_finding_file(pairs_dir / "mimic_test_seed1.json") is None
    assert asked_label.per_finding_file(pairs_dir / "mimic_test_findings_only.json") is None
    assert asked_label.per_finding_file(pairs_dir / "mimic_train_pleural_effusion.json") == (
        "train", "pleural_effusion")

    n_corrected = 0
    for finding in FINDINGS:
        path = pairs_dir / f"mimic_test_{finding.lower().replace(' ', '_')}.json"
        stored = asked_label.load_pairs(path, finding, manifest, swap_target="pair-flag")
        relabelled = asked_label.load_pairs(path, finding, manifest)
        assert relabelled == asked_label.load_pairs_auto(path)
        for old, new in zip(stored, relabelled, strict=True):
            assert new.discordant_answer == answer_for_finding(
                finding, positives[new.discordant_image_id])
            assert replace(new, discordant_answer=old.discordant_answer) == old
            n_corrected += old.discordant_answer != new.discordant_answer
        # saved per-trial rows: one finding at a time, then pooled with a finding key
        trials = [{"pair_index": i, "answer": p.answer, "discordant_answer": "stale",
                   "finding": finding} for i, p in enumerate(stored)]
        expected = [p.discordant_answer for p in relabelled]
        assert asked_label.asked_labels(trials, finding, path, manifest) == expected
        assert asked_label.asked_labels(
            [{"answer": t["answer"]} for t in trials], finding, path, manifest) == expected
        assert asked_label.asked_labels_by_row(trials, pairs_dir) == expected
    assert n_corrected, "the stale flag must differ from the asked label somewhere"

    base = asked_label.load_pairs_auto(pairs_dir / "mimic_test.json")
    assert [asdict(p) for p in base] == asked_label.read_pair_rows(pairs_dir / "mimic_test.json")
    with pytest.raises(ValueError, match="swap_target"):
        asked_label.load_pairs(path, "Edema", manifest, swap_target="primary")
