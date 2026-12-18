"""#453: the pairing tiers are recorded, and decisiveness is not the tier.

Two things are pinned here. First, ``make_run_bundle`` derives the tier counts from the pairs
file it already hashes, so no caller has to remember to pass them and no lane can silently
drop them again. Second, the property that makes the tier the wrong decisiveness proxy on
MIMIC: ``build_pairs`` returns ``same_patient`` whether or not the swapped image changes the
label, because the same-patient branch only PREFERS a different-label candidate and falls back
to any sibling image. A test that asserted "same_patient means non-decisive" would encode the
misreading the issue was filed on.
"""
from __future__ import annotations

import importlib.util
import json
import pytest
from pathlib import Path

from modalens.pairing import build_pairs
from modalens.schema import Case

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "make_run_bundle", ROOT / "scripts" / "make_run_bundle.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _case(cid: str, patient: str, label: str) -> Case:
    return Case(case_id=cid, patient_id=patient, image_id=f"img-{cid}", report="r",
                question="q?", answer="yes", label=label)


def _pairs_file(tmp_path: Path, sources: list[str]) -> Path:
    rows = [{"case_id": str(i), "swap_source": s} for i, s in enumerate(sources)]
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(rows))
    return path


def test_tier_counts_are_derived_from_the_pairs_file(tmp_path):
    path = _pairs_file(tmp_path, ["same_patient", "same_patient", "different_label"])
    assert mod.pairing_tiers(path) == {
        "same_patient": 2, "different_label": 1, "random": 0}


def test_a_pairs_file_without_swap_source_records_nothing(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([{"case_id": "a"}, {"case_id": "b"}]))
    assert mod.pairing_tiers(path) is None


def test_an_unreadable_pairs_file_does_not_crash_the_bundle(tmp_path):
    path = tmp_path / "missing.json"
    assert mod.pairing_tiers(path) is None


def test_the_validator_accepts_tier_counts_and_rejects_bad_ones():
    """Since #442 the validator delegates to schemas/run.schema.json, so it needs jsonschema.

    Skipped with a named reason rather than left to fail where the package is absent, which
    is the #439 lesson: a test that cannot run should say so, not take the suite from running
    to red. Note main's own tests/test_run_records.py does NOT guard this and fails outright
    in a jsonschema-less environment; that is pre-existing and tracked in #457, not this PR's
    to fix.
    """
    pytest.importorskip("jsonschema", reason="run-record validation needs jsonschema (#442)")

    # exercise the validator's tier rules directly; the other keys have their own tests
    base = {"dataset": {"pairing_tiers": {"same_patient": 3}}}
    assert not [e for e in mod.validate_run_record(base) if "pairing_tiers" in e]
    bad = {"dataset": {"pairing_tiers": {"same_patient": -1}}}
    assert [e for e in mod.validate_run_record(bad) if "pairing_tiers" in e]
    bad_type = {"dataset": {"pairing_tiers": {"same_patient": "3"}}}
    assert [e for e in mod.validate_run_record(bad_type) if "pairing_tiers" in e]
    empty = {"dataset": {"pairing_tiers": {}}}
    assert [e for e in mod.validate_run_record(empty) if "pairing_tiers" in e]


def test_same_patient_tier_covers_decisive_and_non_decisive_swaps():
    """The reason the tier cannot be read as the decisive/non-decisive split."""
    # one patient, three images, two sharing the case's own label
    decisive = [_case("a", "p1", "Edema"), _case("b", "p1", "Pneumonia")]
    pairs, report = build_pairs(decisive, seed=0)
    assert {p.swap_source for p in pairs} == {"same_patient"}
    assert report.n_same_patient == 2

    non_decisive = [_case("c", "p2", "Edema"), _case("d", "p2", "Edema")]
    pairs, report = build_pairs(non_decisive, seed=0)
    assert {p.swap_source for p in pairs} == {"same_patient"}
    assert report.n_same_patient == 2
