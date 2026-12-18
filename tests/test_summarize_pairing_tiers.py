"""#455: the decisive split must be scored on the finding the question actually asked.

@maximinl's review is the reason this file exists. The pairs record's ``discordant_answer``
is NOT finding specific: the same case carries "yes" in the fracture pairs file and in the
atelectasis one, and fracture reports 1319 "decisive" pairs against 93 gold-yes cases, which
no true fracture-status change can produce. It tracks the swapped image's primary CheXpert
label changing. Pairing it with the finding-specific ``answer`` compares two different things,
so the first version of this analysis split the cohort on a quantity that was not decisiveness.

These tests pin the corrected source (the asked finding's own manifest) and, deliberately, the
case where the two definitions disagree, so the defect cannot come back silently.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "summarize_pairing_tiers", ROOT / "scripts" / "summarize_pairing_tiers.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def _manifest(dirpath: Path, finding: str, rows: list[tuple[str, str]]) -> None:
    (dirpath / "manifests").mkdir(parents=True, exist_ok=True)
    path = dirpath / "manifests" / f"mimic_test_{finding}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case_id", "image_id", "answer"])
        w.writeheader()
        for image_id, answer in rows:
            w.writerow({"case_id": f"c-{image_id}", "image_id": image_id, "answer": answer})


def _store(dirpath: Path, finding: str, case_ids: list[str], ignoring: list[bool]) -> None:
    (dirpath / "stores").mkdir(parents=True, exist_ok=True)
    n, n_layers = len(case_ids), 3
    con = np.zeros((n, n_layers, 2), dtype=np.float32)
    dis = np.zeros((n, n_layers, 2), dtype=np.float32)
    for i, ign in enumerate(ignoring):
        con[i, :] = [0.9, 0.1]
        dis[i, :] = [0.9, 0.1] if ign else [0.1, 0.9]
    np.savez(dirpath / "stores" / f"perfinding_{finding}_test_n{n}_27b.npz",
             case_ids=np.array(case_ids, dtype=object), concordant=con, discordant=dis,
             answer_labels=np.array(["yes", "no"], dtype=object))


def _pairs(dirpath: Path, finding: str, rows: list[dict]) -> None:
    (dirpath / "pairs").mkdir(parents=True, exist_ok=True)
    (dirpath / "pairs" / f"mimic_test_{finding}.json").write_text(json.dumps(rows))


def test_gold_comes_from_the_asked_findings_own_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "WORK", tmp_path)
    _manifest(tmp_path, "fracture", [("img-a", "yes"), ("img-b", "no"), ("img-c", "")])
    gold = mod.asked_finding_gold("fracture", "test")
    assert gold == {"img-a": "yes", "img-b": "no"}
    # a blank answer is "no ground truth for this image", never a negative
    assert "img-c" not in gold


def test_a_missing_manifest_yields_no_gold_rather_than_guessing(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "WORK", tmp_path)
    assert mod.asked_finding_gold("fracture", "test") == {}


def test_the_two_definitions_are_reported_separately_when_they_disagree(tmp_path, monkeypatch):
    """The exact shape of the defect: primary-label change says decisive, the asked finding says not.

    Case 1 is the one @maximinl described. Its swapped image differs in PRIMARY label, so the
    pairs record calls it decisive, but both images are negative for the asked finding, so the
    answer to the question asked does not change and an unchanged model answer is correct.
    """
    monkeypatch.setattr(mod, "WORK", tmp_path)
    _manifest(tmp_path, "fracture", [("img-1", "no"), ("img-2", "no"),
                                     ("img-3", "no"), ("img-4", "yes")])
    _pairs(tmp_path, "fracture", [
        # asked finding unchanged (no -> no) but the pairs record says the answer changed
        {"case_id": "k1", "answer": "no", "discordant_answer": "yes",
         "discordant_image_id": "img-2", "swap_source": "same_patient"},
        # asked finding genuinely changes (no -> yes), and the record happens to agree
        {"case_id": "k2", "answer": "no", "discordant_answer": "yes",
         "discordant_image_id": "img-4", "swap_source": "same_patient"},
    ])
    _store(tmp_path, "fracture", ["k1", "k2"], [True, True])

    r = mod.summarize_one("fracture", "test", "27b", 2)
    assert r["decisive"]["n"] == 1                 # only k2 is really decisive
    assert r["non_decisive"]["n"] == 1             # k1 is not, whatever the record says
    assert r["superseded_pairs_record_decisive"]["n"] == 2   # the old split called both decisive
    assert r["decisiveness_source"].startswith("per-finding manifest")


def test_a_swap_image_absent_from_the_manifest_is_unscorable_not_non_decisive(tmp_path,
                                                                              monkeypatch):
    monkeypatch.setattr(mod, "WORK", tmp_path)
    _manifest(tmp_path, "fracture", [("img-1", "no")])
    _pairs(tmp_path, "fracture", [
        {"case_id": "k1", "answer": "no", "discordant_answer": "no",
         "discordant_image_id": "img-missing", "swap_source": "same_patient"},
    ])
    _store(tmp_path, "fracture", ["k1"], [True])
    r = mod.summarize_one("fracture", "test", "27b", 1)
    assert r["n_unscorable_decisiveness"] == 1
    assert r["decisive"]["n"] == 0 and r["non_decisive"]["n"] == 0
    assert r["overall"]["n"] == 1                  # still counted in the overall rate


def test_the_tier_split_is_still_reported_and_is_not_the_decisive_split(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "WORK", tmp_path)
    _manifest(tmp_path, "fracture", [("img-1", "no"), ("img-2", "yes")])
    _pairs(tmp_path, "fracture", [
        {"case_id": "k1", "answer": "no", "discordant_answer": "yes",
         "discordant_image_id": "img-2", "swap_source": "same_patient"},
        {"case_id": "k2", "answer": "no", "discordant_answer": "no",
         "discordant_image_id": "img-1", "swap_source": "different_label"},
    ])
    _store(tmp_path, "fracture", ["k1", "k2"], [True, False])
    r = mod.summarize_one("fracture", "test", "27b", 2)
    assert r["tiers"] == {"same_patient": 1, "different_label": 1}
    # the same_patient tier holds the decisive case here, which is the point: the tier does
    # not encode decisiveness in either direction
    assert r["same_patient_decisive"]["n"] == 1


def test_rate_helper_returns_no_rate_for_an_empty_subset():
    empty = mod._rate(np.zeros(3, dtype=bool), np.ones(3, dtype=bool))
    assert empty["n"] == 0 and empty["rate"] is None
