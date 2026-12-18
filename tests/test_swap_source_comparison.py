"""PR #393: the same-patient vs cross-patient driver reports decisiveness and a real test.

Shape tests on hand-built readouts, per CONTRIBUTING section 3. Three things are pinned:
the per-case audit rows carry the fields the review asked for (swap_source, flipped,
answer, discordant_answer, decisive, the commitment fields); the per-tier summary splits
the flip rate by decisiveness (#453) and names Fisher's exact test for the tier contrast
instead of reading two Wilson intervals off each other; and a pairs/store mismatch is a
hard error, not a silent join.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from modalens.cache import ReadoutStore
from modalens.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_mimic_swap_source_comparison", ROOT / "scripts" / "run_mimic_swap_source_comparison.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

YES, NO = [3.0, -3.0], [-3.0, 3.0]


def _store() -> ReadoutStore:
    """Five cases over four layers and two answers.

    a: same_patient, decisive, flips and stays apart (commitment enters at n_layers)
    b: same_patient, non-decisive, identical trajectories (never diverged)
    c: same_patient, decisive, diverges at layer 0 then reconverges (commitment layer 1)
    d: different_label, decisive, flips
    e: different_label, no discordant_answer on the record, never diverged
    """
    con = [[YES] * 4, [YES] * 4, [YES] * 4, [NO] * 4, [NO] * 4]
    dis = [[NO] * 4, [YES] * 4, [NO, YES, YES, YES], [YES] * 4, [NO] * 4]
    return ReadoutStore(
        case_ids=["a", "b", "c", "d", "e"],
        concordant=np.array(con, dtype=float),
        discordant=np.array(dis, dtype=float),
        answer_labels=["yes", "no"],
        readout_method="logit_lens",
    )


def _records() -> list[dict]:
    return [
        {"case_id": "a", "swap_source": "same_patient", "answer": "yes", "discordant_answer": "no"},
        {"case_id": "b", "swap_source": "same_patient", "answer": "yes", "discordant_answer": "yes"},
        {"case_id": "c", "swap_source": "same_patient", "answer": "yes", "discordant_answer": "no"},
        {"case_id": "d", "swap_source": "different_label", "answer": "no", "discordant_answer": "yes"},
        {"case_id": "e", "swap_source": "different_label", "answer": "no"},
    ]


def test_per_case_rows_carry_the_audit_fields():
    rows, trajectories = mod.per_case_rows(_store(), mod.pair_records_by_case(_records()))
    assert [r["case_id"] for r in rows] == ["a", "b", "c", "d", "e"]
    assert len(trajectories) == 5
    by_id = {r["case_id"]: r for r in rows}
    assert by_id["a"] == {
        "case_id": "a", "swap_source": "same_patient", "flipped": True, "image_ignoring": False,
        "answer": "yes", "discordant_answer": "no", "decisive": True, "commitment_layer": None,
        "commitment_layer_used": 4, "never_diverged": False, "n_layers": 4,
    }
    assert by_id["b"]["never_diverged"] and by_id["b"]["commitment_layer_used"] is None
    assert by_id["b"]["decisive"] is False and not by_id["b"]["flipped"]
    assert by_id["c"]["commitment_layer"] == 1 and by_id["c"]["commitment_layer_used"] == 1
    assert not by_id["c"]["flipped"] and by_id["c"]["decisive"] is True
    assert by_id["d"]["flipped"] and by_id["d"]["decisive"] is True
    assert by_id["e"]["decisive"] is None and by_id["e"]["discordant_answer"] is None
    for row in rows:
        assert set(row) == {
            "case_id", "swap_source", "flipped", "image_ignoring", "answer", "discordant_answer",
            "decisive", "commitment_layer", "commitment_layer_used", "never_diverged", "n_layers",
        }


def test_summary_splits_flip_rate_by_decisiveness_and_tests_the_contrast():
    rows, trajectories = mod.per_case_rows(_store(), mod.pair_records_by_case(_records()))
    result = mod.summarize(rows, trajectories)
    assert result["n_cases"] == 5
    same, diff = result["per_tier"]["same_patient"], result["per_tier"]["different_label"]

    assert (same["n"], same["n_flips"], same["flip_rate"]) == (3, 1, pytest.approx(1 / 3))
    assert (same["n_decisive"], same["n_non_decisive"], same["n_unscorable"]) == (2, 1, 0)
    assert (same["n_flips_decisive"], same["flip_rate_decisive"]) == (1, pytest.approx(0.5))
    assert same["n_never_diverged"] == 1 and same["never_diverged_rate"] == pytest.approx(1 / 3)
    # diverged cases only: a enters at n_layers=4, c at 1; b is excluded (#241)
    assert same["median_commitment_layer"] == pytest.approx(2.5)

    assert (diff["n"], diff["n_flips"], diff["flip_rate"]) == (2, 1, pytest.approx(0.5))
    assert (diff["n_decisive"], diff["n_non_decisive"], diff["n_unscorable"]) == (1, 0, 1)
    assert (diff["n_flips_decisive"], diff["flip_rate_decisive"]) == (1, pytest.approx(1.0))
    assert diff["median_commitment_layer"] == pytest.approx(4.0)
    assert result["commitment_median_spread"] == pytest.approx(1.5)

    contrast = result["tier_contrast"]
    assert contrast["tiers"] == ["same_patient", "different_label"]
    assert contrast["flips_fisher_exact_p"] == pytest.approx(fisher_exact(1, 2, 1, 1))
    assert contrast["decisive_flips_fisher_exact_p"] == pytest.approx(fisher_exact(1, 1, 1, 0))
    assert contrast["never_diverged_fisher_exact_p"] == pytest.approx(fisher_exact(1, 2, 1, 1))
    for key in ("flips_fisher_exact_p", "decisive_flips_fisher_exact_p", "never_diverged_fisher_exact_p"):
        assert 0.0 <= contrast[key] <= 1.0


def test_a_tier_with_no_decisive_swaps_reports_none_not_zero():
    records = [dict(r, discordant_answer=r["answer"]) for r in _records()]
    rows, trajectories = mod.per_case_rows(_store(), mod.pair_records_by_case(records))
    result = mod.summarize(rows, trajectories)
    same = result["per_tier"]["same_patient"]
    assert same["n_decisive"] == 0 and same["flip_rate_decisive"] is None
    assert same["flip_rate_decisive_ci95"] is None
    assert result["tier_contrast"]["decisive_flips_fisher_exact_p"] is None
    assert result["tier_contrast"]["flips_fisher_exact_p"] is not None


def test_pairs_and_store_must_agree_exactly():
    store = _store()
    with pytest.raises(SystemExit, match="missing store case_id: e"):
        mod.per_case_rows(store, mod.pair_records_by_case(_records()[:4]))
    with pytest.raises(SystemExit, match="duplicate case_id"):
        mod.pair_records_by_case(_records() + [_records()[0]])
    with pytest.raises(SystemExit, match="case_id and swap_source"):
        mod.pair_records_by_case([{"case_id": "a"}])
    # numpy scalar ids in the store still join on the string key
    store.case_ids = [np.str_("a"), "b", "c", "d", "e"]
    rows, _ = mod.per_case_rows(store, mod.pair_records_by_case(_records()))
    assert rows[0]["case_id"] == "a"


def test_main_writes_summary_and_per_case_beside_it(tmp_path, monkeypatch):
    store_path = _store().save(tmp_path / "store.npz")
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(json.dumps(_records()))
    out = tmp_path / "metrics" / "summary.json"
    monkeypatch.setattr(sys, "argv", [
        "run_mimic_swap_source_comparison.py", "--pairs", str(pairs_path),
        "--store", str(store_path), "--out", str(out)])
    mod.main()
    summary = json.loads(out.read_text())
    assert summary["per_case_artifact"] == "per_case.json"
    per_case = json.loads((tmp_path / "metrics" / "per_case.json").read_text())
    assert [r["case_id"] for r in per_case] == ["a", "b", "c", "d", "e"]
    assert summary["per_tier"]["same_patient"]["n_flips"] == 1
    assert "report" not in per_case[0]
