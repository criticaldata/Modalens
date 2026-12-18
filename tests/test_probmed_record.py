"""The ProbMed-specific result gate stays stricter than the generic JSON schema."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_probmed_record", ROOT / "scripts" / "validate_probmed_record.py"
)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


def _write_contract(tmp_path: Path) -> Path:
    result = tmp_path / "result"
    (result / "metrics").mkdir(parents=True)
    pairing = {
        "n_requested": 1,
        "n_used": 1,
        "n_excluded_no_decisive_partner": 0,
        "n_self_pairs": 0,
        "n_same_group_pairs": 0,
        "n_distinct_partner_images": 1,
        "source_question_side": "gt",
        "question_swap_concordance": {
            "agreement_rate": None,
            "agreement_definition": "final_layer_argmax",
            "status": "not_estimated_in_this_cross_image_run",
        },
        "partner_records": {
            "p1::entity_gt_0#0": {
                "source_case_id": "p1::entity_gt_0#0",
                "partner_case_id": "p2::entity_hallu_0#1",
                "source_image_id": "/p1.png",
                "partner_image_id": "/p2.png",
                "source_image_group": "p1",
                "partner_image_group": "p2",
                "source_polarity": "gt",
                "partner_polarity": "adversarial",
                "source_answer": "yes",
                "partner_answer": "no",
                "expected_source_answer": "yes",
                "expected_partner_answer": "no",
                "normalized_question": "does the scan show an opacity",
                "decisive_partner_verified": True,
            }
        },
    }
    (result / "probmed_swap_pairing.json").write_text(json.dumps(pairing))
    (result / "metrics" / "summary.json").write_text(json.dumps({
        "earlier_commitment_test": {
            "u": 10.0,
            "p_less": None,
            "verdict": "not_a_median_separation_result",
        }
    }))
    (result / "probmed_crossimage_analysis.json").write_text(json.dumps({
        "analysis": "probmed-crossimage-commitment-v1",
        "case_level_mann_whitney": {"p_less": 0.01},
    }))
    return result


def test_crossimage_contract_accepts_verified_opposite_pair(tmp_path):
    result = _write_contract(tmp_path)
    assert validator._crossimage_errors({}, result) == []


def test_crossimage_contract_rejects_numeric_shared_primary_p(tmp_path):
    result = _write_contract(tmp_path)
    summary = json.loads((result / "metrics" / "summary.json").read_text())
    summary["earlier_commitment_test"]["p_less"] = 0.001
    (result / "metrics" / "summary.json").write_text(json.dumps(summary))
    errors = validator._crossimage_errors({}, result)
    assert any("non-numeric p_less" in error for error in errors)


def test_crossimage_contract_rejects_same_group_pair(tmp_path):
    result = _write_contract(tmp_path)
    pairing_path = result / "probmed_swap_pairing.json"
    pairing = json.loads(pairing_path.read_text())
    pairing["partner_records"]["p1::entity_gt_0#0"]["partner_image_group"] = "p1"
    pairing_path.write_text(json.dumps(pairing))
    errors = validator._crossimage_errors({}, result)
    assert any("same-group partner" in error for error in errors)


def test_crossimage_contract_rejects_missing_concordance_metadata(tmp_path):
    result = _write_contract(tmp_path)
    pairing_path = result / "probmed_swap_pairing.json"
    pairing = json.loads(pairing_path.read_text())
    pairing.pop("question_swap_concordance")
    pairing_path.write_text(json.dumps(pairing))
    errors = validator._crossimage_errors({}, result)
    assert any("question_swap_concordance" in error for error in errors)


def test_crossimage_contract_rejects_polarity_answer_mismatch(tmp_path):
    result = _write_contract(tmp_path)
    pairing_path = result / "probmed_swap_pairing.json"
    pairing = json.loads(pairing_path.read_text())
    item = pairing["partner_records"]["p1::entity_gt_0#0"]
    item["partner_answer"] = "yes"
    pairing_path.write_text(json.dumps(pairing))
    errors = validator._crossimage_errors({}, result)
    assert any("partner answer does not match polarity" in error for error in errors)


def test_crossimage_contract_rejects_inconsistent_concordance_counts(tmp_path):
    result = _write_contract(tmp_path)
    pairing_path = result / "probmed_swap_pairing.json"
    pairing = json.loads(pairing_path.read_text())
    pairing["question_swap_concordance"] = {
        "agreement_rate": 1.0,
        "status": "estimated",
        "n_compared": 2,
        "n_final_mismatches": 1,
    }
    pairing_path.write_text(json.dumps(pairing))
    errors = validator._crossimage_errors({}, result)
    assert any("agreement_rate disagrees" in error for error in errors)


def test_crossimage_contract_rejects_malformed_pairing_json_without_raising(tmp_path):
    result = _write_contract(tmp_path)
    (result / "probmed_swap_pairing.json").write_text("{not-json")
    errors = validator._crossimage_errors({}, result)
    assert any("invalid ProbMed pairing JSON" in error for error in errors)


def test_crossimage_contract_rejects_non_object_partner_record_without_raising(tmp_path):
    result = _write_contract(tmp_path)
    pairing_path = result / "probmed_swap_pairing.json"
    pairing = json.loads(pairing_path.read_text())
    pairing["partner_records"]["p1::entity_gt_0#0"] = "malformed"
    pairing_path.write_text(json.dumps(pairing))
    errors = validator._crossimage_errors({}, result)
    assert any("partner record must be an object" in error for error in errors)


def test_artifact_contract_rejects_non_list_artifacts_without_raising(tmp_path):
    result = _write_contract(tmp_path)
    errors = validator._artifact_errors({"artifacts": {"path": "run.json"}}, result)
    assert errors == ["record artifacts must be a list"]
