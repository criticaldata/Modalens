#!/usr/bin/env python3
"""Validate a ProbMed decisive cross-image result before it can be quoted.

This is intentionally stricter than the generic run-record schema.  The generic schema checks
shape; this gate checks the ProbMed-specific evidence contract as well: every retained source has
an auditable opposite-answer partner, the summary cannot expose the case-level p-value under the
shared primary key, committed artifact hashes match, and the producing commit contains the runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID_RE = re.compile(
    r"^[0-9]{8}T[0-9]{6}Z-[a-z0-9-]+-[a-z0-9-]+-[0-9a-f]{7,12}-seed[0-9]+$"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _generic_schema_errors(record: dict) -> list[str]:
    from make_run_bundle import validate_run_record

    return validate_run_record(record)


def _checksum_errors(result_dir: Path) -> list[str]:
    path = result_dir / "checksums.sha256"
    if not path.is_file():
        return ["missing checksums.sha256"]
    errors: list[str] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            expected, raw_name = line.split("  ", 1)
        except ValueError:
            errors.append(f"malformed checksum line: {line!r}")
            continue
        target = Path(raw_name)
        if not target.is_absolute():
            target = result_dir / target
        if not target.is_file():
            # Large stores are allowed to remain on project storage and are marked
            # committed=false in run.json; their absence from a checkout is not a hash failure.
            continue
        actual = _sha256(target)
        if actual != expected:
            errors.append(f"checksum mismatch for {raw_name}: {actual} != {expected}")
    return errors


def _producer_errors(record: dict, repo_root: Path) -> list[str]:
    errors: list[str] = []
    commit = record.get("git_commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", str(commit)):
        return errors  # the generic schema error is more direct
    exists = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if exists.returncode:
        errors.append(f"git_commit is not present in the repository: {commit}")
        return errors
    producer = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}:scripts/run_probmed_imageswap_commitment.py"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if producer.returncode:
        errors.append(
            "git_commit does not contain scripts/run_probmed_imageswap_commitment.py; "
            "the record cannot be reproduced from the cited source"
        )
    run_id = str(record.get("run_id", ""))
    if RUN_ID_RE.fullmatch(run_id):
        short_sha = run_id.rsplit("-", 2)[-2]
        if not commit.startswith(short_sha):
            errors.append(f"run_id short SHA {short_sha!r} does not match git_commit")
    return errors


def _artifact_errors(record: dict, result_dir: Path) -> list[str]:
    errors: list[str] = []
    artifacts = record.get("artifacts", [])
    if not isinstance(artifacts, list):
        return ["record artifacts must be a list"]
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            errors.append("artifact entry must be an object")
            continue
        if not artifact.get("committed"):
            continue
        raw_path = artifact.get("path")
        if not isinstance(raw_path, str):
            continue
        path = Path(raw_path)
        if not path.is_absolute():
            path = result_dir / path
        if not path.is_file():
            errors.append(f"committed artifact is absent: {raw_path}")
            continue
        if artifact.get("size_bytes") != path.stat().st_size:
            errors.append(f"size mismatch for committed artifact: {raw_path}")
        if artifact.get("sha256") != _sha256(path):
            errors.append(f"artifact hash mismatch for committed artifact: {raw_path}")
    return errors


def _crossimage_errors(record: dict, result_dir: Path) -> list[str]:
    pairing_path = result_dir / "probmed_swap_pairing.json"
    summary_path = result_dir / "metrics" / "summary.json"
    analysis_path = result_dir / "probmed_crossimage_analysis.json"
    errors: list[str] = []
    if not pairing_path.is_file():
        return ["missing ProbMed decisive pairing artifact"]
    if not summary_path.is_file():
        errors.append("missing metrics/summary.json")
    if not analysis_path.is_file():
        errors.append("missing probmed_crossimage_analysis.json")

    try:
        pairing = json.loads(pairing_path.read_text())
    except json.JSONDecodeError as exc:
        return [f"invalid ProbMed pairing JSON: {exc}"]
    if not isinstance(pairing, dict):
        return ["ProbMed pairing artifact must be an object"]
    records = pairing.get("partner_records")
    if not isinstance(records, dict) or not records:
        errors.append("pairing artifact has no partner_records")
        return errors
    source_side = pairing.get("source_question_side")
    if source_side not in {"gt", "adversarial"}:
        errors.append("pairing artifact lacks a valid source_question_side")
    concordance = pairing.get("question_swap_concordance")
    if not isinstance(concordance, dict):
        errors.append("pairing artifact lacks question_swap_concordance status")
    else:
        agreement_rate = concordance.get("agreement_rate")
        status = concordance.get("status")
        if concordance.get("agreement_definition") != "final_layer_argmax":
            errors.append("question_swap_concordance lacks the final-layer agreement definition")
        if status not in {"not_estimated_in_this_cross_image_run", "estimated"}:
            errors.append("question_swap_concordance has an unrecognised status")
        if agreement_rate is None:
            if status != "not_estimated_in_this_cross_image_run":
                errors.append("null question_swap_concordance must be marked not_estimated")
        elif (
            not _is_number(agreement_rate)
            or not 0.0 <= float(agreement_rate) <= 1.0
            or status != "estimated"
        ):
            errors.append("question_swap_concordance agreement_rate/status is inconsistent")
        if status == "estimated":
            n_compared = concordance.get("n_compared")
            mismatches = concordance.get("n_final_mismatches")
            if not isinstance(n_compared, int) or isinstance(n_compared, bool) or n_compared <= 0:
                errors.append("estimated question_swap_concordance lacks a positive n_compared")
            if not isinstance(mismatches, int) or isinstance(mismatches, bool) or mismatches < 0:
                errors.append(
                    "estimated question_swap_concordance lacks a non-negative mismatch count"
                )
            elif isinstance(n_compared, int) and not isinstance(n_compared, bool):
                if mismatches > n_compared:
                    errors.append("question_swap_concordance mismatches exceed n_compared")
                elif _is_number(agreement_rate) and abs(
                    float(agreement_rate) - (1.0 - mismatches / n_compared)
                ) > 1e-9:
                    errors.append(
                        "question_swap_concordance agreement_rate disagrees with mismatches"
                    )
    counts = {
        key: pairing.get(key)
        for key in ("n_requested", "n_used", "n_excluded_no_decisive_partner")
    }
    if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
               for value in counts.values()):
        errors.append("pairing requested/used/excluded counts must be non-negative integers")
    elif counts["n_requested"] != counts["n_used"] + counts[
        "n_excluded_no_decisive_partner"
    ]:
        errors.append("pairing requested count does not equal used plus excluded")
    if isinstance(counts["n_used"], int) and counts["n_used"] != len(records):
        errors.append("pairing n_used does not equal the number of partner_records")
    if pairing.get("n_self_pairs") != 0:
        errors.append("pairing artifact reports self-pairs")
    if pairing.get("n_same_group_pairs") != 0:
        errors.append("pairing artifact reports same-group pairs")
    partner_images = set()
    for case_id, item in records.items():
        if not isinstance(item, dict):
            errors.append(f"partner record must be an object: {case_id}")
            continue
        if item.get("source_case_id") != case_id:
            errors.append(f"partner record key mismatch: {case_id}")
        if item.get("partner_case_id") in (None, "", case_id):
            errors.append(f"partner case id is missing or self-referential: {case_id}")
        source_polarity = item.get("source_polarity")
        partner_polarity = item.get("partner_polarity")
        if source_polarity not in {"gt", "adversarial"}:
            errors.append(f"invalid source polarity: {case_id}")
        elif source_polarity != source_side:
            errors.append(f"source polarity does not match declared source side: {case_id}")
        elif partner_polarity != ("adversarial" if source_polarity == "gt" else "gt"):
            errors.append(f"partner polarity is not the complement: {case_id}")
        if item.get("source_image_group") == item.get("partner_image_group"):
            errors.append(f"same-group partner: {case_id}")
        if item.get("source_image_id") == item.get("partner_image_id"):
            errors.append(f"self-pair: {case_id}")
        partner_image = item.get("partner_image_id")
        if isinstance(partner_image, str):
            partner_images.add(partner_image)
        expected_source = "yes" if source_polarity == "gt" else "no"
        expected_partner = "no" if source_polarity == "gt" else "yes"
        if item.get("source_answer") != expected_source:
            errors.append(f"source answer does not match polarity: {case_id}")
        if item.get("partner_answer") != expected_partner:
            errors.append(f"partner answer does not match polarity: {case_id}")
        if item.get("expected_source_answer") != expected_source:
            errors.append(f"stored expected source answer is inconsistent: {case_id}")
        if item.get("expected_partner_answer") != expected_partner:
            errors.append(f"stored expected partner answer is inconsistent: {case_id}")
        if not isinstance(item.get("normalized_question"), str) or not item[
            "normalized_question"
        ].strip():
            errors.append(f"partner record lacks normalized question: {case_id}")
        if item.get("decisive_partner_verified") is not True:
            errors.append(f"unverified decisive partner: {case_id}")
    if pairing.get("n_distinct_partner_images") != len(partner_images):
        errors.append("pairing distinct partner-image count is inconsistent")

    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        test = summary.get("earlier_commitment_test")
        if not isinstance(test, dict):
            errors.append(
                "summary earlier_commitment_test must carry a structured non-numeric p_less "
                "for this terminally saturated diagnostic"
            )
        elif test.get("p_less") is not None:
            errors.append(
                "summary earlier_commitment_test must carry a structured non-numeric p_less "
                "for this terminally saturated diagnostic"
            )
        if not isinstance(test, dict) or test.get("verdict") != "not_a_median_separation_result":
            errors.append("summary lacks the non-median-separation verdict")
    if analysis_path.is_file():
        analysis = json.loads(analysis_path.read_text())
        if analysis.get("analysis") != "probmed-crossimage-commitment-v1":
            errors.append("unexpected ProbMed cross-image analysis version")
        if not isinstance(analysis.get("case_level_mann_whitney"), dict):
            errors.append("analysis sidecar does not preserve the case-level test")
    return errors


def validate_probmed_record(record_path: str | Path, repo_root: str | Path = ROOT) -> list[str]:
    """Return all generic and ProbMed-specific validation errors."""
    path = Path(record_path)
    if not path.is_file():
        return [f"record not found: {path}"]
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return [f"invalid JSON: {exc}"]
    if not isinstance(record, dict):
        return ["run record must be a JSON object"]
    result_dir = path.parent
    errors = _generic_schema_errors(record)
    errors.extend(_artifact_errors(record, result_dir))
    errors.extend(_checksum_errors(result_dir))
    errors.extend(_producer_errors(record, Path(repo_root)))
    errors.extend(_crossimage_errors(record, result_dir))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args()
    errors = validate_probmed_record(args.record, args.repo_root)
    if errors:
        print("INVALID ProbMed record:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"VALID ProbMed record: {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
