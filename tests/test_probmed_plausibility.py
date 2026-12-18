"""Contracts for the ProbMed premise-plausibility review sheet."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_review_sheet_has_stable_identifiers_and_family_balance(tmp_path):
    raw = tmp_path / "test.json"
    rows = []
    families = ("modality", "body_part", "entity", "grounding")
    for family_index, family in enumerate(families):
        for row_index in range(4):
            rows.append({
                "id": family_index,
                "image": f"probmed/{family}-{row_index}.png",
                "image_type": "ct scan_abdomen",
                "qa_type": f"{family}_hallu_{row_index}",
                "question": f"Is there a {family} finding {row_index}?",
                "answer": "no",
            })
    raw.write_text(json.dumps(rows))
    proxy = tmp_path / "proxy.json"
    sheet = tmp_path / "review.csv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "probmed_plausibility.py"),
            "--raw",
            str(raw),
            "--out",
            str(proxy),
            "--sample-csv",
            str(sheet),
            "--sample-n",
            "8",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with sheet.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert len({row["review_row_id"] for row in rows}) == 8
    assert len({row["case_id"] for row in rows}) == 8
    assert {row["family"] for row in rows} == set(families)
    assert all(row["HUMAN_plausible_yes_no"] == "" for row in rows)
    assert all(row["HUMAN_notes"] == "" for row in rows)
    assert all(row["expected_answer"] == "no" for row in rows)
