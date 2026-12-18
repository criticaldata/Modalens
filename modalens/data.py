"""Load real cases from a dataset manifest (DA-01).

A manifest is a CSV or JSONL with one row per case and the columns:
    case_id, patient_id, image_id, report[, label, question, answer]

This is deliberately format-only: it reads whatever manifest the ingestion step writes
for MIMIC-CXR / ProbMed / VQA-RAD on the GPU box. No synthetic generation lives here;
the pipeline is exercised on real manifests.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .schema import Case

REQUIRED = ("case_id", "patient_id", "image_id", "report")
FIELDNAMES = ("case_id", "patient_id", "image_id", "report", "label", "question", "answer")


def _to_case(row: dict) -> Case:
    missing = [c for c in REQUIRED if c not in row or row[c] in (None, "")]
    if missing:
        raise ValueError(f"manifest row missing required fields {missing}: {row}")
    label = row.get("label") or None
    question = row.get("question") or None
    answer = row.get("answer") or None
    return Case(
        case_id=str(row["case_id"]),
        patient_id=str(row["patient_id"]),
        image_id=str(row["image_id"]),
        report=str(row["report"]),
        label=str(label) if label is not None else None,
        question=str(question) if question is not None else None,
        answer=str(answer) if answer is not None else None,
    )


def write_manifest(cases: list[Case], out_path: str | Path) -> Path:
    """Write cases to a shared ``.csv`` manifest (the inverse of :func:`load_cases`).

    Per-dataset adapters (``modalens.datasets.*``) build ``list[Case]`` from their raw
    layout and call this, so every dataset lands in the exact same schema the rest of the
    pipeline consumes. Columns: case_id, patient_id, image_id, report, label, question,
    answer. ``question``/``answer`` are blank unless a dataset sets them explicitly (issue
    #131 / GL-06 #74); a blank ``question`` means ``report`` doubles as the question.
    """
    path = Path(out_path)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(FIELDNAMES))
        w.writeheader()
        for c in cases:
            w.writerow({
                "case_id": c.case_id, "patient_id": c.patient_id,
                "image_id": c.image_id, "report": c.report, "label": c.label or "",
                "question": c.question or "", "answer": c.answer or "",
            })
    return path


def load_cases(manifest_path: str | Path) -> list[Case]:
    """Load cases from a ``.csv`` or ``.jsonl`` manifest of real data."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix == ".csv":
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"unsupported manifest type {path.suffix!r}; use .csv or .jsonl")
    return [_to_case(r) for r in rows]
