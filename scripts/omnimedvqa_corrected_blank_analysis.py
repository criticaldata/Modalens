#!/usr/bin/env python3
"""Recompute OmniMedVQA modality-ablation metrics with corrected blank readouts (#477).

This is a CPU-only update of the existing #294 per-case rows. It preserves
concordant, image_only, both_dropped, ground truth, and modality exactly, replacing
only question_only with the final-layer prediction from the corrected blank-image
readout store.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci

LETTERS = ["A", "B", "C", "D"]
CONDITIONS = ["concordant", "question_only", "image_only", "both_dropped"]
CHANCE = 0.25

SOURCES = {
    "concordant": "corrected lane-render ReadoutStore (#391)",
    "question_only": "corrected blank-image readout store (#477)",
    "image_only": "existing fresh forward pass from modality-ablation run",
    "both_dropped": "existing fresh forward pass from modality-ablation run",
}


def dist(rows: list[dict], key: str) -> dict[str, float]:
    counts = Counter(row[key] for row in rows)
    n = len(rows)
    return {letter: round(counts.get(letter, 0) / n, 4) for letter in LETTERS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-per-case", type=Path, required=True)
    parser.add_argument("--blank-store", type=Path, required=True)
    parser.add_argument(
        "--blank-store-provenance",
        default=None,
        help="Optional path string to record in summary.json instead of the local input path.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    old_rows = json.loads(args.old_per_case.read_text())

    with np.load(args.blank_store, allow_pickle=False) as blank:
        blank_ids = [str(x) for x in blank["case_ids"]]
        blank_readout = np.asarray(blank["blank_readout"])

    old_ids = [str(row["case_id"]) for row in old_rows]

    if old_ids != blank_ids:
        raise ValueError("old per-case rows and corrected blank store case IDs differ")

    if blank_readout.shape[0] != len(old_rows):
        raise ValueError(
            f"blank rows={blank_readout.shape[0]}, per-case rows={len(old_rows)}"
        )

    new_rows = [dict(row) for row in old_rows]
    changed_case_ids: list[str] = []

    for i, row in enumerate(new_rows):
        corrected = LETTERS[int(blank_readout[i, -1].argmax())]
        if corrected != row["question_only"]:
            changed_case_ids.append(row["case_id"])
        row["question_only"] = corrected

    # Guard the #477 operation: only question_only may change.
    for old, new in zip(old_rows, new_rows, strict=True):
        for field in ["case_id", "modality", "gt", "concordant", "image_only", "both_dropped"]:
            if old[field] != new[field]:
                raise AssertionError(f"{field} changed for {old['case_id']}")

    correct = {
        condition: np.array(
            [row[condition] == row["gt"] for row in new_rows],
            dtype=float,
        )
        for condition in CONDITIONS
    }

    conditions = {}
    for condition in CONDITIONS:
        ci = bootstrap_ci(correct[condition], seed=0)
        conditions[condition] = {
            "source": SOURCES[condition],
            "accuracy": round(ci.point, 4),
            "accuracy_ci95": [round(ci.low, 4), round(ci.high, 4)],
            "accuracy_above_chance": round(
                (ci.point - CHANCE) / (1 - CHANCE),
                4,
            ),
            "letter_distribution": dist(new_rows, condition),
            "top_letter_share": round(
                max(Counter(row[condition] for row in new_rows).values())
                / len(new_rows),
                4,
            ),
        }

    image_adds = paired_bootstrap_diff_ci(
        correct["concordant"],
        correct["question_only"],
        seed=0,
    )

    summary = {
        "issue": 477,
        "n": len(new_rows),
        "chance": CHANCE,
        "corrected_blank_store": (
            args.blank_store_provenance
            if args.blank_store_provenance is not None
            else str(args.blank_store.resolve())
        ),
        "legacy_vs_corrected_blank_final_answer_changes": len(changed_case_ids),
        "changed_case_ids": changed_case_ids,
        "conditions": conditions,
        "image_adds_accuracy": round(image_adds.point, 4),
        "image_adds_accuracy_ci95": [
            round(image_adds.low, 4),
            round(image_adds.high, 4),
        ],
        "note": (
            "Question-only uses the corrected lane-render blank-image readouts from #477. "
            "Concordant, image-only and both-dropped values are retained from the existing "
            "modality-ablation cases."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "per_case.json").write_text(
        json.dumps(new_rows, indent=2) + "\n"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print(f"rows: {len(new_rows)}")
    print(f"question_only changes: {len(changed_case_ids)}")
    print(
        "question_only accuracy:",
        conditions["question_only"]["accuracy"],
    )
    print(
        "image_adds_accuracy:",
        summary["image_adds_accuracy"],
        summary["image_adds_accuracy_ci95"],
    )
    print("changed case IDs:")
    for case_id in changed_case_ids:
        print(" ", case_id)


if __name__ == "__main__":
    main()
