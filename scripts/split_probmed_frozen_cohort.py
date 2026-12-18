#!/usr/bin/env python3
"""Split a prepared ProbMed frozen cohort without splitting a question pair.

The input is the deterministic manifest emitted by ``prepare_probmed_frozen_cohort.py``.
Rows are grouped by the ``group_key`` embedded in ``label`` and the sorted groups are split
into contiguous, disjoint slices.  This is a CPU-only provenance step: it never invents a
missing partner and fails closed on duplicate or incomplete pairs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


FIELDS = ("case_id", "patient_id", "image_id", "report", "label", "question", "answer")
SCHEMA = "probmed-frozen-replication-slices-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_key(row: dict[str, str]) -> str:
    try:
        family, polarity, key = row["label"].split("|", 2)
    except ValueError as exc:
        raise ValueError(f"manifest row has malformed label: {row!r}") from exc
    if family not in {"modality", "body_part", "entity", "grounding"}:
        raise ValueError(f"manifest row has unsupported family {family!r}: {row!r}")
    if polarity not in {"gt", "adversarial"}:
        raise ValueError(f"manifest row has unsupported polarity {polarity!r}: {row!r}")
    if not key:
        raise ValueError(f"manifest row has empty group key: {row!r}")
    return key


def split_manifest(manifest: Path, out_dir: Path, n_slices: int = 2) -> dict:
    if n_slices <= 0:
        raise ValueError("n_slices must be positive")
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"manifest fields must be {FIELDS}, got {reader.fieldnames}")
        rows = list(reader)

    by_key: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_key[group_key(row)].append(row)
    malformed = {
        key: sorted({item["label"].split("|", 2)[1] for item in items})
        for key, items in by_key.items()
        if len(items) != 2
        or {item["label"].split("|", 2)[1] for item in items} != {"gt", "adversarial"}
    }
    if malformed:
        sample = list(sorted(malformed.items()))[:5]
        raise ValueError(f"{len(malformed)} incomplete or malformed pairs; sample={sample}")

    keys = sorted(by_key)
    # Contiguous slices make the assignment easy to audit from the summary while all slices
    # remain balanced to at most one pair difference.
    boundaries = [len(keys) * i // n_slices for i in range(n_slices + 1)]
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_summaries = []
    for index in range(n_slices):
        selected = keys[boundaries[index]:boundaries[index + 1]]
        path = out_dir / f"slice-{index}of{n_slices}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for key in selected:
                # Keep the within-pair order stable and explicit.
                order = {"gt": 0, "adversarial": 1}
                for row in sorted(by_key[key], key=lambda item: order[item["label"].split("|", 2)[1]]):
                    writer.writerow({field: row[field] for field in FIELDS})
        slice_summaries.append({
            "slice": f"{index}of{n_slices}",
            "group_key_count": len(selected),
            "case_count": 2 * len(selected),
            "first_group_key": selected[0] if selected else None,
            "last_group_key": selected[-1] if selected else None,
            "manifest": str(path),
            "manifest_sha256": sha256(path),
        })

    summary = {
        "schema": SCHEMA,
        "source_manifest": str(manifest),
        "source_manifest_sha256": sha256(manifest),
        "n_slices": n_slices,
        "n_group_keys": len(keys),
        "n_cases": len(rows),
        "split_policy": "lexicographically sorted group keys; contiguous balanced slices; pair stays together",
        "slices": slice_summaries,
    }
    (out_dir / "slice_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-slices", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(split_manifest(args.manifest, args.out_dir, args.n_slices), indent=2))


if __name__ == "__main__":
    main()
