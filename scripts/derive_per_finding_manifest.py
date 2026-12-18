#!/usr/bin/env python3
"""Derive a per-finding MIMIC manifest from an existing base manifest, no filesystem walk.

``build_manifest(split, finding=X)`` re-walks the raw MIMIC tree (stat every image, read
every report) to produce a manifest that only differs from the base manifest in its
``question``/``answer`` columns. On the train split that walk is ~369k rows over the shared
parallel filesystem, so 14 findings x N concurrent GPU jobs each rebuilding it is an I/O
storm that never finishes inside a 6h slot (all six GPUs sat idle-on-I/O for 6h before this).

But the per-finding question/answer are pure functions of (finding, the case's positive
finding set), and the base manifest already carries that set in its ``label`` column. So the
per-finding manifest is derivable in memory from the base manifest, with no raw-file access.
This does exactly that, and is meant to be run ONCE per split so the GPU jobs find the
manifest already on disk and skip the expensive build (slurm/14 guards with ``if [ ! -f ]``).

Correctness is checked against build_manifest's own output on the test split (--verify).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from modalens.datasets.mimic_cxr import (
    CHEXPERT_LABELS,
    answer_for_finding,
    question_for_finding,
)

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
csv.field_size_limit(1 << 24)  # reports can be long


def _slug(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def derive(base_csv: Path, finding: str, out_csv: Path, limit: int | None = None) -> int:
    """Write the per-finding manifest for ``finding``; return the row count.

    ``limit`` caps the number of rows written. The base manifest is ordered by the official
    metadata (subject_id ascending), so a head cap keeps whole patients contiguous, which the
    same-patient swap selection (DA-09) needs; it also bounds the downstream pairing cost so a
    train task does not pair all ~241k cases just to cache a few thousand.
    """
    with base_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    fieldnames = ["case_id", "patient_id", "image_id", "report", "label", "question", "answer"]
    n = 0
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            # label carries the full positive set ("A|B|C"); empty means no usable label,
            # which build_manifest leaves as a swap-source with question/answer unset.
            label = (r.get("label") or "").strip()
            positives = [p for p in label.split("|") if p]
            if not positives:
                question, answer = "", ""
            else:
                question = question_for_finding(finding)
                answer = answer_for_finding(finding, positives)
            w.writerow({
                "case_id": r["case_id"],
                "patient_id": r["patient_id"],
                "image_id": r["image_id"],
                "report": r["report"],
                "label": label,
                "question": question,
                "answer": answer,
            })
            n += 1
    return n


def verify(base_csv: Path, split: str, finding: str) -> bool:
    """Compare a derived manifest to build_manifest's own output for the same finding."""
    ref = WORK / "manifests" / f"mimic_{split}_{_slug(finding)}.csv"
    if not ref.is_file():
        print(f"  no reference {ref.name} to verify against; skipping")
        return True
    tmp = ref.parent / f"_derivecheck_{_slug(finding)}.csv"
    derive(base_csv, finding, tmp)
    with ref.open(newline="") as f:
        ref_rows = {r["case_id"]: (r["question"], r["answer"]) for r in csv.DictReader(f)}
    with tmp.open(newline="") as f:
        got_rows = {r["case_id"]: (r["question"], r["answer"]) for r in csv.DictReader(f)}
    tmp.unlink()
    common = set(ref_rows) & set(got_rows)
    mismatch = [c for c in common if ref_rows[c] != got_rows[c]]
    print(f"  {finding}: ref={len(ref_rows)} derived={len(got_rows)} "
          f"common={len(common)} mismatched_qa={len(mismatch)}")
    return len(mismatch) == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap rows written per finding (head cap, keeps patients contiguous)")
    ap.add_argument("--verify", action="store_true",
                    help="check against build_manifest output instead of writing manifests")
    args = ap.parse_args()

    base = WORK / "manifests" / f"mimic_{args.split}.csv"
    if not base.is_file():
        sys.exit(f"base manifest not found: {base}")

    if args.verify:
        ok = all(verify(base, args.split, fnd) for fnd in CHEXPERT_LABELS)
        print("VERIFY:", "all findings match" if ok else "MISMATCH, do not use")
        sys.exit(0 if ok else 1)

    for fnd in CHEXPERT_LABELS:
        out = WORK / "manifests" / f"mimic_{args.split}_{_slug(fnd)}.csv"
        n = derive(base, fnd, out, limit=args.limit)
        print(f"  wrote {out.name}: {n} rows")


if __name__ == "__main__":
    main()
