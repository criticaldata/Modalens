#!/usr/bin/env python3
"""Prepare a leakage-clean ProbMed cohort for the frozen replication arm (#311).

The released test metadata contain more paired question units than the first cached
ProbMed run covered.  This script selects image-field groups that are absent from every
supplied cached store.  The raw release reuses a numeric ``id`` for some distinct image files,
so the image field—not that id—is the pairing identity.  Because cached stores record the raw
id in their case ids rather than the image field, the selector conservatively removes every
fresh image whose raw id appears in any cached store.  Thus the fresh cohort is strictly
disjoint at the raw-id level, even when one raw id names multiple images.

This is a CPU-only provenance step.  It does not inspect model outcomes, and its selection
order is the lexical order of the derived group key.  The output manifest contains both
members of every selected ground-truth/adversarial pair and is suitable for
``run_probmed_commitment.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modalens.datasets.probmed import classify, make_group_key  # noqa: E402


SCHEMA = "probmed-frozen-replication-cohort-v1"
MANIFEST_FIELDS = ("case_id", "patient_id", "image_id", "report", "label", "question", "answer")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def case_parts(case_id: str) -> tuple[str, str, str, str | None]:
    """Return image group, qa type, family, and finding index from a manifest case id."""
    image_group, rest = case_id.split("::", 1)
    qa_type = rest.rsplit("#", 1)[0]
    family, polarity, finding = classify(qa_type)
    return image_group, qa_type, family, finding


def group_for_case(case_id: str) -> tuple[str, str]:
    image_group, _qa_type, family, finding = case_parts(case_id)
    return make_group_key(image_group, family, finding), image_group


def cached_coverage(paths: list[Path]) -> tuple[set[str], set[str], list[dict]]:
    """Collect cached derived keys and raw ids, failing on malformed case ids."""
    group_keys: set[str] = set()
    image_groups: set[str] = set()
    details = []
    for path in paths:
        object_case_ids = False
        try:
            with np.load(path, allow_pickle=False) as store:
                if "case_ids" not in store.files:
                    raise ValueError(f"{path}: store has no case_ids array")
                case_ids = [str(x) for x in store["case_ids"]]
        except ValueError as exc:
            if "Object arrays cannot be loaded when allow_pickle=False" not in str(exc):
                raise
            # A few legacy local stores use an object-dtype case-id array.  These
            # are generated artifacts under the caller's cache directory, not
            # downloaded inputs; load only after the safe path rejects the dtype
            # and verify that every object is a string before using it.
            with np.load(path, allow_pickle=True) as store:
                if "case_ids" not in store.files:
                    raise ValueError(f"{path}: store has no case_ids array")
                raw_case_ids = store["case_ids"]
                if raw_case_ids.dtype != object or not all(
                    isinstance(value, (str, np.str_)) for value in raw_case_ids
                ):
                    raise ValueError(f"{path}: object case_ids must contain strings only")
                case_ids = [str(value) for value in raw_case_ids]
            object_case_ids = True
        local_keys = set()
        local_images = set()
        for case_id in case_ids:
            key, image_group = group_for_case(case_id)
            local_keys.add(key)
            local_images.add(image_group)
        group_keys.update(local_keys)
        image_groups.update(local_images)
        details.append({
            "path": str(path),
            "case_id_count": len(case_ids),
            "case_id_dtype": "object-string" if object_case_ids else "string",
            "group_key_count": len(local_keys),
            "raw_id_count": len(local_images),
            "case_ids_sha256": hashlib.sha256(
                ("\n".join(sorted(case_ids)) + "\n").encode("utf-8")
            ).hexdigest(),
        })
    return group_keys, image_groups, details


def prepare(raw_json: Path, dataset_root: Path, cached_stores: list[Path], out_manifest: Path,
            out_summary: Path) -> dict:
    raw = json.loads(raw_json.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{raw_json}: expected a non-empty JSON list")
    raw_id_to_images: dict[str, set[str]] = defaultdict(set)
    for entry in raw:
        raw_id_to_images[str(entry.get("id", ""))].add(str(entry.get("image", "")).strip())

    by_group: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"gt": [], "adversarial": []})
    group_meta: dict[str, dict] = {}
    n_unpaired_family_rows = 0
    for idx, entry in enumerate(raw):
        try:
            family, polarity, finding = classify(str(entry["qa_type"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"raw record {idx}: invalid qa_type: {entry!r}") from exc
        # The abnormality family has no question-swapped counterpart in the
        # released test JSON.  It is useful provenance, but cannot define the
        # paired intervention used by this cohort, so exclude it explicitly.
        if family == "abnormality":
            n_unpaired_family_rows += 1
            continue
        if polarity not in ("gt", "adversarial"):
            n_unpaired_family_rows += 1
            continue
        answer = str(entry.get("answer", "")).strip().lower().rstrip(".")
        if answer not in ("yes", "no"):
            raise ValueError(f"raw record {idx}: answer is not yes/no: {entry.get('answer')!r}")
        raw_id = str(entry["id"])
        image_field = str(entry["image"]).strip()
        image_path = (dataset_root / image_field).resolve()
        # A raw id is not a guaranteed image identity: the release contains
        # ids that point to multiple distinct image fields.  Pair and cluster
        # on the image field while retaining the raw id in the case id for
        # auditing and conservative cached-ID exclusion.
        group_key = make_group_key(image_field, family, finding)
        case_id = f"{raw_id}::{entry['qa_type']}#{idx}"
        row = {
            "case_id": case_id,
            "patient_id": image_field,
            "image_id": str(image_path),
            "report": str(entry["question"]).strip(),
            "label": f"{family}|{polarity}|{group_key}",
            "question": str(entry["question"]).strip(),
            "answer": answer,
            "image_group": image_field,
            "raw_id": raw_id,
            "family": family,
            "polarity": polarity,
            "image_field": image_field,
        }
        by_group[group_key][polarity].append(row)
        group_meta.setdefault(group_key, {
            "image_group": image_field,
            "raw_id": raw_id,
            "image_path": str(image_path),
            "image_field": image_field,
            "family": family,
        })

    malformed = {
        key: {pol: len(rows) for pol, rows in sides.items()}
        for key, sides in by_group.items()
        if len(sides["gt"]) != 1 or len(sides["adversarial"]) != 1
    }
    # The release contains a small number of legacy one-sided rows (notably
    # ``entity_hallu`` without a finding index).  They cannot define the paired
    # intervention, so exclude them explicitly and retain the count in the
    # provenance summary.  Do not silently treat a one-sided row as a pair.
    unpaired_row_count = sum(sum(counts.values()) for counts in malformed.values())
    by_group = {key: sides for key, sides in by_group.items() if key not in malformed}

    raw_paired = set(by_group)
    cached_keys, cached_raw_ids, cached_details = cached_coverage(cached_stores)
    # Cached case ids preserve the raw id, not the image field.  Excluding all
    # raw ids represented in those stores is conservative for repeated ids and
    # prevents a same-image reuse when the release's id/image relation is
    # one-to-many.
    untouched = {key for key in raw_paired
                 if group_meta[key]["raw_id"] not in cached_raw_ids}
    selected = sorted(untouched)
    excluded_raw_id_overlap = raw_paired - set(selected)

    missing_images = sorted({group_meta[key]["image_path"] for key in selected
                             if not Path(group_meta[key]["image_path"]).is_file()})
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} selected ProbMed images are missing under {dataset_root}; "
            f"first={missing_images[:3]}"
        )

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    pair_lines = []
    family_counts = Counter()
    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for key in selected:
            sides = by_group[key]
            gt, adversarial = sides["gt"][0], sides["adversarial"][0]
            pair_lines.append(f"{key}\t{gt['case_id']}\t{adversarial['case_id']}")
            family_counts[gt["family"]] += 1
            for row in (gt, adversarial):
                writer.writerow({field: row[field] for field in MANIFEST_FIELDS})

    pair_text = "\n".join(pair_lines) + ("\n" if pair_lines else "")
    pairs_sha256 = hashlib.sha256(pair_text.encode("utf-8")).hexdigest()
    manifest_sha256 = sha256(out_manifest)
    selected_image_groups = {group_meta[key]["image_group"] for key in selected}
    summary = {
        "schema": SCHEMA,
        "source": {
            "raw_json": str(raw_json),
            "raw_json_sha256": sha256(raw_json),
            "dataset_root": str(dataset_root),
            "raw_record_count": len(raw),
            "raw_image_field_count": len({str(e.get("image", "")) for e in raw}),
            "raw_id_count": len(raw_id_to_images),
            "raw_id_reused_for_multiple_images": sum(
                len(images) > 1 for images in raw_id_to_images.values()
            ),
            "unpaired_family_row_count": n_unpaired_family_rows,
        },
        "cached_stores": cached_details,
        "selection": {
            "rule": ("paired image-field group whose raw id is absent from every cached "
                     "store's case ids"),
            "strict_image_disjoint": False,
            "strict_raw_id_disjoint": True,
            "disjoint_unit": "raw_id (conservative over image field; image-path disjointness is not asserted)",
            "raw_paired_group_key_count": len(raw_paired),
            "unpaired_group_key_count": len(malformed),
            "unpaired_row_count": unpaired_row_count,
            "cached_group_key_count": len(cached_keys),
            "cached_raw_id_count": len(cached_raw_ids),
            "untouched_group_key_count_before_raw_id_filter": len(raw_paired),
            "excluded_due_cached_raw_id_overlap_count": len(excluded_raw_id_overlap),
            "selected_group_key_count": len(selected),
            "selected_image_group_count": len(selected_image_groups),
            "family_counts": dict(sorted(family_counts.items())),
        },
        "output": {
            "manifest": str(out_manifest),
            "manifest_sha256": manifest_sha256,
            "pairs_sha256": pairs_sha256,
            "n_pairs": len(selected),
            "n_cases": 2 * len(selected),
            "pair_key_order": "lexicographic group_key",
        },
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-json", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True,
                    help="directory containing the raw image field, normally .../test")
    ap.add_argument("--cached-store", type=Path, action="append", required=True,
                    help="cached .npz; repeat for every store that must be excluded")
    ap.add_argument("--out-manifest", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, required=True)
    args = ap.parse_args()
    summary = prepare(args.raw_json, args.dataset_root, args.cached_store,
                      args.out_manifest, args.out_summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
