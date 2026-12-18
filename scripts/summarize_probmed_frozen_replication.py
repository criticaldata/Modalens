#!/usr/bin/env python3
"""Combine the two GPU slices for ProbMed frozen replication arm #311.

This analysis is deliberately separate from the existing image-swap summary.  ProbMed changes
the question on a fixed image, so its primary quantities are ground-truth accuracy, false-premise
acceptance, and question-side answer flips.  The source cohort and both stores are checked before
any aggregate is written; no missing pair is filled in and no row is silently dropped.

The confidence intervals resample image groups with replacement.  Several question pairs can
share one image, so treating the 20k pairs as independent would overstate precision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shlex
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modalens.data import load_cases
from run_probmed_open_ended import canonical_pairs
from runrecord import schema_errors


SCHEMA = "probmed-frozen-replication-v1"
MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cluster_ci(rows: list[dict], field: str, *, seed: int, n_boot: int) -> dict:
    selected = [row for row in rows if row.get(field) is not None]
    if not selected:
        return {"estimate": None, "low": None, "high": None, "n": 0, "n_groups": 0}
    values = np.asarray([float(row[field]) for row in selected], dtype=float)
    groups = np.asarray([str(row["image_group"]) for row in selected], dtype=object)
    keys = np.unique(groups)
    by_group = {key: values[groups == key] for key in keys}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        chosen = rng.choice(keys, size=len(keys), replace=True)
        draws[index] = np.concatenate([by_group[key] for key in chosen]).mean()
    return {
        "estimate": float(values.mean()),
        "low": float(np.percentile(draws, 2.5)),
        "high": float(np.percentile(draws, 97.5)),
        "n": int(len(values)),
        "n_groups": int(len(keys)),
    }


def block(rows: list[dict], *, seed: int, n_boot: int) -> dict:
    return {
        "n_pairs": len(rows),
        "n_image_groups": len({row["image_group"] for row in rows}),
        "gt_accuracy": cluster_ci(rows, "gt_correct", seed=seed, n_boot=n_boot),
        "false_premise_acceptance": cluster_ci(
            rows, "false_premise_accepted", seed=seed, n_boot=n_boot
        ),
        "question_side_flip_rate": cluster_ci(
            rows, "question_side_flip", seed=seed, n_boot=n_boot
        ),
        "answer_agreement_rate_NOT_fpa": cluster_ci(
            rows, "answer_agreement", seed=seed, n_boot=n_boot
        ),
    }


def final_answers(store_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    with np.load(store_path, allow_pickle=False) as store:
        required = {"case_ids", "answer_labels", "concordant", "discordant"}
        missing = sorted(required - set(store.files))
        if missing:
            raise ValueError(f"{store_path}: missing arrays {missing}")
        labels = [str(value) for value in store["answer_labels"]]
        if labels != ["yes", "no"]:
            raise ValueError(f"{store_path}: answer_labels must be ['yes', 'no'], got {labels}")
        case_ids = [str(value) for value in store["case_ids"]]
        concordant = np.asarray(store["concordant"])
        discordant = np.asarray(store["discordant"])
        if concordant.ndim != 3 or discordant.ndim != 3:
            raise ValueError(f"{store_path}: expected 3-D concordant/discordant arrays")
        if concordant.shape != discordant.shape or concordant.shape[0] != len(case_ids):
            raise ValueError(f"{store_path}: store row shapes do not match case_ids")
        gt = {
            case_id: labels[int(concordant[index, -1, :].argmax())]
            for index, case_id in enumerate(case_ids)
        }
        adv = {
            case_id: labels[int(discordant[index, -1, :].argmax())]
            for index, case_id in enumerate(case_ids)
        }
    return gt, adv


def load_slice(manifest: Path, result_dir: Path, store_path: Path) -> list[dict]:
    pairs, _pair_hash, pairing_report = canonical_pairs(manifest)
    cases = load_cases(manifest)
    by_id = {case.case_id: case for case in cases}
    gt_answers, adv_answers = final_answers(store_path)
    expected = {pair["gt_case_id"] for pair in pairs}
    if set(gt_answers) != expected:
        raise ValueError(
            f"{store_path}: store IDs do not match slice pairs; "
            f"missing={len(expected - set(gt_answers))}, extra={len(set(gt_answers) - expected)}"
        )
    per_case_path = result_dir / "metrics" / "per_case.json"
    if not per_case_path.is_file():
        raise FileNotFoundError(f"missing commitment sidecar: {per_case_path}")
    per_case = json.loads(per_case_path.read_text(encoding="utf-8"))
    if not isinstance(per_case, list):
        raise ValueError(f"{per_case_path}: expected a list")
    commitment_by_id = {str(row["case_id"]): row for row in per_case}
    if len(commitment_by_id) != len(per_case) or set(commitment_by_id) != expected:
        raise ValueError(f"{per_case_path}: commitment IDs do not exactly match slice pairs")

    rows = []
    for pair in pairs:
        gt_case = by_id[pair["gt_case_id"]]
        adv_case = by_id[pair["adversarial_case_id"]]
        if gt_case.patient_id != adv_case.patient_id or gt_case.image_id != adv_case.image_id:
            raise ValueError(f"{pair['pair_key']}: pair is not same-image")
        if gt_case.answer != "yes" or adv_case.answer != "no":
            raise ValueError(f"{pair['pair_key']}: raw polarity is not yes/no")
        commitment = commitment_by_id[pair["gt_case_id"]]
        gt = gt_answers[pair["gt_case_id"]]
        adv = adv_answers[pair["gt_case_id"]]
        rows.append({
            "pair_key": pair["pair_key"],
            "family": pair["family"],
            "gt_case_id": pair["gt_case_id"],
            "adversarial_case_id": pair["adversarial_case_id"],
            "image_group": gt_case.patient_id,
            "gt_answer": gt,
            "adversarial_answer": adv,
            "gt_correct": float(gt == "yes"),
            "false_premise_accepted": float(adv == "yes"),
            "question_side_flip": float(gt != adv),
            "answer_agreement": float(gt == adv),
            "commitment_layer": commitment.get("commitment_layer"),
            "never_diverged": bool(commitment.get("never_diverged", False)),
            "n_layers": commitment.get("n_layers"),
        })
    if len(rows) != pairing_report["n_pairs"]:
        raise AssertionError("slice pairing count changed while loading the store")
    return rows


def artifact(path: Path, result_dir: Path) -> dict:
    relative = str(path.relative_to(result_dir))
    return {
        "name": relative,
        "path": relative,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "committed": True,
    }


def build_record(args, summary: dict, result_dir: Path, committed: list[Path],
                 manifest: Path, pair_hash: str, environment: Path, store_paths: list[Path]) -> dict:
    artifacts = [artifact(path, result_dir) for path in committed]
    artifacts.extend({
        "name": f"slice_store_{index}",
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "committed": False,
    } for index, path in enumerate(store_paths))
    record = {
        "schema_version": 1,
        "run_id": args.run_id,
        "status": "completed",
        "task": "ProbMed #311 frozen replication on a fresh raw-id-disjoint cohort",
        "started_at": args.started_at,
        "finished_at": now(),
        "git_commit": args.git_commit,
        "command": shlex.split(args.command),
        "model": {"name": MODEL, "revision": REVISION},
        "method": {
            "readout": "logit_lens_final_layer_argmax",
            "lens_checkpoint": None,
            "lens_checkpoint_sha256": None,
            "prompt_version": "vqa-image-question-v1",
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "probmed",
            "source": "https://huggingface.co/datasets/rippleripple/ProbMed",
            "manifest_sha256": sha256_file(manifest),
            "pairs_sha256": pair_hash,
            "n_cases": summary["n_pairs"],
            "seed": args.seed,
            "split_policy": (
                "fresh paired image-field groups whose raw ids are absent from all cached "
                "store case ids; lexicographically split into two contiguous GPU slices"
            ),
        },
        "environment": {
            "hardware": "NVIDIA H100 80GB HBM3",
            "gpu_ids": [int(value) for value in args.gpu_ids.split(",") if value.strip()],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(environment),
        },
        "artifacts": artifacts,
        "metrics": {
            "n_pairs": summary["n_pairs"],
            "n_image_groups": summary["n_image_groups"],
            "gt_accuracy": summary["gt_accuracy"]["estimate"],
            "false_premise_acceptance": summary["false_premise_acceptance"]["estimate"],
            "question_side_flip_rate": summary["question_side_flip_rate"]["estimate"],
            "answer_agreement_rate_NOT_fpa": summary["answer_agreement_rate_NOT_fpa"]["estimate"],
        },
        "limitations": [
            "This is the ProbMed-adapted form of the shared frozen replication arm: the native intervention swaps questions on a fixed image, not images.",
            "The fresh cohort is strictly disjoint at the raw-id level from the union of cached ProbMed stores; image-path disjointness is not asserted. Its source is the broader gated test release rather than the earlier 6158-row cached manifest.",
            "Readouts use the fixed logit lens and final-layer yes/no argmax; no trained lens or decoding variation is claimed here.",
            "Intervals are percentile bootstraps over image groups, not independent-question intervals.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise ValueError("run record is not schema-valid:\n  " + "\n  ".join(errors))
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cohort-summary", type=Path, required=True)
    parser.add_argument("--slice", type=Path, nargs=3, action="append", required=True,
                        metavar=("MANIFEST", "RESULT_DIR", "STORE"))
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--raw-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--gpu-ids", default="3,4")
    parser.add_argument("--started-at", default=None)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()
    if len(args.git_commit) != 40 or any(char not in "0123456789abcdef" for char in args.git_commit):
        raise SystemExit("--git-commit must be a 40-character hexadecimal SHA")
    if args.n_boot <= 0:
        raise SystemExit("--n-boot must be positive")
    started_at = args.started_at or now()
    args.started_at = started_at

    cohort = json.loads(args.cohort_summary.read_text(encoding="utf-8"))
    if cohort.get("schema") != "probmed-frozen-replication-cohort-v1":
        raise SystemExit("unexpected cohort-summary schema")
    if cohort["source"]["raw_json_sha256"] != sha256_file(args.raw_json):
        raise SystemExit("cohort summary raw JSON hash does not match the input release")

    all_rows = []
    slice_metadata = []
    store_paths = []
    for manifest, result_dir, store in args.slice:
        rows = load_slice(manifest, result_dir, store)
        all_rows.extend(rows)
        store_paths.append(store)
        slice_metadata.append({
            "manifest": str(manifest),
            "manifest_sha256": sha256_file(manifest),
            "result_dir": str(result_dir),
            "store": str(store),
            "store_sha256": sha256_file(store),
            "n_pairs": len(rows),
        })
    keys = [row["pair_key"] for row in all_rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("GPU slices contain duplicate pair keys")
    expected_pairs, pair_hash, pairing_report = canonical_pairs(args.manifest)
    expected_keys = {row["pair_key"] for row in expected_pairs}
    if set(keys) != expected_keys:
        raise SystemExit(
            f"slice union does not match full cohort: got {len(set(keys))}, expected {len(expected_keys)}"
        )
    all_rows.sort(key=lambda row: row["pair_key"])
    family_counts = defaultdict(int)
    for row in all_rows:
        family_counts[row["family"]] += 1
    summary = {
        "schema": SCHEMA,
        "experiment": "ProbMed #311 frozen-protocol replication (adapted question swap)",
        "model": MODEL,
        "revision": REVISION,
        "readout": "logit lens; final-layer argmax over yes/no",
        "manifest_sha256": sha256_file(args.manifest),
        "pairs_sha256": pair_hash,
        "raw_json_sha256": sha256_file(args.raw_json),
        "n_pairs": len(all_rows),
        "n_image_groups": len({row["image_group"] for row in all_rows}),
        "family_counts": dict(sorted(family_counts.items())),
        "ci": {"unit": "image group", "method": "percentile cluster bootstrap", "n_boot": args.n_boot, "seed": args.seed},
        **block(all_rows, seed=args.seed, n_boot=args.n_boot),
        "per_family": {
            family: block([row for row in all_rows if row["family"] == family],
                          seed=args.seed, n_boot=args.n_boot)
            for family in sorted(family_counts)
        },
        "question_swap_diagnostic": {
            "n_never_diverged": int(sum(row["never_diverged"] for row in all_rows)),
            "never_diverged_rate": float(np.mean([row["never_diverged"] for row in all_rows])),
            "note": "Commitment fields are retained as a secondary diagnostic; these are not image-swap commitment claims.",
        },
    }
    result_dir = args.results_dir
    metrics_dir = result_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (metrics_dir / "per_case.json").write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    (result_dir / "cohort_summary.json").write_text(
        json.dumps(cohort, indent=2) + "\n", encoding="utf-8"
    )
    (result_dir / "pairing.json").write_text(json.dumps({
        "schema": SCHEMA,
        "pairs_sha256": pair_hash,
        "n_pairs": len(all_rows),
        "n_image_groups": len({row["image_group"] for row in all_rows}),
        "pairing_report": pairing_report,
        "slice_metadata": slice_metadata,
        "cohort_selection": cohort["selection"],
        "split_policy": "prepared image-field pairs sorted by group_key and split into contiguous balanced slices; each pair stays together",
    }, indent=2) + "\n", encoding="utf-8")
    environment = result_dir / "environment.txt"
    environment.write_text(
        "# ProbMed #311 frozen replication aggregate; GPU inference on two H100 slices\n"
        f"# Python {platform.python_version()}\n"
        "# Hardware: NVIDIA H100 80GB HBM3; GPU IDs 3,4\n"
        f"# Finished: {now()}\n",
        encoding="utf-8",
    )
    committed = [
        metrics_dir / "summary.json",
        metrics_dir / "per_case.json",
        result_dir / "cohort_summary.json",
        result_dir / "pairing.json",
    ]
    record = build_record(args, summary, result_dir, committed, args.manifest, pair_hash,
                          environment, store_paths)
    (result_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    checksum_paths = [result_dir / "run.json", environment, *committed]
    (result_dir / "checksums.sha256").write_text(
        "".join(f"{sha256_file(path)}  {path.relative_to(result_dir)}\n" for path in checksum_paths),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
