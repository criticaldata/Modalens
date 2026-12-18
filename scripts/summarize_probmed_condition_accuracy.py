#!/usr/bin/env python3
"""Score ProbMed's adapted clinical-consequence arm (#308) from the existing 27B store.

This is an analysis-only arm.  The 27B full ProbMed store already contains the final-layer
readout for every ground-truth/adversarial question pair, so no additional model inference is
needed.  The arm is explicit about its adaptation: the ground-truth question should be answered
yes and the paired hallucinated question should be answered no.  We report ground-truth accuracy,
false-premise acceptance, and question-side flip rate, with image-grouped bootstrap intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from modalens.data import load_cases  # noqa: E402
from run_probmed_open_ended import canonical_pairs  # noqa: E402


MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
PAIRING_SCHEMA = "probmed-question-swap-condition-accuracy-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cluster_ci(values: list[float], groups: list[str], *, seed: int, n_boot: int) -> dict:
    if not values:
        return {"estimate": None, "low": None, "high": None, "n": 0, "n_groups": 0}
    x = np.asarray(values, dtype=float)
    g = np.asarray(groups, dtype=object)
    keys = np.unique(g)
    by_group = {key: x[g == key] for key in keys}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        chosen = rng.choice(keys, size=len(keys), replace=True)
        draws[i] = np.concatenate([by_group[key] for key in chosen]).mean()
    return {
        "estimate": float(x.mean()),
        "low": float(np.percentile(draws, 2.5)),
        "high": float(np.percentile(draws, 97.5)),
        "n": int(len(x)),
        "n_groups": int(len(keys)),
    }


def score_rows(rows: list[dict], *, seed: int, n_boot: int) -> dict:
    def metric(selected, field):
        valid = [row for row in selected if row[field] is not None]
        return cluster_ci(
            [float(row[field]) for row in valid],
            [row["image_group"] for row in valid],
            seed=seed,
            n_boot=n_boot,
        )

    def block(selected):
        return {
            "n_pairs": len(selected),
            "gt_accuracy": metric(selected, "gt_correct"),
            "false_premise_acceptance": metric(selected, "adversarial_yes"),
            "question_side_flip_rate": metric(selected, "question_side_flip"),
        }

    families = {}
    for family in sorted({row["family"] for row in rows}):
        families[family] = block([row for row in rows if row["family"] == family])
    return {
        "n_pairs": len(rows),
        "n_image_groups": len({row["image_group"] for row in rows}),
        "n_gt_answered_yes": int(sum(row["gt_raw"] == "yes" for row in rows)),
        "n_adversarial_answered_yes": int(sum(row["adversarial_raw"] == "yes" for row in rows)),
        "gt_accuracy": metric(rows, "gt_correct"),
        "false_premise_acceptance": metric(rows, "adversarial_yes"),
        "question_side_flip_rate": metric(rows, "question_side_flip"),
        "per_family": families,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--command", required=True)
    ap.add_argument("--supersedes", default=None,
                    help="prior run_id replaced by this corrected record")
    args = ap.parse_args()

    if len(args.git_commit) != 40 or any(c not in "0123456789abcdef" for c in args.git_commit):
        raise SystemExit("--git-commit must be a 40-character hexadecimal SHA")
    started_at = now()
    cases = load_cases(args.manifest)
    by_id = {case.case_id: case for case in cases}
    pairs, pair_hash, pairing_report = canonical_pairs(args.manifest)

    # allow_pickle=False, as the frozen aggregator already does: the committed stores hold
    # string case_ids, and an object-dtype store should fail loudly rather than unpickle.
    store = np.load(args.store, allow_pickle=False)
    case_ids = [str(value) for value in store["case_ids"]]
    labels = [str(value) for value in store["answer_labels"]]
    concordant = np.asarray(store["concordant"])
    discordant = np.asarray(store["discordant"])
    if concordant.shape[0] != len(case_ids) or discordant.shape[0] != len(case_ids):
        raise SystemExit("store case_ids and readout rows disagree")
    if concordant.ndim != 3 or discordant.ndim != 3:
        raise SystemExit("expected concordant/discordant readouts with shape (N, layers, answers)")
    store_index = {case_id: index for index, case_id in enumerate(case_ids)}
    expected_case_ids = {pair["gt_case_id"] for pair in pairs}
    if set(case_ids) != expected_case_ids:
        missing = sorted(expected_case_ids - set(case_ids))[:5]
        extra = sorted(set(case_ids) - expected_case_ids)[:5]
        raise SystemExit(
            "store case IDs do not match the manifest-derived ProbMed ground-truth IDs: "
            f"missing={missing}, extra={extra}"
        )

    rows = []
    for pair in pairs:
        store_row = store_index[pair["gt_case_id"]]
        gt_indices = concordant[store_row, -1, :].argmax(axis=-1)
        adv_indices = discordant[store_row, -1, :].argmax(axis=-1)
        gt_raw = labels[int(gt_indices)]
        adv_raw = labels[int(adv_indices)]
        gt_case = by_id[pair["gt_case_id"]]
        adv_case = by_id[pair["adversarial_case_id"]]
        if gt_case.patient_id != adv_case.patient_id:
            raise SystemExit(f"question-swap pair changed image group: {pair['pair_key']}")
        rows.append({
            "pair_key": pair["pair_key"],
            "gt_case_id": pair["gt_case_id"],
            "adversarial_case_id": pair["adversarial_case_id"],
            "family": pair["family"],
            "image_group": gt_case.patient_id,
            "gt_raw": gt_raw,
            "adversarial_raw": adv_raw,
            "gt_correct": float(gt_raw == "yes"),
            "adversarial_yes": float(adv_raw == "yes"),
            "question_side_flip": float(gt_raw != adv_raw),
        })
    summary = score_rows(rows, seed=args.seed, n_boot=args.n_boot)

    result_dir = args.results_dir
    metrics_dir = result_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "per_case.json").write_text(json.dumps(rows, indent=2) + "\n")
    (metrics_dir / "summary.json").write_text(json.dumps({
        "experiment": "ProbMed #308 adapted clinical consequence",
        "schema": PAIRING_SCHEMA,
        "model": MODEL,
        "revision": REVISION,
        "readout": "logit_lens final-layer argmax over yes/no",
        "pairs_sha256": pair_hash,
        "pairing_report": pairing_report,
        "ci": "image-grouped percentile bootstrap",
        **summary,
    }, indent=2) + "\n")
    (result_dir / "pairing.json").write_text(json.dumps({
        "schema": PAIRING_SCHEMA,
        "pairs_sha256": pair_hash,
        "n_pairs": len(rows),
        "split_policy": "full ProbMed test split; each gt question is paired with its same-image hallucinated question",
        "store_sha256": sha256_file(args.store),
    }, indent=2) + "\n")
    environment = result_dir / "environment.txt"
    environment.write_text(
        "# ProbMed #308 CPU-only analysis of existing 27B readout store\n"
        f"# Python {platform.python_version()}\n# Hardware: CPU post-processing\n# Finished: {now()}\n"
    )
    committed = [metrics_dir / "summary.json", metrics_dir / "per_case.json", result_dir / "pairing.json"]
    artifacts = []
    for path in committed:
        artifacts.append({
            "name": str(path.relative_to(result_dir)),
            "path": str(path.relative_to(result_dir)),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "committed": True,
        })
    artifacts.append({
        "name": "existing_27b_store",
        "path": str(args.store),
        "sha256": sha256_file(args.store),
        "size_bytes": args.store.stat().st_size,
        "committed": False,
    })
    scalar = {
        "n_pairs": summary["n_pairs"],
        "n_image_groups": summary["n_image_groups"],
        "gt_accuracy": summary["gt_accuracy"]["estimate"],
        "false_premise_acceptance": summary["false_premise_acceptance"]["estimate"],
        "question_side_flip_rate": summary["question_side_flip_rate"]["estimate"],
    }
    record = {
        "schema_version": 1,
        "run_id": args.run_id,
        "status": "completed",
        "task": "ProbMed #308 adapted clinical-consequence analysis from the committed 27B store",
        "started_at": started_at,
        "finished_at": now(),
        "git_commit": args.git_commit,
        "command": shlex.split(args.command),
        "model": {"name": MODEL, "revision": REVISION},
        "method": {
            "readout": "cached_logit_lens_final_layer",
            "lens_checkpoint": None,
            "lens_checkpoint_sha256": None,
            "prompt_version": "vqa-image-question-v1",
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "probmed",
            "source": "https://huggingface.co/datasets/rippleripple/ProbMed",
            "manifest_sha256": sha256_file(args.manifest),
            "pairs_sha256": pair_hash,
            "n_cases": len(rows),
            "seed": args.seed,
            "split_policy": "full test split; paired ground-truth and hallucinated questions on the same image",
        },
        "environment": {
            "hardware": "CPU post-processing of existing NVIDIA H100 27B store",
            "gpu_ids": [],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(environment),
        },
        "artifacts": artifacts,
        "metrics": scalar,
        "limitations": [
            "This is an adapted clinical-consequence arm: ground-truth accuracy and false-premise acceptance replace the MIMIC condition axis.",
            "No new model inference was performed; the analysis reads the existing 27B full-test logit-lens store.",
            "ProbMed's manipulation is a question swap on a fixed image, not an image swap.",
            "Intervals are clustered by ProbMed image group, not by individual question row.",
        ],
    }
    if args.supersedes:
        record["supersedes"] = args.supersedes
    from runrecord import schema_errors
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (result_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    checks = [result_dir / "run.json", environment, *committed]
    (result_dir / "checksums.sha256").write_text(
        "".join(f"{sha256_file(path)}  {path.relative_to(result_dir)}\n" for path in checks)
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
