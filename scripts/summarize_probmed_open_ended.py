#!/usr/bin/env python3
"""Validate and combine ProbMed #307 open-ended slices (CPU-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from run_probmed_open_ended import canonical_pairs, summarize_records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def artifact(path: Path, result_dir: Path) -> dict:
    return {
        "name": str(path.relative_to(result_dir)),
        "path": str(path.relative_to(result_dir)),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "committed": True,
    }


def scalar_metrics(summary: dict) -> dict:
    def estimate(key: str):
        value = summary.get(key, {}).get("estimate")
        return value
    return {
        "n_pairs": summary.get("n_pairs"),
        "n_image_groups": summary.get("n_image_groups"),
        "n_gt_polarity_parsed": summary.get("n_gt_polarity_parsed"),
        "n_adversarial_polarity_parsed": summary.get("n_adversarial_polarity_parsed"),
        "n_pair_polarity_parsed": summary.get("n_pair_polarity_parsed"),
        "unscorable_pair_rate": summary.get("unscorable_pair_rate"),
        "gt_accuracy": estimate("gt_accuracy"),
        "false_premise_acceptance": estimate("false_premise_acceptance"),
        "pair_polarity_flip": estimate("pair_polarity_flip"),
        "identical_string_rate": estimate("identical_string_rate"),
        "mean_jaccard": estimate("mean_jaccard"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--slice", type=Path, nargs=2, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--gpu-ids", default="3,4")
    ap.add_argument("--command", required=True)
    ap.add_argument("--generation-command", default=None,
                    help=("the command(s) that generated the scoring slices; recorded in the "
                          "superseding run's command field"))
    ap.add_argument("--input-artifact", type=Path, action="append", default=[],
                    help="scoring-slice input consumed by this aggregate; repeat once per slice")
    ap.add_argument("--supersedes", default=None,
                    help="prior run_id whose identical aggregate this record supersedes")
    args = ap.parse_args()

    if len(args.git_commit) != 40 or any(c not in "0123456789abcdef" for c in args.git_commit):
        raise SystemExit("--git-commit must be a 40-character hexadecimal SHA")
    missing_inputs = [str(path) for path in args.input_artifact if not path.is_file()]
    if missing_inputs:
        raise SystemExit(f"input artifacts are missing: {missing_inputs}")
    expected, pairs_sha256, pairing_report = canonical_pairs(args.manifest)
    expected_keys = {row["pair_key"] for row in expected}
    expected_by_key = {row["pair_key"]: row for row in expected}
    payloads = [json.loads(path.read_text()) for path in args.slice]
    slices = {payload.get("slice") for payload in payloads}
    if slices != {"0of2", "1of2"}:
        raise SystemExit(f"expected exactly 0of2 and 1of2 slices, got {sorted(slices)}")
    if any(payload.get("pairs_sha256") != pairs_sha256 for payload in payloads):
        raise SystemExit("slice pair hashes do not match the manifest-derived pair hash")
    records = [row for payload in payloads for row in payload.get("records", [])]
    keys = [row.get("pair_key") for row in records]
    if len(keys) != len(set(keys)):
        raise SystemExit("open-ended slices contain duplicate pair keys")
    if set(keys) != expected_keys:
        raise SystemExit(
            f"slice union does not match manifest pairs: got {len(set(keys))}, "
            f"expected {len(expected_keys)}"
        )
    for row in records:
        expected_row = expected_by_key.get(row.get("pair_key"))
        if expected_row is None:
            raise SystemExit(f"record contains unknown pair key: {row.get('pair_key')!r}")
        for field in ("gt_case_id", "adversarial_case_id", "family", "image_group"):
            if row.get(field) != expected_row[field]:
                raise SystemExit(
                    f"record disagrees with manifest pairing for {row['pair_key']}: "
                    f"{field}={row.get(field)!r}, expected {expected_row[field]!r}"
                )
    if any(payload.get("schema") != "probmed-open-ended-polarity-v1" for payload in payloads):
        raise SystemExit("slice scoring schemas do not match")
    if any(payload.get("model") != args.model or payload.get("revision") != args.revision
           for payload in payloads):
        raise SystemExit("slice model/revision metadata do not match")

    # Preserve deterministic order in the committed per-case sidecar.
    records.sort(key=lambda row: row["pair_key"])
    summary = summarize_records(records, seed=args.seed, n_boot=args.n_boot)
    result_dir = args.results_dir
    metrics_dir = result_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "per_case.json").write_text(json.dumps(records, indent=2) + "\n")
    (metrics_dir / "summary.json").write_text(json.dumps({
        "experiment": "ProbMed #307 open-ended generation",
        "schema": "probmed-open-ended-polarity-v1",
        "model": args.model,
        "revision": args.revision,
        "pairs_sha256": pairs_sha256,
        "n_pairs": len(records),
        "pairing_report": pairing_report,
        **summary,
    }, indent=2) + "\n")
    input_metadata = [{
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    } for path in args.input_artifact]
    (result_dir / "pairing.json").write_text(json.dumps({
        "pairs_sha256": pairs_sha256,
        "n_pairs": len(records),
        "n_image_groups": len({row["image_group"] for row in records}),
        "slice_labels": sorted(slices),
        "pairing_report": pairing_report,
        "split_policy": "group-key-sorted deterministic slices; each question pair stays together",
        "generation_command": args.generation_command,
        "aggregate_command": args.command,
        "input_slices": input_metadata,
    }, indent=2) + "\n")

    environment = result_dir / "environment.txt"
    environment.write_text(
        "# ProbMed #307 open-ended generation; two H100 slices\n"
        f"# Python {platform.python_version()}\n"
        f"# Hardware: NVIDIA H100 80GB HBM3; GPU IDs {args.gpu_ids}\n"
        f"# Finished: {now()}\n"
    )
    committed = [metrics_dir / "summary.json", metrics_dir / "per_case.json", result_dir / "pairing.json"]
    input_artifacts = [{
        "name": f"input_slice_{index}",
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "committed": False,
    } for index, path in enumerate(args.input_artifact)]
    command = shlex.split(args.command)
    if args.generation_command:
        command = ["bash", "-lc", f"{args.generation_command} && {args.command}"]
    record = {
        "schema_version": 1,
        "run_id": args.run_id,
        "status": "completed",
        "task": "ProbMed #307 open-ended generation on the full paired test split",
        "started_at": min(
            payload.get("started_at") or payload.get("finished_at") or now()
            for payload in payloads
        ),
        "finished_at": now(),
        "git_commit": args.git_commit,
        "command": command,
        "model": {"name": args.model, "revision": args.revision},
        "method": {
            "readout": "open_ended_greedy_generation",
            "lens_checkpoint": None,
            "lens_checkpoint_sha256": None,
            "prompt_version": "vqa-image-question-v1",
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "probmed",
            "source": "https://huggingface.co/datasets/rippleripple/ProbMed",
            "manifest_sha256": sha256_file(args.manifest),
            "pairs_sha256": pairs_sha256,
            "n_cases": len(records),
            "seed": args.seed,
            "split_policy": "full test split; gt/adversarial question pairs grouped by image and split deterministically",
        },
        "environment": {
            "hardware": "NVIDIA H100 80GB HBM3",
            "gpu_ids": [int(item) for item in args.gpu_ids.split(",") if item.strip()],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(environment),
        },
        "artifacts": [artifact(path, result_dir) for path in committed] + input_artifacts,
        "metrics": scalar_metrics(summary),
        "limitations": [
            "ProbMed's intervention is a question swap on a fixed image, not an image swap; this is an adapted control-matrix arm.",
            "Polarity metrics score only responses beginning with an explicit yes/no; other responses remain unscorable.",
            "Exact-string equality is a rules-independent surface-level stability measure, not a semantic grounding judgement.",
            "Raw generations are retained outside the repository and are not part of the committed aggregate.",
            "The run record names and hashes the two scoring-slice JSON inputs; their raw generations remain outside the repository.",
        ],
    }
    if args.supersedes:
        record["supersedes"] = args.supersedes
    # Use the repository's authoritative JSON-schema validator.
    sys_path = Path(__file__).resolve().parent
    sys.path.insert(0, str(sys_path))
    from runrecord import schema_errors
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (result_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    checksum_paths = [result_dir / "run.json", environment, *committed]
    (result_dir / "checksums.sha256").write_text(
        "".join(f"{sha256_file(path)}  {path.name if path.parent == result_dir else path.relative_to(result_dir)}\n"
                for path in checksum_paths)
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
