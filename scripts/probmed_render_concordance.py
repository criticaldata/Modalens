#!/usr/bin/env python3
"""Scalar-versus-batched renderer concordance on the real checkpoint (PR #473 review, #311). GPU.

``MedGemmaLogitLens.render_batch`` is the opt-in right-padded path that produced the ProbMed
#311 frozen-replication stores (``scripts/run_probmed_commitment.py --batch-size 16``).  Its unit
tests pin position selection against the scalar path on a fake; this records the same check on
the actual checkpoint.  Every selected case is rendered twice with the same renderer: once through
the scalar path (a batch of one, no padding) and once inside a mixed-length right-padded batch,
and the two readouts are compared per case and per layer.  Argmax agreement at the final layer is
the readout-level criterion; the logit and residual differences are recorded as observed, because
batched bfloat16 kernels are not required to be bit-identical to the scalar ones.

Any manifest ``modalens.data.load_cases`` reads is accepted, so the check can run wherever the
checkpoint is even when the lane's own images are not staged.  The record names the manifest and
its hash and the dataset the cases came from.  With ``--pairing probmed`` the cases are the sorted
gt/hallucinated case ids of the first pairs from ``build_pairs_for_probmed``, i.e. the selection
and order the commitment runner renders; with ``--pairing cases`` they are the manifest's first
rows in manifest order.  In both modes every case is rendered CONCORDANT (its own image and
question) through ``_self_pair``, exactly as the commitment runner does.

Usage (one GPU):
    python scripts/probmed_render_concordance.py --manifest <manifest.csv> \
        --dataset-name vqa-rad --dataset-source <url> --pairing cases --n-cases 128 \
        --batch-size 16 --results-dir results/probmed/<run_id> --run-id <run_id> \
        --git-commit <sha40>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modalens.data import load_cases  # noqa: E402
from modalens.datasets.probmed import SOURCE_URL as PROBMED_SOURCE  # noqa: E402
from modalens.datasets.probmed import build_pairs_for_probmed  # noqa: E402
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, MedGemmaLogitLens  # noqa: E402
from modalens.residual_dtype import decode_bf16  # noqa: E402
from modalens.schema import Case, Condition  # noqa: E402
from run_probmed_commitment import _self_pair  # noqa: E402
from runrecord import schema_errors  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_cases(cases: list[Case], pairing: str, n_cases: int) -> list[Case]:
    by_id = {c.case_id: c for c in cases}
    if pairing == "probmed":
        pairs, _report = build_pairs_for_probmed(cases)
        need: set[str] = set()
        for pair in pairs:
            need.update((pair.gt_case_id, pair.adversarial_case_id))
            if len(need) >= n_cases:
                break
        ids = sorted(need)[:n_cases]
        return [by_id[cid] for cid in ids]
    if pairing == "cases":
        return cases[:n_cases]
    raise ValueError(f"unknown pairing {pairing!r}")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(a64 @ b64 / denom) if denom > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dataset-name", required=True,
                    help="dataset the manifest rows come from, recorded verbatim (probmed, vqa-rad, ...)")
    ap.add_argument("--dataset-source", default=None,
                    help="documented origin of the dataset; defaults to the ProbMed card for probmed")
    ap.add_argument("--pairing", choices=("probmed", "cases"), default="cases")
    ap.add_argument("--n-cases", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="defaults to the pinned rev for the 27B model")
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if len(args.git_commit) != 40 or any(c not in "0123456789abcdef" for c in args.git_commit):
        raise SystemExit("--git-commit must be a 40-character hexadecimal SHA")
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2, otherwise no row is ever padded")
    if args.n_cases < args.batch_size:
        raise SystemExit("--n-cases must be at least one full batch")
    source = args.dataset_source or (PROBMED_SOURCE if args.dataset_name == "probmed" else None)
    if source is None:
        raise SystemExit("--dataset-source is required for a dataset other than probmed")

    started_at = now()
    cases = load_cases(args.manifest)
    selected = select_cases(cases, args.pairing, args.n_cases)
    if len(selected) < args.batch_size:
        raise SystemExit(f"only {len(selected)} cases selected; need at least one full batch")
    pairs = [_self_pair(case) for case in selected]
    case_ids = [case.case_id for case in selected]
    pairs_sha = hashlib.sha256(json.dumps(case_ids).encode("utf-8")).hexdigest()

    revision = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else "main")
    renderer = MedGemmaLogitLens.load(["yes", "no"], model_name=args.model, revision=revision)
    print(f"readout: {renderer.readout_method}; cases={len(pairs)} batch_size={args.batch_size}",
          flush=True)

    # scalar path: one case per forward, no padding
    scalar_logits, scalar_resid, lengths = [], [], []
    for index, pair in enumerate(pairs):
        inputs = renderer.build_inputs(pair, Condition.CONCORDANT)
        lengths.append(int(inputs["attention_mask"].sum().item()))
        logits, resid = renderer(pair, Condition.CONCORDANT)
        scalar_logits.append(np.asarray(logits))
        scalar_resid.append(np.asarray(resid))
        if (index + 1) % 32 == 0 or index + 1 == len(pairs):
            print(f"  scalar {index + 1}/{len(pairs)}", flush=True)

    # batched path: the same cases in the same order, right-padded batches
    batched_logits, batched_resid, batches = [], [], []
    for start in range(0, len(pairs), args.batch_size):
        chunk = pairs[start:start + args.batch_size]
        inputs = renderer.build_inputs_batch(chunk, Condition.CONCORDANT)
        mask = inputs["attention_mask"]
        valid = [int(v) for v in mask.sum(dim=1).tolist()]
        width = int(mask.shape[1])
        logits, resid = renderer.render_batch(chunk, Condition.CONCORDANT)
        if logits.shape[0] != len(chunk) or resid.shape[0] != len(chunk):
            raise SystemExit("render_batch returned a different number of rows than cases")
        batches.append({
            "start": start,
            "n": len(chunk),
            "padded_width": width,
            "valid_lengths": valid,
            "n_padded_rows": sum(1 for v in valid if v < width),
        })
        for offset in range(len(chunk)):
            batched_logits.append(np.asarray(logits[offset]))
            batched_resid.append(np.asarray(resid[offset]))
        print(f"  batched {start + len(chunk)}/{len(pairs)} width={width} padded_rows="
              f"{batches[-1]['n_padded_rows']}", flush=True)

    rows = []
    for index, case in enumerate(selected):
        s, b = scalar_logits[index], batched_logits[index]
        rs, rb = scalar_resid[index], batched_resid[index]
        if s.shape != b.shape or rs.shape != rb.shape:
            raise SystemExit(f"shape mismatch for {case.case_id}: {s.shape} vs {b.shape}, "
                             f"{rs.shape} vs {rb.shape}")
        rs32, rb32 = decode_bf16(rs), decode_bf16(rb)
        abs_diff = np.abs(rs32 - rb32)
        rows.append({
            "case_id": case.case_id,
            "prompt_tokens": lengths[index],
            "scalar_final_answer": renderer.answer_labels[int(np.argmax(s[-1]))],
            "batched_final_answer": renderer.answer_labels[int(np.argmax(b[-1]))],
            "final_argmax_agree": bool(np.argmax(s[-1]) == np.argmax(b[-1])),
            "layer_argmax_agreement": float(np.mean(np.argmax(s, axis=1) == np.argmax(b, axis=1))),
            "scalar_final_margin": float(s[-1][0] - s[-1][1]),
            "batched_final_margin": float(b[-1][0] - b[-1][1]),
            "max_abs_logit_diff_final": float(np.max(np.abs(s[-1] - b[-1]))),
            "max_abs_logit_diff_all_layers": float(np.max(np.abs(s - b))),
            "residual_bitwise_identical_fraction": float(np.mean(rs == rb)),
            "residual_max_abs_diff": float(abs_diff.max()),
            "residual_max_rel_diff": float(np.max(abs_diff / (np.abs(rs32) + 1e-6))),
            "residual_final_layer_cosine": cosine(rs32[-1], rb32[-1]),
        })

    n = len(rows)
    n_layers = int(scalar_logits[0].shape[0])
    per_layer_agreement = [
        float(np.mean([np.argmax(scalar_logits[i][layer]) == np.argmax(batched_logits[i][layer])
                       for i in range(n)]))
        for layer in range(n_layers)
    ]
    summary = {
        "schema": "probmed-render-batch-concordance-v1",
        "purpose": ("scalar path versus right-padded render_batch on the same checkpoint; the "
                    "readout-level criterion is final-layer argmax agreement"),
        "model": args.model,
        "revision": revision,
        "dataset": args.dataset_name,
        "pairing": args.pairing,
        "n_cases": n,
        "n_layers": n_layers,
        "batch_size": args.batch_size,
        "n_batches": len(batches),
        "n_padded_rows": int(sum(b["n_padded_rows"] for b in batches)),
        "n_batches_with_padding": int(sum(1 for b in batches if b["n_padded_rows"] > 0)),
        "prompt_tokens_min": int(min(lengths)),
        "prompt_tokens_max": int(max(lengths)),
        "final_argmax_agreement_rate": float(np.mean([r["final_argmax_agree"] for r in rows])),
        "n_final_disagreements": int(sum(1 for r in rows if not r["final_argmax_agree"])),
        "all_layer_argmax_agreement_rate": float(np.mean([r["layer_argmax_agreement"] for r in rows])),
        "per_layer_argmax_agreement": per_layer_agreement,
        "max_abs_logit_diff_final": float(max(r["max_abs_logit_diff_final"] for r in rows)),
        "median_abs_logit_diff_final": float(np.median([r["max_abs_logit_diff_final"] for r in rows])),
        "max_abs_logit_diff_all_layers": float(max(r["max_abs_logit_diff_all_layers"] for r in rows)),
        "min_abs_final_margin_scalar": float(min(abs(r["scalar_final_margin"]) for r in rows)),
        "residual_bitwise_identical_fraction": float(np.mean([r["residual_bitwise_identical_fraction"] for r in rows])),
        "residual_max_abs_diff": float(max(r["residual_max_abs_diff"] for r in rows)),
        "residual_max_rel_diff": float(max(r["residual_max_rel_diff"] for r in rows)),
        "residual_final_layer_min_cosine": float(min(r["residual_final_layer_cosine"] for r in rows)),
        "batches": batches,
    }

    result_dir = args.results_dir
    metrics_dir = result_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (metrics_dir / "per_case.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    import torch
    import transformers
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [int(v) for v in visible.split(",") if v.strip().isdigit()] or ([0] if torch.cuda.is_available() else [])
    finished_at = now()
    environment = result_dir / "environment.txt"
    environment.write_text(
        "# ProbMed #311 render_batch concordance; scalar versus right-padded batched on one GPU\n"
        f"# Python {platform.python_version()}; torch {torch.__version__}; "
        f"transformers {transformers.__version__}\n"
        f"# Hardware: {gpu_name}; CUDA_VISIBLE_DEVICES={visible!r}; "
        f"SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID', '')}; node={platform.node()}\n"
        f"# Finished: {finished_at}\n",
        encoding="utf-8",
    )

    def artifact(name: str, path: Path, committed: bool) -> dict:
        return {"name": name, "path": name if committed else str(path),
                "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
                "committed": committed}

    limitations = [
        "This is a code-path concordance check of render_batch against the scalar path on the "
        "same checkpoint, not a scientific result; it makes no claim about grounding or "
        "false-premise acceptance.",
        "Batched bfloat16 kernels are not required to be bit-identical to the scalar ones; the "
        "logit and residual differences are recorded as observed, and final-layer argmax "
        "agreement is the readout-level criterion.",
    ]
    if args.dataset_name != "probmed":
        limitations.append(
            f"The cases come from the {args.dataset_name} manifest because ProbMed's gated images "
            "were not staged on the cluster that ran this check. The rendered prompt convention "
            "is the one the ProbMed commitment runner uses (image first, the bare question as "
            "the text block, no system prompt, prompt_version vqa-image-question-v1), so the "
            "right-padding and per-row position selection under test are the same code path; "
            "the ProbMed image statistics are not."
        )
    record = {
        "schema_version": 1,
        "run_id": args.run_id,
        "status": "completed",
        "task": ("ProbMed #311 render_batch concordance: scalar path versus right-padded batched "
                 "rendering on the real checkpoint"),
        "started_at": started_at,
        "finished_at": finished_at,
        "git_commit": args.git_commit,
        "command": ["python", "scripts/probmed_render_concordance.py", *sys.argv[1:]],
        "model": {"name": args.model, "revision": revision},
        "method": {
            "readout": "logit_lens",
            "lens_checkpoint": None,
            "lens_checkpoint_sha256": None,
            "prompt_version": renderer.prompt_version,
            "answer_labels": list(renderer.answer_labels),
        },
        "dataset": {
            "name": args.dataset_name,
            "source": source,
            "manifest_sha256": sha256_file(args.manifest),
            "pairs_sha256": pairs_sha,
            "n_cases": n,
            "seed": args.seed,
            "split_policy": (
                f"{args.pairing}: " + (
                    "sorted gt/hallucinated case ids of the first ProbMed pairs, the order the "
                    "commitment runner renders" if args.pairing == "probmed"
                    else "the manifest's first rows in manifest order"
                ) + f"; each case rendered CONCORDANT once scalar and once inside a right-padded "
                    f"batch of {args.batch_size} in the same order"
            ),
        },
        "environment": {
            "hardware": gpu_name,
            "gpu_ids": gpu_ids,
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(environment),
        },
        "artifacts": [
            artifact("metrics/summary.json", metrics_dir / "summary.json", True),
            artifact("metrics/per_case.json", metrics_dir / "per_case.json", True),
            artifact("input_manifest", args.manifest, False),
        ],
        "metrics": {
            "n_cases": n,
            "n_padded_rows": summary["n_padded_rows"],
            "final_argmax_agreement_rate": summary["final_argmax_agreement_rate"],
            "all_layer_argmax_agreement_rate": summary["all_layer_argmax_agreement_rate"],
            "max_abs_logit_diff_final": summary["max_abs_logit_diff_final"],
            "max_abs_logit_diff_all_layers": summary["max_abs_logit_diff_all_layers"],
            "residual_bitwise_identical_fraction": summary["residual_bitwise_identical_fraction"],
            "residual_max_rel_diff": summary["residual_max_rel_diff"],
            "residual_final_layer_min_cosine": summary["residual_final_layer_min_cosine"],
        },
        "limitations": limitations,
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (result_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    checksum_paths = [result_dir / "run.json", environment,
                      metrics_dir / "summary.json", metrics_dir / "per_case.json"]
    (result_dir / "checksums.sha256").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(result_dir)}\n" for p in checksum_paths),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "batches"}, indent=2))
    print(f"wrote {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
