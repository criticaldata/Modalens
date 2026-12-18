#!/usr/bin/env python3
"""ProbMed on the shared image-swap diagnostic used by the primary hypothesis.

The problem this fixes. CONTRIBUTING section 9 declares one primary hypothesis -- image-ignoring
cases commit at an earlier decoder layer than image-sensitive ones -- and defines the comparison
"causally by the swap", meaning an IMAGE swap. ProbMed's native manipulation is a QUESTION swap,
so the lane never produced the two groups that diagnostic needs.

The fix is not to reinterpret the hypothesis, it is to run the manipulation the hypothesis is
about. ProbMed images support an image swap perfectly well -- the mismatched-image arm already
showed 22.1% of answers change under a different patient's scan -- that arm just recorded final
answers rather than the per-layer trajectory the commitment layer needs.

So this caches each case TWICE, holding the question fixed and varying only the image:

    concordant  = the case's own scan
    discordant  = a real scan from a DIFFERENT image group

which is exactly the Pair contract the shared renderer and analyze_commitment.py already expect.
Nothing downstream is adapted or relabelled: on this store `image_ignoring` genuinely means "the
answer did not change when the image was swapped". The resulting cell is a cross-image diagnostic;
its terminally saturated medians must not be presented as confirmation of earlier commitment.

By default this uses the GROUND-TRUTH questions: a real clinical question about a real scan, which
is the closest analog to MIMIC's "report + does this X-ray show {finding}?". The ``--side
adversarial`` option applies the same decisive construction to the false-premise questions, while
the lane's primary false-premise-acceptance analysis remains a separate question-swap result.

Partner selection is deterministic conditional on the seed, never uses the same image group, and
records the source and partner case metadata so the decisive condition can be audited.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed, parse_label
from modalens.probmed_crossimage import (
    analyze_crossimage_rows,
    compare_concordant_readouts,
    choose_decisive_partners,
)
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, MedGemmaLogitLens
from modalens.schema import Condition, Pair


RUN_ID_RE = re.compile(
    r"^[0-9]{8}T[0-9]{6}Z-[a-z0-9-]+-[a-z0-9-]+-[0-9a-f]{7,12}-seed[0-9]+$"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit(explicit: str | None) -> str:
    value = explicit
    if value is None:
        try:
            value = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            value = ""
    if not re.fullmatch(r"[0-9a-f]{40}", value or ""):
        raise SystemExit(
            "a full 40-character git commit is required; run from a checkout or pass "
            "--git-commit"
        )
    return value


def _gpu_ids() -> list[int]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and all(part.strip().isdigit() for part in visible.split(",")):
        return [int(part.strip()) for part in visible.split(",")]
    return [0]


def _hardware() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            names = sorted(
                {torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())}
            )
            return ", ".join(names)
    except Exception:
        pass
    return platform.platform()


def _write_environment(path: Path, task: str) -> None:
    lines = [f"# {task}", platform.platform(), f"Python {platform.python_version()}"]
    for name in ("numpy", "torch", "transformers", "accelerate", "safetensors"):
        try:
            module = __import__(name)
            lines.append(f"{name}=={getattr(module, '__version__', 'unknown')}")
        except ImportError:
            lines.append(f"# {name} not installed")
    path.write_text("\n".join(lines) + "\n")


def _artifact(path: Path, result_dir: Path, committed: bool) -> dict:
    return {
        "name": (
            str(path.relative_to(result_dir)) if path.is_relative_to(result_dir) else path.name
        ),
        "path": (
            str(path.relative_to(result_dir)) if path.is_relative_to(result_dir) else str(path)
        ),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "committed": committed,
    }


def _write_run_record(
    *,
    result_dir: Path,
    run_id: str,
    task: str,
    started_at: str,
    finished_at: str,
    git_commit: str,
    command: list[str],
    model_name: str,
    model_revision: str,
    prompt_version: str,
    manifest: Path,
    pairs_path: Path,
    n_cases: int,
    seed: int,
    side: str,
    threshold: float,
    store_path: Path,
    limitations: list[str],
) -> None:
    if not RUN_ID_RE.fullmatch(run_id):
        raise SystemExit(f"run_id does not match the repository schema: {run_id!r}")
    environment = result_dir / "environment.txt"
    _write_environment(environment, task)
    committed_paths = [
        result_dir / "metrics" / "summary.json",
        result_dir / "metrics" / "per_case.json",
        result_dir / "probmed_families.json",
        result_dir / "probmed_swap_pairing.json",
        result_dir / "probmed_crossimage_analysis.json",
    ]
    missing = [str(path) for path in committed_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"cannot write a complete ProbMed record; missing artifacts: {missing}")
    summary = json.loads((result_dir / "metrics" / "summary.json").read_text())
    metrics = {
        key: value
        for key, value in summary.items()
        if isinstance(value, (int, float, str, bool)) or value is None
    }
    metrics["commitment_threshold"] = threshold
    metrics["source_question_side"] = side
    metrics["provenance_record"] = "probmed-specific writer; nested analysis stays in sidecars"
    artifacts = [_artifact(path, result_dir, True) for path in committed_paths]
    if store_path.is_file():
        artifacts.append(_artifact(store_path, result_dir, False))
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task,
        "started_at": started_at,
        "finished_at": finished_at,
        "git_commit": git_commit,
        "command": command,
        "model": {"name": model_name, "revision": model_revision},
        "method": {
            "readout": "logit_lens",
            "lens_checkpoint": None,
            "lens_checkpoint_sha256": None,
            "prompt_version": prompt_version,
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "probmed",
            "source": "https://huggingface.co/datasets/rippleripple/ProbMed",
            "manifest_sha256": _sha256(manifest),
            "pairs_sha256": _sha256(pairs_path),
            "n_cases": n_cases,
            "seed": seed,
            "split_policy": (
                "gt questions only; decisive opposite-polarity partner from a different "
                "ProbMed image group; no random fallback"
            ),
        },
        "environment": {
            "hardware": _hardware(),
            "gpu_ids": _gpu_ids(),
            "capture_file": "environment.txt",
            "capture_sha256": _sha256(environment),
        },
        "artifacts": artifacts,
        "metrics": metrics,
        "limitations": limitations,
    }
    (result_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    checksum_paths = [result_dir / "run.json", environment, *committed_paths]
    if store_path.is_file():
        checksum_paths.append(store_path)
    checksum_lines = []
    for path in checksum_paths:
        name = str(path.relative_to(result_dir)) if path.is_relative_to(result_dir) else str(path)
        checksum_lines.append(f"{_sha256(path)}  {name}")
    (result_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out-store", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--side", choices=["gt", "adversarial"], default="gt",
                    help="which question side to hold fixed while swapping the image")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=3000,
                    help="cluster-bootstrap resamples for the descriptive sidecar")
    ap.add_argument(
        "--question-swap-store",
        default=None,
        help=(
            "optional same-image question-swap .npz for a CPU-only concordance check; "
            "only case_ids.npy and concordant.npy are read"
        ),
    )
    ap.add_argument("--git-commit", default=None,
                    help="full producing commit when running from a non-git checkout")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    started_at = _now()
    commit = _git_commit(args.git_commit)
    if args.bootstrap < 0:
        raise SystemExit("--bootstrap must be non-negative")

    cases = load_cases(args.manifest)
    by_id = {c.case_id: c for c in cases}
    pairs, report = build_pairs_for_probmed(cases)
    if args.limit is not None:
        if args.limit <= 0:
            raise SystemExit("--limit must be positive")
        pairs = pairs[: args.limit]
    pick = "gt_case_id" if args.side == "gt" else "adversarial_case_id"
    requested_cids = [getattr(p, pick) for p in pairs]
    print(f"side={args.side} n_cases={len(requested_cids)} pairing={report}", flush=True)

    # A random different image is not sufficient: if neither scan carries the attribute, the
    # correct answer is the same for both and an unchanged answer is not evidence of image
    # ignoring. The helper therefore requires an opposite-polarity, opposite-answer partner.
    partner_records, excluded, partner_stats = choose_decisive_partners(
        cases, requested_cids, seed=args.seed
    )
    cids = [c for c in requested_cids if c in partner_records]
    if not cids:
        raise SystemExit("no decisive cross-image partners available")
    if partner_stats["n_self_pairs"] or partner_stats["n_same_group_pairs"]:
        raise SystemExit(
            "partner assignment invalid: "
            f"{partner_stats['n_self_pairs']} self-pairs, "
            f"{partner_stats['n_same_group_pairs']} same-group"
        )
    print(
        f"DECISIVE partners: {len(cids)} usable, {len(excluded)} excluded for having no image "
        f"that supplies the opposite answer ({partner_stats['coverage']:.1%} coverage)",
        flush=True,
    )
    print(
        "partners verified: 0 self-pairs, 0 same-group, "
        f"{partner_stats['n_distinct_partner_images']} distinct partner images",
        flush=True,
    )

    rev = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else "main")
    renderer = MedGemmaLogitLens.load(["yes", "no"], model_name=args.model, revision=rev)

    con, dis, resid, kept = [], [], [], []
    for k, cid in enumerate(cids):
        c = by_id[cid]
        pair = Pair(
            case_id=cid,
            report=c.report,
            concordant_image_id=c.image_id,
            discordant_image_id=partner_records[cid].partner_image_id,
            swap_source="probmed-cross-image-decisive",
            question=c.question,
            answer=c.answer,
        )
        lc, rc = renderer(pair, Condition.CONCORDANT)      # own scan
        ld, _ = renderer(pair, Condition.DISCORDANT)       # a different patient's scan
        con.append(np.asarray(lc))
        dis.append(np.asarray(ld))
        resid.append(np.asarray(rc))
        kept.append(cid)
        if (k + 1) % 200 == 0:
            print(f"  cached {k + 1}/{len(cids)} cases", flush=True)

    store = ReadoutStore(
        case_ids=kept, concordant=np.stack(con), discordant=np.stack(dis),
        all_layer_residual=np.stack(resid), answer_labels=["yes", "no"],
        readout_method=renderer.readout_method, model_name=renderer.model_name,
        model_revision=renderer.model_revision, prompt_version=renderer.prompt_version)
    out_store = store.save(args.out_store)
    print(f"store -> {out_store}", flush=True)
    question_swap_concordance = {
        "agreement_rate": None,
        "agreement_definition": "final_layer_argmax",
        "status": "not_estimated_in_this_cross_image_run",
        "reason": (
            "This artifact evaluates the decisive cross-image manipulation; it does not "
            "reuse or recompute the separate same-image question-swap store."
        ),
    }
    if args.question_swap_store:
        reference_store = Path(args.question_swap_store)
        if not reference_store.is_file():
            raise SystemExit(f"question-swap reference store does not exist: {reference_store}")
        if reference_store.resolve() == Path(args.out_store).resolve():
            raise SystemExit("question-swap reference store must differ from --out-store")
        question_swap_concordance = compare_concordant_readouts(out_store, reference_store)
        question_swap_concordance["reference_store_sha256"] = _sha256(reference_store)
        print(
            "question-swap concordance: "
            f"{question_swap_concordance['agreement_rate']:.4f} over "
            f"{question_swap_concordance['n_compared']} common cases",
            flush=True,
        )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    families = {c: parse_label(by_id[c].label)["family"] for c in kept}
    (results_dir / "probmed_families.json").write_text(json.dumps(families, indent=2) + "\n")
    pairing_payload = {
        "swap": (
            "cross-image, DECISIVE (partner has the same normalised question and the "
            "opposite source answer)"
        ),
        "why": ("a random different image is not decisive: if neither scan carries the attribute "
                "the correct answer is the same for both and an unchanged answer is correct "
                "behaviour, not image-ignoring. This mirrors VQA-RAD's opposite-answer pairing."),
        "n_requested": len(requested_cids),
        "n_used": len(kept),
        "source_question_side": args.side,
        "n_excluded_no_decisive_partner": len(excluded),
        "coverage": round(float(partner_stats["coverage"]), 4),
        "seed": args.seed,
        "n_self_pairs": int(partner_stats["n_self_pairs"]),
        "n_same_group_pairs": int(partner_stats["n_same_group_pairs"]),
        "n_distinct_partner_images": int(partner_stats["n_distinct_partner_images"]),
        "note_within_patient": ("MIMIC's within-patient swap is impossible on ProbMed: 1712 of "
                                "1718 image groups hold exactly one image, so cross-image is the "
                                "only available swap and this lane sits with VQA-RAD/SLAKE on "
                                "swap type rather than with MIMIC."),
        "excluded_case_ids": excluded,
        "partners": {c: partner_records[c].partner_image_id for c in kept},
        "partner_records": {c: partner_records[c].as_dict() for c in kept},
        "question_swap_concordance": question_swap_concordance,
    }
    pairing_path = results_dir / "probmed_swap_pairing.json"
    pairing_path.write_text(json.dumps(pairing_payload, indent=2, sort_keys=True) + "\n")

    cmd = [sys.executable, "scripts/analyze_commitment.py", "--store", str(out_store),
           "--out-dir", str(results_dir), "--run-id", args.run_id,
           "--threshold", str(args.threshold)]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    # The shared analyzer's `earlier_commitment_test` is a case-level distributional test.  On
    # this cell both medians are pinned at the terminal layer, so exposing its p-value under the
    # shared primary key would invite a false median-separation reading in downstream tables.
    # Preserve the exact test in a top-level ProbMed sidecar, where the paper builder does not
    # mistake it for a confirmatory result, and replace the shared summary field with a structured
    # non-separation verdict.
    summary_path = results_dir / "metrics" / "summary.json"
    summary = json.loads(summary_path.read_text())
    case_level_test = summary.get("earlier_commitment_test")
    analysis = analyze_crossimage_rows(
        json.loads((results_dir / "metrics" / "per_case.json").read_text()),
        families,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    analysis["case_level_mann_whitney"] = case_level_test
    analysis["case_level_mann_whitney_interpretation"] = (
        "The stored p_less is a case-level stochastic-ordering result. It is not evidence of "
        "different medians or equivalence because both observed medians are terminal."
    )
    (results_dir / "probmed_crossimage_analysis.json").write_text(
        json.dumps(analysis, indent=2) + "\n"
    )
    summary["earlier_commitment_test"] = {
        "u": case_level_test.get("u") if isinstance(case_level_test, dict) else None,
        "p_less": None,
        "n_ignoring": (
            case_level_test.get("n_ignoring") if isinstance(case_level_test, dict) else None
        ),
        "n_grounded": (
            case_level_test.get("n_grounded") if isinstance(case_level_test, dict) else None
        ),
        "verdict": "not_a_median_separation_result",
    }
    summary["commitment_verdict"] = "terminally_saturated_medians_with_lower_tail_difference"
    summary["commitment_analysis_artifact"] = "probmed_crossimage_analysis.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    finished_at = _now()
    limitations = [
        "Logit-lens readout, not a trained MedGemma tuned lens; this is a cross-image diagnostic "
        "and not a tuned-lens confirmation.",
        f"The decisive partner subset contains {len(kept)} of {len(requested_cids)} requested "
        f"{args.side} cases ({partner_stats['coverage']:.1%}); {len(excluded)} cases have no "
        "opposite-answer partner and are excluded rather than randomly paired.",
        "The retained cell contains only the families listed in probmed_families.json; absent "
        "families are not represented by zeroes.",
        "Never-diverged rows are excluded from commitment-depth summaries; they are not layer-zero "
        "commitments, and still-apart rows enter at the terminal depth.",
        "Image-sensitive means that the final answer changed under the decisive image swap; it "
        "does not certify clinical correctness.",
        "The case-level Mann-Whitney result is retained in probmed_crossimage_analysis.json; the "
        "summary marks it as not a median-separation result because both observed medians are "
        "terminal.",
    ]
    task = (
        "ProbMed decisive cross-image commitment diagnostic: fixed question, opposite-answer "
        "partner, image-ignoring versus image-sensitive commitment depth"
    )
    _write_run_record(
        result_dir=results_dir,
        run_id=args.run_id,
        task=task,
        started_at=started_at,
        finished_at=finished_at,
        git_commit=commit,
        command=[sys.executable, *sys.argv],
        model_name=renderer.model_name,
        model_revision=renderer.model_revision,
        prompt_version=renderer.prompt_version,
        manifest=Path(args.manifest),
        pairs_path=pairing_path,
        n_cases=len(kept),
        seed=args.seed,
        side=args.side,
        threshold=args.threshold,
        store_path=Path(out_store),
        limitations=limitations,
    )
    subprocess.run(
        [sys.executable, "scripts/validate_probmed_record.py", str(results_dir / "run.json")],
        check=True,
    )
    print(f"IMAGESWAP_DONE {args.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
