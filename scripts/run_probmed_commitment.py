#!/usr/bin/env python3
"""ProbMed end-to-end commitment run (PM-EXP #122). GPU.

ProbMed's manipulation is a QUESTION swap (gt vs hallucinated attribute on the same image),
not an image swap, so it does not go through `modalens cache` (which swaps images). Instead:

  1. `build_pairs_for_probmed` -> gt<->adversarial pairs (#108).
  2. render EACH case CONCORDANT (its own image+question) via the shared `MedGemmaLogitLens`.
  3. assemble a ReadoutStore where concordant = gt-case readout, discordant = adversarial-case
     readout -- so the shared trajectory/commitment analysis sees "does the answer diverge
     between the real and the hallucinated question", i.e. did the model reject the false premise.
  4. hand the store to the shared `scripts/analyze_commitment.py` (unchanged).
  5. write a per-family map so the headline metrics can be split (PM-02 #106).

No shared-code change: the renderer/analysis are reused as-is; only the pairing + store
assembly are ProbMed-specific.

Usage (on the box, one GPU):
    export HF_TOKEN="$(cat .hf_token)" HF_HOME=/data/PROJECTS/modalens/hf_cache
    CUDA_VISIBLE_DEVICES=1 python scripts/run_probmed_commitment.py \
        --manifest probmed_manifest.csv --model google/medgemma-27b-it \
        --out-store store.npz --results-dir results/probmed/<run_id> --run-id <run_id>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.residual_dtype import STORAGE_KIND
from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, MedGemmaLogitLens, MedGemmaTunedLens
from modalens.schema import Case, Condition, Pair


def _self_pair(case: Case) -> Pair:
    """A trivial pair so the shared renderer scores one case CONCORDANT (its own image+question)."""
    return Pair(
        case_id=case.case_id,
        report=case.report,
        concordant_image_id=case.image_id,
        discordant_image_id=case.image_id,
        swap_source="probmed-self",
        question=case.question,
        answer=case.answer,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="defaults to the pinned rev for the 27B model")
    ap.add_argument("--out-store", required=True)
    ap.add_argument("--results-dir", required=True, help="results/probmed/<run_id>")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap the number of adversarial pairs")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help=(
            "number of gt/hallucinated cases rendered per forward; 1 preserves the legacy "
            "scalar path, larger values use the opt-in batched renderer"
        ),
    )
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--lens-resource", default=None,
                    help="GL-03 tuned-lens checkpoint dir; omit for the logit lens. The "
                         "pre-registered confirmatory cell for this lane is the tuned "
                         "lens (#226), which CONTRIBUTING section 7 calls the scientific "
                         "readout and which every logit-lens record calls a sanity pass.")
    args = ap.parse_args()

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")

    cases = load_cases(args.manifest)
    by_id = {c.case_id: c for c in cases}
    pairs, report = build_pairs_for_probmed(cases)
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit("no adversarial pairs; check the manifest")
    print(f"pairs={len(pairs)} pairing_report={report}")

    revision = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else "main")
    if args.lens_resource:
        renderer = MedGemmaTunedLens.load(["yes", "no"], lens_resource=args.lens_resource,
                                          model_name=args.model, revision=revision)
    else:
        renderer = MedGemmaLogitLens.load(["yes", "no"], model_name=args.model, revision=revision)
    print(f"readout: {renderer.readout_method}", flush=True)

    need = sorted({p.gt_case_id for p in pairs} | {p.adversarial_case_id for p in pairs})
    readouts: dict[str, np.ndarray] = {}
    residuals: dict[str, np.ndarray] = {}
    if args.batch_size > 1 and isinstance(renderer, MedGemmaTunedLens):
        raise SystemExit("--batch-size > 1 is currently supported for the logit lens only")
    for start in range(0, len(need), args.batch_size):
        batch_ids = need[start : start + args.batch_size]
        batch_pairs = [_self_pair(by_id[cid]) for cid in batch_ids]
        if args.batch_size == 1:
            logits, resid = renderer(batch_pairs[0], Condition.CONCORDANT)
            logits = np.asarray(logits)[None, ...]
            resid = np.asarray(resid)[None, ...]
        else:
            logits, resid = renderer.render_batch(batch_pairs, Condition.CONCORDANT)
        for offset, cid in enumerate(batch_ids):
            readouts[cid] = np.asarray(logits[offset])
            residuals[cid] = np.asarray(resid[offset])
        done = start + len(batch_ids)
        if done % 50 == 0 or done == len(need):
            print(
                f"  cached {done}/{len(need)} cases (batch_size={args.batch_size})",
                flush=True,
            )

    concordant = np.stack([readouts[p.gt_case_id] for p in pairs])          # gt-question readout
    discordant = np.stack([readouts[p.adversarial_case_id] for p in pairs])  # hallucinated-question
    all_layer = np.stack([residuals[p.gt_case_id] for p in pairs])
    case_ids = [p.gt_case_id for p in pairs]

    # The renderer hands back residuals already bf16-encoded (#403); tag the store with what
    # it actually holds rather than leaving it untagged, which reads as legacy float16 and
    # decodes to garbage (#413). Same dtype-derivation cache_readouts uses.
    residual_storage = STORAGE_KIND if all_layer.dtype == np.uint16 else str(all_layer.dtype)

    store = ReadoutStore(
        case_ids=case_ids,
        concordant=concordant,
        discordant=discordant,
        all_layer_residual=all_layer,
        answer_labels=["yes", "no"],
        readout_method=renderer.readout_method,
        model_name=renderer.model_name,
        model_revision=renderer.model_revision,
        prompt_version=renderer.prompt_version,
        residual_storage=residual_storage,
    )
    out_store = store.save(args.out_store)
    print(f"store: concordant={concordant.shape} discordant={discordant.shape} -> {out_store}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    # per-family map for the PM-02 #106 breakdown of the shared metrics
    (results_dir / "probmed_families.json").write_text(
        json.dumps({p.gt_case_id: p.family for p in pairs}, indent=2)
    )

    # hand off to the shared, unchanged commitment analysis
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(repo_root / "scripts" / "analyze_commitment.py"), "--store", str(out_store),
           "--out-dir", str(results_dir), "--run-id", args.run_id, "--threshold", str(args.threshold)]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=repo_root)

    _relabel_axis(results_dir)
    print(f"done -> {results_dir}")
    return 0


def _relabel_axis(results_dir: Path) -> None:
    """Emit probmed_summary.json with the CORRECT axis names (#239).

    The store is a QUESTION swap (gt vs hallucinated question, same image), so the shared
    analyze_commitment metrics named for an IMAGE swap do not mean what they say on ProbMed, and
    its ``earlier_commitment_test`` is NOT EV-01 (no image varied).

    ``image_ignoring_rate`` is ANSWER AGREEMENT between the gt and hallucinated question -- it is
    NOT the hallucination rate, which an earlier version of this function wrongly claimed. Agreement
    counts a gt-miss plus a correct rejection (no/no) as a hallucination, and misses a gt-miss plus
    an acceptance (no/yes). The two coincide only when gt-side accuracy is ~100%; on the 27B full
    run gt accuracy is 92.1% and agreement reads 0.3113 where the true FPA is 0.2848 (per family the
    gap tracks gt accuracy: grounding 0.5706 vs a true 0.4411 at 70.0% gt accuracy). For any
    hallucination-rate claim run ``scripts/summarize_probmed_fpa.py``, which scores each question
    on its own answer. The shared summary.json is left untouched (its names are the generic
    pipeline's).
    """
    shared = json.loads((results_dir / "metrics" / "summary.json").read_text())
    ig = shared.get("image_ignoring_rate")
    out = {
        "manipulation": "adversarial_question_swap",
        "axis": "question swap, same image (answer agreement + commitment depth)",
        "WARNING": (
            "NOT the image-grounding axis, and NOT the hallucination rate. 'image_ignoring_rate' "
            "here = the model gave the SAME answer to the gt and the hallucinated question "
            "(answer agreement), which over-counts no/no and misses no/yes: 0.3113 agreement vs "
            "0.2848 true FPA on the 27B full run. Use scripts/summarize_probmed_fpa.py for "
            "hallucination rates. The shared earlier_commitment_test is NOT EV-01 (no image "
            "varied). Do not pool these with MIMIC/VQA-RAD/SLAKE/OmniMedVQA image_ignoring or "
            "EV-01 numbers."
        ),
        "answer_agreement_rate_NOT_fpa": ig,
        "n_answer_agreement": shared.get("n_image_ignoring"),
        "median_commitment_layer_agreeing": shared.get("median_commitment_layer_ignoring"),
        "median_commitment_layer_diverging": shared.get("median_commitment_layer_grounded"),
        "agreeing_commit_earlier_test": shared.get("earlier_commitment_test"),
        "shared_metrics_verbatim": shared,
    }
    (results_dir / "metrics" / "probmed_summary.json").write_text(json.dumps(out, indent=2))
    print(f"relabeled ProbMed axis -> {results_dir / 'metrics' / 'probmed_summary.json'}")


if __name__ == "__main__":
    raise SystemExit(main())
