#!/usr/bin/env python3
"""SLAKE abstention / AURC on real MedGemma answers (#174 / MIMIC #161).

1. Generate greedy yes/no answers (concordant condition) for correctness.
2. Draw K temperature samples per case for semantic-entropy baseline.
3. Fit the image-ignoring probe on a study-grouped train split; score held-out test.
4. Report AURC + risk-coverage for:
     - probe keep-confidence = 1 - P(image-ignoring)
     - max-softmax confidence (from final-token yes/no logits)
     - semantic-entropy keep-confidence = -H(sample answers)
     - random ranking (chance floor)

Lower AURC is better. GPU required for generations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.cache import ReadoutStore
from modalens.eval import confidence_deferral, semantic_entropy
from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.trajectory import analyze_case, partition_commitment, softmax


def risk_coverage_tie_averaged(
    confidence: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Risk-coverage with order-invariant handling of confidence ties.

    Within a tied confidence block, expected cumulative error grows by the block
    error rate (not by an arbitrary argsort permutation). Needed on SLAKE yes/no
    where max-softmax and semantic entropy are heavily tied.
    """
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    if conf.shape != corr.shape or conf.ndim != 1:
        raise ValueError("confidence and correct must be 1-D arrays of equal length")
    n = conf.size
    order = np.argsort(-conf, kind="mergesort")
    conf_s = conf[order]
    corr_s = corr[order]
    risk = np.empty(n, dtype=float)
    cum_err = 0.0
    taken = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and conf_s[j + 1] == conf_s[i]:
            j += 1
        m = j - i + 1
        block_err = float((~corr_s[i : j + 1]).sum())
        for t in range(1, m + 1):
            taken += 1
            risk[taken - 1] = (cum_err + block_err * (t / m)) / taken
        cum_err += block_err
        i = j + 1
    coverage = np.arange(1, n + 1, dtype=float) / n
    return coverage, risk, float(np.mean(risk))


def _load_model(model_id: str, revision: str, device: str):
    proc = AutoProcessor.from_pretrained(model_id, revision=revision)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map=device
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, device_map=device
        )
    model.eval()
    return model, proc, model.model.language_model.norm, model.get_output_embeddings()


def _answer_ids(proc) -> list[int]:
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


def _render(proc, model, question: str, image: Image.Image):
    msgs = messages_for(image, question)
    return proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)


@torch.inference_mode()
def _yes_no_from_logits(norm, head, hidden_last, answer_ids: list[int]) -> tuple[int, np.ndarray]:
    """Return (pred_idx, softmax over yes/no) from last-token residual."""
    logits = head(norm(hidden_last.to(head.weight.dtype)))
    yn = logits[answer_ids].float().cpu().numpy()
    probs = softmax(yn[None, :], axis=-1)[0]
    return int(probs.argmax()), probs


@torch.inference_mode()
def forward_yes_no(
    model, proc, norm, head, question, image, answer_ids, k: int, temperature: float, seed: int
):
    """One forward: greedy yes/no + K multinomial samples over yes/no logits."""
    inputs = _render(proc, model, question, image)
    out = model(**inputs, output_hidden_states=True)
    resid = out.hidden_states[-1][0, -1]
    pred, probs = _yes_no_from_logits(norm, head, resid, answer_ids)
    logits = head(norm(resid.to(head.weight.dtype)))[answer_ids].float()
    samp_probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
    rng = torch.Generator(device=samp_probs.device)
    rng.manual_seed(seed)
    draws = torch.multinomial(samp_probs, num_samples=k, replacement=True, generator=rng)
    return pred, probs, [int(x) for x in draws.cpu().tolist()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument(
        "--pairs",
        default="/data/PROJECTS/modalens/data/slake/pairs_full.json",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-epochs", type=int, default=200)
    ap.add_argument(
        "--probe-layer",
        type=int,
        default=None,
        help="Pin probe layer (default: commitment median unless held-out train AUROC clearly prefers another)",
    )
    ap.add_argument(
        "--layer-select-val-fraction",
        type=float,
        default=0.25,
        help="Fraction of train studies held out for layer selection (not the AURC test set)",
    )
    ap.add_argument(
        "--layer-select-margin",
        type=float,
        default=0.02,
        help="Require held-out AUROC to beat the commitment layer by this margin to override the pin",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("need all_layer_residual for the probe")
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    n = len(store.case_ids)
    if args.limit > 0:
        n = min(n, args.limit)
        ordered = ordered[:n]
        # slice store views
        case_ids = list(store.case_ids)[:n]
        X = np.nan_to_num(np.asarray(store.all_layer_residual[:n], dtype=np.float32))
        con = store.concordant[:n]
        dis = store.discordant[:n]
    else:
        case_ids = list(store.case_ids)
        X = np.nan_to_num(np.asarray(store.all_layer_residual, dtype=np.float32))
        con, dis = store.concordant, store.discordant

    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    label_to_idx = {name: i for i, name in enumerate(labels)}
    gold = np.array([label_to_idx[str(p["label"]).lower()] for p in ordered], dtype=int)
    study_ids = np.array(
        [Path(p["concordant_image_id"]).parent.name for p in ordered], dtype=object
    )
    y_ign = np.array(
        [
            int(analyze_case(str(case_ids[i]), con[i], dis[i]).image_ignoring)
            for i in range(n)
        ],
        dtype=int,
    )

    print(f"loading MedGemma for N={n} generations (K={args.k_samples})...")
    model, proc, norm, head = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    greedy_pred = np.empty(n, dtype=int)
    max_prob = np.empty(n, dtype=float)
    sample_clusters: list[list[int]] = []
    for i, p in enumerate(ordered):
        img = Image.open(p["concordant_image_id"]).convert("RGB")
        pred, probs, samples = forward_yes_no(
            model, proc, norm, head, p["report"], img, answer_ids,
            k=args.k_samples, temperature=args.temperature, seed=args.seed + i,
        )
        greedy_pred[i] = pred
        max_prob[i] = float(probs.max())
        sample_clusters.append(samples)
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f"  generated {i+1}/{n}")

    correct = greedy_pred == gold
    print(f"greedy accuracy={correct.mean():.3f}")

    # Probe on study-grouped split
    tr, te = patient_grouped_split(study_ids, test_fraction=args.test_fraction, seed=args.seed)
    print(f"split train={len(tr)} test={len(te)}")

    def _auroc(y_true, scores):
        y = np.asarray(y_true).astype(int)
        n_pos = int(y.sum())
        n_neg = int((y == 0).sum())
        if n_pos == 0 or n_neg == 0:
            return 0.5
        order = np.argsort(scores)
        ranks = np.empty(len(scores), dtype=float)
        ranks[order] = np.arange(1, len(scores) + 1)
        # mid-ranks for exact score ties
        s_sorted = np.asarray(scores)[order]
        i = 0
        while i < len(s_sorted):
            j = i
            while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
                j += 1
            if j > i:
                ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
            i = j + 1
        return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    # Established SLAKE commitment depth (diverged image-ignoring only).
    ign_part = partition_commitment(
        [
            analyze_case(str(case_ids[i]), con[i], dis[i])
            for i in range(n)
            if y_ign[i] == 1
        ]
    )
    commitment_layer = (
        round(ign_part.median) if ign_part.median is not None else 20
    )
    # Residual tensors are indexed 0 .. n_layers-1; rounded median can land on
    # n_layers (post-final residual) for late-committing datasets like SLAKE.
    n_layers = int(X.shape[1])
    commitment_layer_raw = commitment_layer
    commitment_layer = max(0, min(commitment_layer, n_layers - 1))

    # Layer selection on a held-out slice of *train* studies (in-sample AUROC is
    # separable by construction at 5376 dims / 130 cases — argmax was a tie-break to 0).
    fit_idx, val_idx = patient_grouped_split(
        study_ids[tr],
        test_fraction=args.layer_select_val_fraction,
        seed=args.seed + 11,
    )
    fit_cases = tr[fit_idx]
    val_cases = tr[val_idx]
    print(
        f"layer-select fit={len(fit_cases)} val={len(val_cases)} "
        f"commitment_layer={commitment_layer}"
        + (
            f" (clamped from {commitment_layer_raw})"
            if commitment_layer_raw != commitment_layer
            else ""
        )
    )
    select_probes = fit_layer_probes(X[fit_cases], y_ign[fit_cases], epochs=args.probe_epochs)
    heldout_aurocs = [
        _auroc(y_ign[val_cases], select_probes.probes[li].predict_proba(X[val_cases, li, :]))
        for li in range(n_layers)
    ]
    heldout_best = int(np.argmax(heldout_aurocs))
    if args.probe_layer is not None:
        best_layer = int(args.probe_layer)
        layer_rule = "cli_pin"
    elif (
        heldout_aurocs[heldout_best]
        > heldout_aurocs[commitment_layer] + args.layer_select_margin
    ):
        best_layer = heldout_best
        layer_rule = "heldout_train_auroc"
    else:
        best_layer = commitment_layer
        layer_rule = "commitment_layer_pin"

    # Final probe for AURC: fit on the full train split at the chosen layer family.
    probes = fit_layer_probes(X[tr], y_ign[tr], epochs=args.probe_epochs)
    p_ign_te = probes.probes[best_layer].predict_proba(X[te, best_layer, :])
    # keep-confidence: high = answer (not defer)
    probe_conf = 1.0 - p_ign_te
    maxprob_conf = max_prob[te]  # high = confident keep
    # semantic entropy: high = defer -> keep = -H
    se = semantic_entropy(sample_clusters)
    se_conf = -se[te]
    # random
    rng = np.random.default_rng(args.seed + 7)
    random_conf = rng.random(len(te))

    correct_te = correct[te]
    methods = {
        "probe_1_minus_p_ignoring": probe_conf,
        "max_softmax": maxprob_conf,
        "neg_semantic_entropy": se_conf,
        "random": random_conf,
    }
    # also report deferral-form baseline from eval.confidence_deferral inverted
    methods["one_minus_confidence_deferral"] = 1.0 - confidence_deferral(max_prob[te])

    results = {}
    for name, conf in methods.items():
        coverage, risk, aurc_val = risk_coverage_tie_averaged(conf, correct_te)
        results[name] = {
            "aurc": float(aurc_val),
            "coverage": [round(float(x), 4) for x in coverage[:: max(1, len(coverage) // 20)]],
            "risk": [round(float(x), 4) for x in risk[:: max(1, len(risk) // 20)]],
        }
        print(f"  AURC[{name}]={aurc_val:.4f}")

    # ranking: lower AURC better
    ranked = sorted(results.items(), key=lambda kv: kv[1]["aurc"])
    probe_aurc = results["probe_1_minus_p_ignoring"]["aurc"]
    best_confidence_baseline = min(
        results["max_softmax"]["aurc"],
        results["neg_semantic_entropy"]["aurc"],
    )
    random_aurc = results["random"]["aurc"]
    summary = {
        "issue": 174,
        "task": "SLAKE abstention / AURC on real generations",
        "source_store": str(args.store),
        "model": args.model,
        "revision": args.revision,
        "n_cases": int(n),
        "n_train": len(tr),
        "n_test": len(te),
        "greedy_accuracy_full": float(correct.mean()),
        "greedy_accuracy_test": float(correct_te.mean()),
        "error_rate_test": float(1.0 - correct_te.mean()),
        "image_ignoring_rate": float(y_ign.mean()),
        "k_samples": args.k_samples,
        "temperature": args.temperature,
        "probe_layer": best_layer,
        "probe_layer_selection": {
            "rule": layer_rule,
            "commitment_layer": commitment_layer,
            "commitment_layer_raw": commitment_layer_raw,
            "n_residual_layers": n_layers,
            "commitment_never_diverged_rate": float(ign_part.never_diverged_rate),
            "heldout_best_layer": heldout_best,
            "heldout_auroc_at_commitment": float(heldout_aurocs[commitment_layer]),
            "heldout_auroc_at_selected": float(heldout_aurocs[best_layer]),
            "heldout_auroc_at_heldout_best": float(heldout_aurocs[heldout_best]),
            "layer_select_margin": args.layer_select_margin,
            "n_fit": len(fit_cases),
            "n_val": len(val_cases),
            "heldout_train_auroc_curve": [round(float(a), 4) for a in heldout_aurocs],
        },
        "aurc": results,
        "aurc_ranking_best_first": [name for name, _ in ranked],
        "aurc_tie_handling": "average_risk_within_tied_confidence_blocks",
        "probe_beats_confidence_baselines": bool(
            probe_aurc < best_confidence_baseline - 1e-6
        ),
        "probe_minus_best_confidence_baseline_aurc": float(
            probe_aurc - best_confidence_baseline
        ),
        "probe_beats_random": bool(probe_aurc < random_aurc - 1e-6),
        "probe_minus_random_aurc": float(probe_aurc - random_aurc),
        "verdict": (
            "probe_beats_confidence_baselines_but_not_random"
            if probe_aurc < best_confidence_baseline - 1e-6
            and not (probe_aurc < random_aurc - 1e-6)
            else (
                "probe_beats_random_and_confidence_baselines"
                if probe_aurc < random_aurc - 1e-6
                else "null_or_negative"
            )
        ),
        "notes": [
            "Correctness from greedy yes/no via LM head on last-token residual (same as steering).",
            "Semantic entropy: K multinomial draws over yes/no logits at temperature T; cluster=answer.",
            "AURC evaluated on study-held-out test only; probe fit on train studies.",
            (
                "Probe layer chosen on a held-out slice of train (not in-sample); pin to the "
                "partitioned commitment median unless held-out AUROC beats it by the margin."
            ),
            "AURC uses tie-averaged risk within equal-confidence blocks (order-invariant).",
            "Lower AURC is better. Headline vs random is the honest null check on n_test=56.",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    # also dump per-case for the test set
    per_case = []
    for j, i in enumerate(te):
        per_case.append({
            "case_id": str(case_ids[i]),
            "gold": labels[gold[i]],
            "pred": labels[greedy_pred[i]],
            "correct": bool(correct[i]),
            "max_prob": float(max_prob[i]),
            "p_ignoring": float(p_ign_te[j]),
            "semantic_entropy": float(se[i]),
            "sample_answers": [labels[a] for a in sample_clusters[i]],
        })
    out.with_name("per_case_test.json").write_text(json.dumps(per_case, indent=2) + "\n")
    print(f"verdict={summary['verdict']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
