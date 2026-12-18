#!/usr/bin/env python3
"""EXP-M50 #161: MIMIC-CXR abstention / AURC on real MedGemma generations.

Same recipe as #174 (SLAKE, PR #214) with one deliberate difference: the probe layer
defaults to 20, the commitment layer established elsewhere in the paper, instead of
picking whichever layer maximizes train AUROC. #214's layer-selection landed on layer 0
(raw embeddings, before any transformer block) with a suspicious AUROC of 1.000, likely
leakage rather than the grounding signal -- flagged in review, not repeated here.

1. Generate greedy yes/no answers (concordant condition) for correctness.
2. Draw K temperature samples per case for the semantic-entropy baseline.
3. Fit the image-ignoring probe on a patient-grouped train split (no patient split
   across train/test, MIMIC has many studies per patient); score held-out test.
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
from modalens.eval import confidence_deferral, risk_coverage_curve, semantic_entropy
from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.trajectory import label_image_ignoring, softmax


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
def _yes_no_from_logits(final_logits, answer_ids: list[int]) -> tuple[int, np.ndarray]:
    yn = final_logits[answer_ids].float().cpu().numpy()
    probs = softmax(yn[None, :], axis=-1)[0]
    return int(probs.argmax()), probs


@torch.inference_mode()
def forward_yes_no(
    model, proc, norm, head, question, image, answer_ids, k: int, temperature: float, seed: int
):
    inputs = _render(proc, model, question, image)
    # the model's own logits, NOT head(norm(hidden_states[-1])): Gemma3 already applied the
    # decoder norm to that state, so re-projecting it norms twice (#382/#388)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    final = out.logits[0, -1]
    pred, probs = _yes_no_from_logits(final, answer_ids)
    logits = final[answer_ids].float()
    samp_probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1)
    rng = torch.Generator(device=samp_probs.device)
    rng.manual_seed(seed)
    draws = torch.multinomial(samp_probs, num_samples=k, replacement=True, generator=rng)
    return pred, probs, [int(x) for x in draws.cpu().tolist()]


def _patient_id(image_path: str) -> str:
    # .../files/p10/p_000005/s_000022/<image>.jpg -> "p_000005"
    return Path(image_path).parent.parent.name


def _auroc(y_true, scores) -> float:
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True, help="cached readout+residual .npz (_resid store)")
    ap.add_argument("--pairs", required=True, help="pairs.json matching --store's case order")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-epochs", type=int, default=200)
    ap.add_argument(
        "--probe-layer", type=int, default=20,
        help="fixed to the paper's commitment layer by default, NOT best-train-AUROC (#214 bug)",
    )
    ap.add_argument("--limit", type=int, default=150, help="real generations are expensive")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("need all_layer_residual for the probe, use a _resid store")
    with open(args.pairs) as fh:
        pair_dicts = json.load(fh)
    by_id = {d["case_id"]: d for d in pair_dicts}
    case_ids = list(store.case_ids)[: args.limit] if args.limit > 0 else list(store.case_ids)
    keep = [i for i, cid in enumerate(case_ids) if cid in by_id]
    ordered = [by_id[case_ids[i]] for i in keep]
    n = len(ordered)

    X = np.nan_to_num(np.asarray(store.all_layer_residual[keep], dtype=np.float32))
    con, dis = store.concordant[keep], store.discordant[keep]

    labels = {"yes": 0, "no": 1}
    gold = np.array([labels[str(p["answer"]).lower()] for p in ordered], dtype=int)
    patient_ids = np.array([_patient_id(p["concordant_image_id"]) for p in ordered], dtype=object)
    y_ign = np.array([label_image_ignoring(con[i], dis[i]) for i in range(n)], dtype=int)

    print(f"=== EXP-M50 #161: real MIMIC AURC, {n} cases ===")
    print(f"loading MedGemma for N={n} generations (K={args.k_samples})...")
    model, proc, norm, head = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    greedy_pred = np.empty(n, dtype=int)
    max_prob = np.empty(n, dtype=float)
    sample_clusters: list[list[int]] = []
    for i, p in enumerate(ordered):
        img = Image.open(p["concordant_image_id"]).convert("RGB")
        pred, probs, samples = forward_yes_no(
            model, proc, norm, head, p["question"], img, answer_ids,
            k=args.k_samples, temperature=args.temperature, seed=args.seed + i,
        )
        greedy_pred[i] = pred
        max_prob[i] = float(probs.max())
        sample_clusters.append(samples)
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f"  generated {i+1}/{n}")

    correct = greedy_pred == gold
    print(f"greedy accuracy={correct.mean():.3f}")

    tr, te = patient_grouped_split(patient_ids, test_fraction=args.test_fraction, seed=args.seed)
    print(f"split train={len(tr)} test={len(te)}")
    probes = fit_layer_probes(X[tr], y_ign[tr], epochs=args.probe_epochs)

    train_aurocs = [
        _auroc(y_ign[tr], probes.probes[li].predict_proba(X[tr, li, :]))
        for li in range(X.shape[1])
    ]
    best_by_auroc = int(np.argmax(train_aurocs))
    if best_by_auroc != args.probe_layer:
        print(
            f"note: best-train-AUROC layer is {best_by_auroc} "
            f"(AUROC {train_aurocs[best_by_auroc]:.3f}), using fixed --probe-layer "
            f"{args.probe_layer} (AUROC {train_aurocs[args.probe_layer]:.3f}) instead"
        )
    p_ign_te = probes.probes[args.probe_layer].predict_proba(X[te, args.probe_layer, :])
    probe_conf = 1.0 - p_ign_te
    maxprob_conf = max_prob[te]
    se = semantic_entropy(sample_clusters)
    se_conf = -se[te]
    rng = np.random.default_rng(args.seed + 7)
    random_conf = rng.random(len(te))

    correct_te = correct[te]
    methods = {
        "probe_1_minus_p_ignoring": probe_conf,
        "max_softmax": maxprob_conf,
        "neg_semantic_entropy": se_conf,
        "random": random_conf,
        "one_minus_confidence_deferral": 1.0 - confidence_deferral(max_prob[te]),
    }

    results = {}
    for name, conf in methods.items():
        rc = risk_coverage_curve(conf, correct_te)
        results[name] = {
            "aurc": float(rc.aurc),
            "coverage": [round(float(x), 4) for x in rc.coverage[:: max(1, len(rc.coverage) // 20)]],
            "risk": [round(float(x), 4) for x in rc.risk[:: max(1, len(rc.risk) // 20)]],
        }
        print(f"  AURC[{name}]={rc.aurc:.4f}")

    probe_beats_baselines = results["probe_1_minus_p_ignoring"]["aurc"] < min(
        results["max_softmax"]["aurc"], results["neg_semantic_entropy"]["aurc"]
    )

    summary = {
        "issue": 161,
        "task": "MIMIC abstention / AURC on real generations",
        "source_store": str(args.store),
        "model": args.model,
        "revision": args.revision,
        "n_cases": int(n),
        "n_train": len(tr),
        "n_test": len(te),
        "greedy_accuracy_full": float(correct.mean()),
        "greedy_accuracy_test": float(correct_te.mean()),
        "image_ignoring_rate": float(y_ign.mean()),
        "k_samples": args.k_samples,
        "temperature": args.temperature,
        "probe_layer": args.probe_layer,
        "best_train_auroc_layer": best_by_auroc,
        "train_auroc_at_probe_layer": float(train_aurocs[args.probe_layer]),
        "results": results,
        "probe_beats_baselines": bool(probe_beats_baselines),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"probe_beats_baselines={probe_beats_baselines}")
    print(f"DONE, wrote {out}")


if __name__ == "__main__":
    main()
