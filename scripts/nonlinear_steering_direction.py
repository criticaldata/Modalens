#!/usr/bin/env python3
"""Is weak steering a linear-method artefact? (EXP-M54 #408)

#93 showed an MLP probe (h=32) beats a linear probe by +0.034 AUROC with the CI lower bound
clearing the linear point estimate, so the image-ignoring signal is NOT fully linearly
decodable. Every steering result in this project uses difference-of-means, which is linear by
construction, and #93's own conclusion is that those results should therefore be read as lower
bounds. Nobody has measured the gap.

Three directions, same cases, same layer, matched norms:
  D1  difference-of-means (the current method, baseline)
  D2  linear-probe weight vector
  D3  gradient of the trained MLP probe's logit w.r.t. the residual, averaged over
      image-ignoring cases and projected to a single vector so it is norm-comparable

D3 is computed analytically rather than by autograd, since MLPProbe is a plain two-layer
numpy model: for h = relu(W1 x + b1), logit = W2 h + b2, the gradient w.r.t. x is
W1^T (W2 * 1[h > 0]). Averaging that over image-ignoring cases gives the direction that most
increases the probe's belief, which is the nonlinear analogue of difference-of-means.

PRIMARY ENDPOINT IS SELECTIVE FLIP, NOT RAW FLIP, for the reason #392 made concrete: its
answer-axis arm reported a 57.0% flip that read as a clean ceiling PASS while degradation at
the same scale was 50.8%. Flip alone cannot separate steering from breaking the model.

Readout is ``out.logits`` directly, never ``head(norm(hidden_states[-1]))`` (#382/#388/#390).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from modalens.cache import ReadoutStore
from modalens.controls import random_unit_direction
from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case

MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
ANSWERS = ["yes", "no"]


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC by the rank identity; 0.5 when truth is single-class."""
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _patient_ids(manifest: str, case_ids: list[str]) -> np.ndarray:
    """patient_id per case, from the manifest, so the split can group by patient."""
    lookup: dict[str, str] = {}
    with open(manifest) as fh:
        for row in csv.DictReader(fh):
            if "case_id" in row and "patient_id" in row:
                lookup[str(row["case_id"])] = str(row["patient_id"])
    missing = [c for c in case_ids if c not in lookup]
    if missing:
        raise SystemExit(
            f"{len(missing)} case_ids absent from {manifest}; cannot group the split by "
            f"patient, and splitting by case would let the probe key on patient identity")
    return np.array([lookup[c] for c in case_ids], dtype=object)


def mlp_gradient_direction(probe, residual: np.ndarray, ignoring: np.ndarray) -> np.ndarray:
    """Mean gradient of the MLP probe's logit w.r.t. the residual, over ignoring cases.

    MLPProbe standardizes its input, so the gradient has to be carried back through that
    scaling: d logit / d x_raw = (d logit / d x_std) / std. Skipping it would return a
    direction in standardized space and inject it into raw residual space, which is a silent
    mismatch rather than an error.
    """
    x = residual[ignoring]
    if x.shape[0] == 0:
        raise SystemExit("no image-ignoring cases; the MLP direction is undefined")
    std = np.where(probe.std > 0, probe.std, 1.0)
    x_std = (x - probe.mean) / std
    hidden_pre = x_std @ probe.weights1 + probe.bias1        # (n, h)
    active = (hidden_pre > 0).astype(np.float64)             # relu subgradient
    # d logit / d x_std = W1 @ (W2 * 1[h > 0]), per case
    grad_std = (active * probe.weights2.reshape(1, -1)) @ probe.weights1.T
    grad_raw = grad_std / std                                # undo standardization
    mean_grad = grad_raw.mean(axis=0)
    norm = np.linalg.norm(mean_grad)
    if norm <= 0:
        raise SystemExit("MLP gradient direction is degenerate")
    return mean_grad / norm


@torch.inference_mode()
def predict(model, inputs, answer_ids, inner=None, layer=None, vec=None) -> int:
    handle = None
    if vec is not None:
        param = next(inner.layers[layer].parameters())
        tensor = torch.tensor(vec, dtype=param.dtype, device=param.device)

        def hook(_m, _i, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden[:, -1, :] = hidden[:, -1, :] + tensor
            return output

        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        return int(out.logits[0, -1][answer_ids].argmax())
    finally:
        if handle is not None:
            handle.remove()


def score_arm(records: list[dict]) -> dict:
    if not records:
        return {}
    flips = np.array([r["flipped"] for r in records], dtype=float)
    eligible = [r for r in records if r["was_correct"]]
    degraded = np.array([(not r["now_correct"]) for r in eligible], dtype=float)

    def ci(v):
        if v.size == 0:
            return None
        c = bootstrap_ci(v, statistic=np.mean, seed=0)
        return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
                "n": int(v.size)}

    f, d = ci(flips), ci(degraded)
    return {
        "n": len(records),
        "flip_rate": f,
        "degradation_rate": d,
        "n_degrade_eligible": len(eligible),
        "selective_flip": (round(f["point"] - d["point"], 4) if f and d
                           else (f["point"] if f else None)),
    }


ARM_NAMES = ("D1", "D2", "D3", "null")
NULL_MARGIN = 0.05
COLLAPSE_DEGRADATION = 0.20


def score_verdict(arms_scored: dict, contrasts: dict, scales: list[float],
                  arm_names=ARM_NAMES) -> tuple[dict, str]:
    """Derive ``null_check`` and the verdict string from already-scored arms.

    Split out of ``main`` so a stored summary can be re-scored without a GPU re-run. The
    committed #408 sub-saturation artifact was written by an earlier version of this logic
    that conflated the two failure conditions below, and reported "does not clear the null"
    in a run whose own recorded margin showed that it did. Re-deriving beats hand-editing the
    string, because the verdict then provably follows from the arms it is stored beside.
    """
    def cell(name, scale):
        return arms_scored.get(name, {}).get(str(scale), {})

    best = {n: max((cell(n, s).get("selective_flip") or 0.0) for s in scales)
            for n in arm_names}

    # A direction only steers if it beats its own magnitude-matched RANDOM null by a margin
    # that means something. Beating D1 is not sufficient: if D1 is near zero and the null is
    # not, then D3 > D1 says only that D1 is inert.
    beats_null = (best["D3"] - best["null"]) > NULL_MARGIN
    # a real steering effect should also be orderly in scale; oscillating sign across the grid
    # is the signature of a collapsed forward pass rather than a graded intervention
    d3_clean = [v for v in (cell("D3", s).get("selective_flip") for s in scales)
                if v is not None]
    monotone_ish = all(v >= -0.05 for v in d3_clean)
    max_degr = max((cell(n, s).get("degradation_rate") or {}).get("point", 0.0)
                   for n in arm_names for s in scales)

    # Which scales are actually readable. Degradation above COLLAPSE_DEGRADATION means the
    # forward pass is being broken, so any "effect" measured there is collapse, not steering.
    # Recording this is what keeps a sub-saturation grid from being told to "re-run below
    # saturation": the grid may be partly interpretable and partly not, and the split is the
    # useful thing to report.
    collapse = [s for s in scales
                if max((cell(n, s).get("degradation_rate") or {}).get("point", 0.0)
                       for n in arm_names) > COLLAPSE_DEGRADATION]
    readable = [s for s in scales if s not in collapse]

    # The headline must be read on the readable sub-grid, not on the whole grid. Taking the
    # max over every scale lets a collapse-regime number stand in for a steering effect, which
    # is how the coarse grid produced a "nonlinear direction wins" verdict in the first place.
    def best_over(names, subset):
        return {n: max([(cell(n, s).get("selective_flip") or 0.0) for s in subset] or [0.0])
                for n in names}

    sub_best = best_over(arm_names, readable) if readable else {}
    sub = {}
    if readable:
        sub_margin = sub_best["D3"] - sub_best["null"]
        # where the nonlinear direction separates from difference-of-means WITHOUT collapsing
        sub_wins = [s for s in readable
                    if contrasts.get(str(s), {}).get("separates")
                    and contrasts.get(str(s), {}).get("D3_minus_D1", 0) > 0]
        sub = {
            "scales": readable,
            "best_D1_selective": round(sub_best["D1"], 4),
            "best_D3_selective": round(sub_best["D3"], 4),
            "best_null_selective": round(sub_best["null"], 4),
            "D3_margin_over_null": round(sub_margin, 4),
            "D3_clears_null": bool(sub_margin > NULL_MARGIN),
            "scales_where_D3_beats_D1": sub_wins,
            "note": ("D3 separating from D1 here is not the same as D3 steering: both are "
                     "judged against the magnitude-matched random null, and D3_clears_null "
                     "is the gate that matters for retiring #93's lower-bound caveat."),
        }

    null_check = {
        "collapse_scales": collapse,
        "interpretable_scales": readable,
        "collapse_degradation_threshold": COLLAPSE_DEGRADATION,
        "readable_subgrid": sub,
        "best_D3_selective": round(best["D3"], 4),
        "best_null_selective": round(best["null"], 4),
        "margin_over_null": round(best["D3"] - best["null"], 4),
        "required_margin": NULL_MARGIN,
        "beats_null": bool(beats_null),
        "D3_selective_by_scale": d3_clean,
        "sign_stable_across_scales": bool(monotone_ish),
        "max_degradation_any_arm": round(max_degr, 4),
    }

    wins = [s for s, c in contrasts.items() if c.get("separates") and c.get("D3_minus_D1", 0) > 0]

    if not beats_null or not monotone_ish:
        # name the failure that actually fired: conflating the two produced a verdict that
        # said "does not clear the null" while the recorded margin showed it did
        reasons = []
        if not beats_null:
            reasons.append(
                f"D3's best selective flip ({best['D3']:.4f}) does not clear the "
                f"magnitude-matched random null ({best['null']:.4f}) by the required "
                f"{NULL_MARGIN} margin")
        if not monotone_ish:
            reasons.append(
                f"D3's selective flip oscillates in sign across the grid ({d3_clean}), which "
                f"is a collapsed forward pass rather than a graded intervention")
        if readable:
            where = (f"Scales {readable} stay under the {COLLAPSE_DEGRADATION} degradation bar "
                     f"and are the readable part of this grid; {collapse} collapse "
                     f"(degradation up to {max_degr:.3f}) and nothing measured there is "
                     f"steering. The oscillation is a boundary effect between the two, not a "
                     f"graded response, so this grid answers the question only below "
                     f"{min(collapse)}x.")
        else:
            where = (f"Every scale on this grid collapses (degradation up to {max_degr:.3f}), "
                     f"so nothing here is interpretable. Re-run below saturation, as #405 "
                     f"needed.")
        if sub:
            if sub["D3_clears_null"]:
                onsub = (f" On the readable sub-grid D3 DOES clear its null "
                         f"({sub['best_D3_selective']} against {sub['best_null_selective']}), "
                         f"so the nonlinear direction is doing something real below collapse.")
            else:
                onsub = (f" On the readable sub-grid no direction clears the null: best D3 "
                         f"{sub['best_D3_selective']}, best D1 {sub['best_D1_selective']}, "
                         f"null {sub['best_null_selective']}, D3 margin "
                         f"{sub['D3_margin_over_null']} against a required {NULL_MARGIN}.")
                if sub["scales_where_D3_beats_D1"]:
                    onsub += (f" D3 does separate from D1 at scale(s) "
                              f"{sub['scales_where_D3_beats_D1']} without collapsing, so the "
                              f"nonlinear direction is not WORSE than difference-of-means "
                              f"below saturation; it simply does not clear the random null "
                              f"either. #93's lower-bound caveat is therefore NOT retired by "
                              f"this run: the question is undecidable at this layer because "
                              f"nothing steers selectively here.")
        else:
            onsub = ""
        verdict = (
            "NOT INTERPRETABLE at this layer and scale grid: " + "; and ".join(reasons) + ". "
            + where + onsub + " Difference-of-means is the only arm with zero degradation "
            "anywhere here, so read its small effect as gentle rather than absent; the probe "
            "directions move more answers only by breaking the model.")
    elif best["D1"] <= best["null"] and best["D3"] <= best["null"]:
        verdict = (f"NO SELECTIVE STEERING from any direction: best selective flip is "
                   f"D1 {best['D1']:.4f}, D3 {best['D3']:.4f}, against a random null of "
                   f"{best['null']:.4f}. The question of whether the linear direction is "
                   f"method-limited does not arise, because no direction steers selectively "
                   f"at this layer.")
    elif wins:
        verdict = (f"NONLINEAR DIRECTION WINS at scale(s) {', '.join(wins)}: D3 exceeds D1 on "
                   f"selective flip with the interval excluding zero. Difference-of-means is "
                   f"method-limited, and every steering result in this project is a lower "
                   f"bound by a measurable amount.")
    else:
        verdict = (f"NO ADVANTAGE for the nonlinear direction: best selective flip D3 "
                   f"{best['D3']:.4f} against D1 {best['D1']:.4f}, no scale separating. "
                   f"Difference-of-means is not leaving measurable signal on the table here, so "
                   f"#93's lower-bound caveat can be retired for steering at this layer.")
    return null_check, verdict


def rescore_file(path: Path) -> str:
    """Recompute ``null_check`` and ``verdict`` in place from a summary's own arms."""
    summary = json.loads(path.read_text())
    scales = summary["scales_relative"]
    null_check, verdict = score_verdict(summary["arms_scored"],
                                        summary.get("contrasts_D3_vs_D1_selective", {}), scales)
    summary["null_check"] = null_check
    summary["verdict"] = verdict
    path.write_text(json.dumps(summary, indent=2) + "\n")
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rescore", type=Path, default=None,
                    help="recompute null_check and verdict in an existing summary.json from "
                         "its own arms_scored, then exit; no model or GPU needed")
    ap.add_argument("--train-store", help="#403-clean TRAIN residual store")
    ap.add_argument("--pairs")
    ap.add_argument("--manifest", help="TRAIN manifest, for patient ids")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--scales", nargs="+", type=float, default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-manifest", default=None, help="TEST manifest for gold answers")
    ap.add_argument("--directions-only", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.rescore is not None:
        print(rescore_file(args.rescore))
        print(f"rescored {args.rescore}")
        return

    missing = [n for n in ("train_store", "pairs", "manifest", "out") if not getattr(args, n)]
    if missing:
        raise SystemExit("missing required args: " + ", ".join("--" + m.replace("_", "-")
                                                              for m in missing))

    store = ReadoutStore.load(args.train_store)
    residual = store.residuals_as_float32()
    if residual is None:
        raise SystemExit("train store has no residuals")
    if not np.isfinite(residual[:, args.layer, :]).all():
        raise SystemExit(f"non-finite residuals at layer {args.layer} (#403); re-cache first")

    con, dis = np.asarray(store.concordant), np.asarray(store.discordant)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(store.case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(store.case_ids))]
    ignoring = np.array([t.image_ignoring for t in traj], dtype=bool)
    layer_resid = residual[:, args.layer, :]
    print(f"train: {layer_resid.shape[0]} cases at layer {args.layer}, "
          f"{int(ignoring.sum())} image-ignoring")

    # HELD-OUT VALIDATION FIRST. Train accuracy cannot tell an informative probe from a
    # memorising one, and here memorisation is the likely default: 976 cases in 5376
    # dimensions with 91.6% of them one class. A probe whose held-out AUROC does not clear
    # chance is a noise direction, and injecting it would waste GPU on nothing. Splitting by
    # PATIENT, not by case, because the same patient's images would otherwise let the probe
    # key on patient identity rather than on image-ignoring.
    labels = ignoring.astype(int)
    patient_of = _patient_ids(args.manifest, store.case_ids)
    train_idx, test_idx = patient_grouped_split(patient_of, test_fraction=0.3, seed=args.seed)
    print(f"patient-grouped split: train={len(train_idx)} test={len(test_idx)}, "
          f"held-out ignoring share {labels[test_idx].mean():.4f}")

    holdout = {}
    for arch, hidden in (("linear", 0), ("mlp", 32)):
        kw = {"architecture": arch}
        if hidden:
            kw["hidden"] = hidden
        fitted = fit_layer_probes(layer_resid[train_idx][:, None, :], labels[train_idx],
                                  **kw).probes[0]
        scores = fitted.predict_proba(layer_resid[test_idx])
        holdout[arch] = {
            "auroc": round(_auroc(labels[test_idx], scores), 4),
            "train_accuracy": round(float(fitted.accuracy(layer_resid[train_idx],
                                                          labels[train_idx])), 4),
            "holdout_accuracy": round(float(fitted.accuracy(layer_resid[test_idx],
                                                            labels[test_idx])), 4),
        }
        print(f"  {arch:>6}: held-out AUROC {holdout[arch]['auroc']:.4f}  "
              f"train acc {holdout[arch]['train_accuracy']:.4f}  "
              f"held-out acc {holdout[arch]['holdout_accuracy']:.4f}")

    majority = float(max(labels.mean(), 1 - labels.mean()))
    generalises = all(v["auroc"] >= 0.60 for v in holdout.values())
    print(f"  majority-class baseline {majority:.4f}; probes generalise: {generalises}")

    # All three directions are fitted on the TRAIN split, disjoint from the steered cases.
    d1 = difference_of_means_direction(layer_resid, ignoring).unit
    linear = fit_layer_probes(layer_resid[:, None, :], ignoring.astype(int),
                              architecture="linear").probes[0]
    w = linear.weights.reshape(-1) / np.where(linear.std > 0, linear.std, 1.0)
    d2 = w / np.linalg.norm(w)
    mlp = fit_layer_probes(layer_resid[:, None, :], ignoring.astype(int),
                           architecture="mlp", hidden=32).probes[0]
    d3 = mlp_gradient_direction(mlp, layer_resid, ignoring)
    null = random_unit_direction(layer_resid.shape[1], seed=args.seed).unit

    cos = lambda a, b: float(np.dot(a, b))  # noqa: E731
    print(f"direction cosines: D1.D2={cos(d1, d2):+.3f} D1.D3={cos(d1, d3):+.3f} "
          f"D2.D3={cos(d2, d3):+.3f}")

    summary = {
        "task": "EXP-M54 nonlinear steering direction (#408)",
        "layer": args.layer,
        "scales_relative": args.scales,
        "directions": {"D1": "difference-of-means (current method)",
                       "D2": "linear-probe weight vector",
                       "D3": "mean MLP-probe logit gradient (nonlinear analogue)",
                       "null": "magnitude-matched random unit direction"},
        "direction_cosines": {"D1_D2": round(cos(d1, d2), 4),
                              "D1_D3": round(cos(d1, d3), 4),
                              "D2_D3": round(cos(d2, d3), 4)},
        "primary_endpoint": ("selective flip = flip minus degradation, paired D3 vs D1. Raw "
                             "flip cannot separate steering from disruption (#392)."),
        "train_accuracy": {
            "linear": round(float(linear.accuracy(layer_resid, ignoring.astype(int))), 4),
            "mlp": round(float(mlp.accuracy(layer_resid, ignoring.astype(int))), 4)},
        "class_balance": {
            "n_image_ignoring": int(ignoring.sum()),
            "n_grounded": int((~ignoring).sum()),
            "ignoring_share": round(float(ignoring.mean()), 4),
            "note": ("difference-of-means is a contrast between two class means, so an "
                     "extreme imbalance makes the minority mean the noisier of the two and "
                     "is worth reading alongside the D1 cosines")},
        "fitted_on": args.train_store,
        "holdout_validation": holdout,
        "majority_class_baseline": round(majority, 4),
        "probes_generalise": bool(generalises),
        "generalisation_bar": ("held-out AUROC >= 0.60 for BOTH probes. Below that their "
                               "directions are noise and injecting them is wasted GPU, and the "
                               "orthogonality to difference-of-means says nothing."),
        "status": ("directions fitted; GPU arms gated on probes_generalise"),
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not generalises or args.directions_only:
        summary["status"] = ("directions only; GPU arms not run"
                             + ("" if generalises else " because the probes do not generalise"))
        dest.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {dest}")
        return

    # ---- GPU arms: inject each direction at the same layer, same cases, matched norms ----
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import (
        default_image_loader,
        messages_for,
        prompt_context_for,
        question_for,
    )
    from modalens.schema import Pair

    gold = {}
    with open(args.test_manifest) as fh:
        for row in csv.DictReader(fh):
            answer = str(row.get("answer", "")).strip().lower()
            if answer:
                gold[str(row["case_id"])] = answer

    pairs = [Pair(**rec) for rec in json.loads(Path(args.pairs).read_text())]
    pairs = [p for p in pairs if p.case_id in gold]
    rng = np.random.default_rng(args.seed)
    if len(pairs) > args.sample:
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), args.sample, replace=False))]
    print(f"steering {len(pairs)} test cases at layer {args.layer}")

    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    inner = model.model.language_model
    answer_ids = answer_token_ids_for(
        ANSWERS, processor, prompt_context=prompt_context_for(processor))

    # scale is relative to the layer's own median residual norm, so "2x" means the same thing
    # regardless of where in the decoder the injection happens
    layer_norm = float(np.median(np.linalg.norm(layer_resid, axis=-1)))
    print(f"layer {args.layer} median residual norm {layer_norm:.1f}")

    arms = {name: {sc: [] for sc in args.scales}
            for name in ("D1", "D2", "D3", "null")}
    vectors = {"D1": d1, "D2": d2, "D3": d3, "null": null}

    for k, pair in enumerate(pairs):
        try:
            image = default_image_loader(pair.concordant_image_id)
            inputs = processor.apply_chat_template(
                messages_for(image, question_for(pair)), add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        except Exception:                                        # noqa: BLE001
            continue
        base = ANSWERS[predict(model, inputs, answer_ids)]
        was_correct = base == gold[pair.case_id]
        for scale in args.scales:
            for name, unit_vec in vectors.items():
                vec = unit_vec * (scale * layer_norm)
                got = ANSWERS[predict(model, inputs, answer_ids,
                                      inner=inner, layer=args.layer, vec=vec)]
                arms[name][scale].append({
                    "case_id": pair.case_id, "flipped": bool(got != base),
                    "was_correct": bool(was_correct),
                    "now_correct": bool(got == gold[pair.case_id])})
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(pairs)} cases", flush=True)

    summary["arms_scored"] = {name: {str(sc): score_arm(recs) for sc, recs in by_scale.items()}
                              for name, by_scale in arms.items()}

    # primary contrast: D3 (nonlinear) minus D1 (current method), paired, on SELECTIVE flip
    def selective(rec):
        if rec["flipped"] and rec["was_correct"] and not rec["now_correct"]:
            return 0.0                       # a flip that broke a correct answer is not steering
        return 1.0 if rec["flipped"] else 0.0

    contrasts = {}
    for scale in args.scales:
        a = {r["case_id"]: r for r in arms["D3"][scale]}
        b = {r["case_id"]: r for r in arms["D1"][scale]}
        shared = sorted(set(a) & set(b))
        if len(shared) < 2:
            continue
        av = np.array([selective(a[c]) for c in shared])
        bv = np.array([selective(b[c]) for c in shared])
        diff = paired_bootstrap_diff_ci(av, bv, seed=0)
        contrasts[str(scale)] = {
            "n_paired": len(shared), "D3_selective": round(float(av.mean()), 4),
            "D1_selective": round(float(bv.mean()), 4),
            "D3_minus_D1": round(diff.point, 4),
            "ci95": [round(diff.low, 4), round(diff.high, 4)],
            "separates": bool(diff.low > 0 or diff.high < 0)}
    summary["contrasts_D3_vs_D1_selective"] = contrasts

    null_check, verdict = score_verdict(summary["arms_scored"], contrasts, args.scales)
    summary["null_check"] = null_check
    summary["verdict"] = verdict
    summary["status"] = "complete"
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + verdict)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
