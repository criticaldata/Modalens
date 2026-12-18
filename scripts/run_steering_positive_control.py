#!/usr/bin/env python3
"""EXP-M58 #264: prove the steering injection can move an answer before any null is reported.

MIMIC steering is currently a clean null (targeted flip 0.486 vs unsteered 0.485, global 0.475,
random 0.477). That null is unfalsifiable as it stands: it is equally consistent with "the
grounding direction does not control the answer" and with "the injection does nothing at any
scale". Three arms, in increasing order of what they would prove:

* ``answer_axis``  difference-of-means between the two ANSWER classes, mean(yes-answering) minus
                   mean(no-answering), at the steer layer. Informative BY CONSTRUCTION. This is
                   the ceiling and the load-bearing arm: if pushing a case along its own answer
                   axis cannot flip the answer, the injection path is broken and every null this
                   machinery has produced is void.
* ``probe``        the fitted ``LogisticProbe`` weight vector at the best layer. Demonstrably
                   informative (0.900-0.902 AUROC against a folded shuffled null near 0.712),
                   where the grounded-minus-ignoring DOM vector may simply not be.
* ``ablate``       remove the component rather than add one: ``r - (r @ u) * u``. Ablation is the
                   stronger causal test and the one an effect claim actually needs. Run against
                   the grounding direction, so a null here is a real negative result.

Everything is norm-relative. Scales are multiples of the MEDIAN residual norm at the steer
layer, swept 0/0.25/0.5/1/2/4/8. An absolute grid reused across layers whose norms differ by
100x is exactly how a 0% flip gets guaranteed before the job starts (#213). Both ``flip_rate``
and ``degradation_rate`` are reported at every scale for every arm: a flip rate that only rises
alongside degradation is a collapse, not an effect.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from modalens.cache import ReadoutStore
from modalens.lens import TunedLensReadout
from modalens.probe import LogisticProbe, patient_grouped_split
from modalens.render import MedGemmaLogitLens
from modalens.schema import Condition, Pair
from modalens.steer import SteeringDirection, difference_of_means_direction
from modalens.trajectory import label_image_ignoring

ARMS = ("answer_axis", "probe", "ablate")
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patient_of(pair: Pair) -> str:
    """MIMIC subject id, read from the image path, not from ``case_id``.

    ``case_id`` is a dicom id (one per case), so grouping on it would give 3199 singleton
    groups instead of the real 293 patients. The subject directory in the image path is the
    true unit: ``.../files/p10/p_000005/s_000022/<dicom>.jpg``.
    """
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def _unwrap_layers(model):
    decoder = TunedLensReadout.unwrap_text_decoder(model)
    return getattr(decoder, "model", decoder).layers


class _SteerHook:
    """Add ``scale * unit`` at the answer position, or ablate that component.

    ``mode="add"`` matches ``run_mimic_steering._AddDirectionHook``. ``mode="ablate"`` projects
    the component out instead, and ignores ``scale`` beyond using it as an on/off switch scaled
    by ``strength`` (strength 1.0 removes the component entirely, 0.5 halves it), because
    "ablate 8x" is not a meaningful quantity the way "add 8 norms" is.
    """

    def __init__(self, direction: torch.Tensor, mode: str = "add"):
        if mode not in ("add", "ablate"):
            raise ValueError(f"mode must be 'add' or 'ablate', got {mode!r}")
        self.direction = direction
        self.mode = mode
        self.position = 0
        self.scale = 0.0

    def __call__(self, module, inputs, output):
        if self.scale == 0.0:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        unit = self.direction.to(dtype=hidden.dtype, device=hidden.device)
        row = hidden[:, self.position, :]
        if self.mode == "add":
            hidden[:, self.position, :] = row + self.scale * unit
        else:
            # r - strength * (r . u) u, computed in fp32 so a 5376-term dot product of
            # late-layer components (norms up to ~66,000) cannot overflow fp16 to inf.
            coeff = (row.float() @ unit.float()).unsqueeze(-1)
            hidden[:, self.position, :] = row - (self.scale * coeff * unit.float()).to(row.dtype)
        return output


def _answer_position(attention_mask: torch.Tensor) -> int:
    valid = attention_mask[0].nonzero(as_tuple=False).reshape(-1)
    return int(valid[-1].item())


def _predict(lens: MedGemmaLogitLens, pair: Pair, condition: Condition, hooks: list) -> str:
    inputs = lens._inputs(pair, condition)
    position = _answer_position(inputs["attention_mask"])
    for h in hooks:
        h.position = position
    with torch.inference_mode():
        output = lens.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
    row = output.logits.reshape(-1, output.logits.shape[-1])[-1, lens.answer_token_ids]
    return lens.answer_labels[int(row.argmax().item())]


def sweep_arm(
    lens: MedGemmaLogitLens,
    pairs: list[Pair],
    hooks: list,
    scales: list[float],
    image_ignoring: np.ndarray,
    concordant_correct: np.ndarray,
    arm: str,
    label: str,
) -> list[dict]:
    """One arm across the scale grid.

    Measured on the DISCORDANT condition over image-ignoring cases: did steering make the answer
    start tracking the swapped image. ``degradation`` is measured on the CONCORDANT condition over
    cases the model already got right: did steering break them. Reporting only the first would let
    a collapse read as an effect.

    A FLIP IS A CHANGE FROM THIS CASE'S OWN UNSTEERED PREDICTION, not agreement with
    ``discordant_answer``. Those are not the same thing and conflating them is how a positive
    control passes without doing anything: on the first real run, "agrees with discordant_answer"
    was 0.339 at scale 0 with the hook disabled, which is simply the unsteered discordant accuracy.
    A verdict gated on that number reports success before a single vector is injected. So the
    scale-0 pass is run first and kept as the per-case reference, and every steered scale reports:

    * ``change_rate``   prediction differs from this case's own unsteered prediction. The real
                        flip rate, necessarily 0.0 at scale 0.
    * ``recovery_rate`` unsteered answer was wrong and the steered answer is right. The direction
                        the experiment actually claims.
    * ``breakage_rate`` unsteered answer was right and the steered answer is wrong. The opposite
                        direction, reported so a coin-flip collapse cannot read as recovery.
    * ``accuracy_discordant`` the raw agreement rate, kept as a descriptive number under a name
                        that cannot be mistaken for a flip.
    """
    if not scales or scales[0] != 0.0:
        raise ValueError(
            f"the scale grid must start at 0.0 so the unsteered per-case reference is measured "
            f"under the identical code path, got {scales[:1]}"
        )
    rows = []
    baseline_dis: dict[str, str] = {}
    for scale in scales:
        for h in hooks:
            h.scale = scale
        agree = eligible = degraded = degrade_eligible = 0
        changed = recovered = broken = 0
        for pair, ignoring, was_correct in zip(pairs, image_ignoring, concordant_correct):
            if ignoring:
                eligible += 1
                pred = _predict(lens, pair, Condition.DISCORDANT, hooks)
                hit = pred == pair.discordant_answer
                agree += int(hit)
                if scale == 0.0:
                    baseline_dis[pair.case_id] = pred
                else:
                    ref = baseline_dis[pair.case_id]
                    if pred != ref:
                        changed += 1
                    ref_hit = ref == pair.discordant_answer
                    if not ref_hit and hit:
                        recovered += 1
                    elif ref_hit and not hit:
                        broken += 1
            if was_correct:
                degrade_eligible += 1
                if _predict(lens, pair, Condition.CONCORDANT, hooks) != pair.answer:
                    degraded += 1
        for h in hooks:
            h.scale = 0.0
        row = {
            "scale_relative": scale if arm == "ablate" else None,
            "scale": scale,
            "is_baseline": scale == 0.0,
            # The real flip rate: changed from this case's own unsteered prediction.
            "change_rate": changed / eligible if eligible else 0.0,
            "n_changed": changed,
            "recovery_rate": recovered / eligible if eligible else 0.0,
            "n_recovered": recovered,
            "breakage_rate": broken / eligible if eligible else 0.0,
            "n_broken": broken,
            "net_recovery_rate": (recovered - broken) / eligible if eligible else 0.0,
            # Descriptive only. NOT a flip rate; at scale 0 this is the unsteered discordant
            # accuracy and is nonzero by construction.
            "accuracy_discordant": agree / eligible if eligible else 0.0,
            "n_agree": agree,
            "n_eligible": eligible,
            "degradation_rate": degraded / degrade_eligible if degrade_eligible else 0.0,
            "n_degraded": degraded,
            "n_degrade_eligible": degrade_eligible,
        }
        rows.append(row)
        print(f"  {label:22s} scale={scale:>10.2f} change={row['change_rate']:.3f} "
              f"({changed}/{eligible}) recov={row['recovery_rate']:.3f} "
              f"broke={row['breakage_rate']:.3f} net={row['net_recovery_rate']:+.3f} "
              f"acc_dis={row['accuracy_discordant']:.3f} "
              f"degrade={row['degradation_rate']:.3f} ({degraded}/{degrade_eligible})", flush=True)
    return rows


def answer_axis_direction(residuals: np.ndarray, answers: np.ndarray, positive: str) -> SteeringDirection:
    """DOM between the two ANSWER classes. The by-construction-informative ceiling direction.

    Signed so the vector points from the negative answer toward ``positive``; adding it should
    push a case toward answering ``positive``, and the sweep covers both signs.
    """
    mask = answers == positive
    if mask.all() or (~mask).all():
        raise ValueError(f"need both answer classes to build an answer axis, got only {answers[0]!r}")
    return difference_of_means_direction(residuals, ~mask)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True, help="cached 27B readout+residual .npz")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=41, help="steer layer, 0-indexed decoder block")
    # Log-spaced BELOW 0.25, not up to 8x. The first real run measured identical counts at 0.25,
    # 0.5 and 1.0 of the median norm, so the injection already saturates at a quarter of the
    # residual and every scale above that carries no dose information. A grid running to 8x spends
    # its entire budget in the saturated region and would report a flat ceiling as a stable effect.
    ap.add_argument("--scales", default="0:0.001:0.004:0.016:0.0625:0.25:1",
                    help="MULTIPLES of the median residual norm at --layer. Must start at 0 (the "
                         "unsteered reference). Colon-separated: sbatch --export splits on commas.")
    ap.add_argument("--signs", default="1:-1",
                    help="colon-separated sign multipliers for the add arms; the informative "
                         "direction's useful sign is not known a priori")
    ap.add_argument("--limit", type=int, default=500,
                    help="scale-sweep subsample. 7 scales x 2 signs x 2 conditions of real "
                         "decodes is expensive; take the winning scale to the full split after.")
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--revision", default="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise ValueError(
            f"{args.store} has no all_layer_residual; the *_resid stores carry it, the "
            "readout-only ones do not"
        )
    by_id = {d["case_id"]: d for d in json.loads(Path(args.pairs).read_text())}

    # Fit the probe on the FULL store, then subsample for decoding. Fitting on the subsample
    # and evaluating flips on the same cases would let the probe direction memorize exactly the
    # cases it is then tested on, which would make arm 2 look causal when it is fitted.
    keep_all = [i for i, cid in enumerate(store.case_ids) if cid in by_id]
    pairs_all = [Pair(**by_id[store.case_ids[i]]) for i in keep_all]
    ignoring_all = np.array(
        [label_image_ignoring(store.concordant[i], store.discordant[i]) for i in keep_all]
    )
    resid_all = store.all_layer_residual[keep_all, args.layer, :].astype(np.float32)
    answers_all = np.array([p.answer for p in pairs_all], dtype=object)
    labels = store.answer_labels or ["yes", "no"]

    print(f"=== EXP-M58 #264 steering positive control: arm={args.arm} layer={args.layer} ===",
          flush=True)
    print(f"store cases {len(store.case_ids)}, matched to pairs {len(pairs_all)}, "
          f"image-ignoring {int(ignoring_all.sum())}", flush=True)

    eligible_pool = np.arange(len(pairs_all))
    if args.arm == "probe":
        patients_all = np.array([patient_of(p) for p in pairs_all], dtype=object)
        train_idx, test_idx = patient_grouped_split(
            patients_all, test_fraction=0.3, seed=args.seed
        )
        probe = LogisticProbe().fit(resid_all[train_idx], ignoring_all[train_idx].astype(float))
        # The probe is fit on STANDARDIZED features, so its weight vector lives in z-space.
        # The steepest-ascent direction of the probe logit in RESIDUAL space is w/std (the
        # gradient of sigmoid(((x-mean)/std) @ w + b) with respect to x), not w. Injecting w
        # raw would apply a per-dimension rescaling the model never sees.
        unit = probe.weights / (probe.std + 1e-8)
        unit = unit / (np.linalg.norm(unit) + 1e-12)
        direction = SteeringDirection(raw=probe.weights, unit=unit)
        # Decode ONLY held-out patients. Steering along a direction fitted on the same cases it
        # is then measured on would let the probe memorize exactly those cases, and arm 2 would
        # look causal when it is merely fitted.
        eligible_pool = test_idx
        train_acc = probe.accuracy(resid_all[train_idx], ignoring_all[train_idx].astype(int))
        test_acc = probe.accuracy(resid_all[test_idx], ignoring_all[test_idx].astype(int))
        n_shared = len(set(patients_all[train_idx]) & set(patients_all[test_idx]))
        if n_shared:
            raise ValueError(f"patient leakage: {n_shared} subjects in both probe splits")
        print(f"probe fit on {len(train_idx)} cases / "
              f"{len(set(patients_all[train_idx]))} patients, train acc {train_acc:.4f}, "
              f"held-out acc {test_acc:.4f} over {len(test_idx)} cases / "
              f"{len(set(patients_all[test_idx]))} patients", flush=True)
        mode = "add"
    elif args.arm == "answer_axis":
        scorable = answers_all != None  # noqa: E711 - object array
        direction = answer_axis_direction(
            resid_all[scorable], answers_all[scorable], positive=labels[0]
        )
        print(f"answer axis from {int(scorable.sum())} labelled cases, "
              f"positive={labels[0]!r}", flush=True)
        mode = "add"
    else:
        direction = difference_of_means_direction(resid_all, ignoring_all)
        print("grounding direction (grounded minus image-ignoring) for directional ablation",
              flush=True)
        mode = "ablate"

    rng = np.random.default_rng(args.seed)
    sub = np.asarray(eligible_pool)
    if args.limit and args.limit < len(sub):
        sub = np.sort(rng.choice(sub, size=args.limit, replace=False))
    pairs = [pairs_all[i] for i in sub]
    image_ignoring = ignoring_all[sub]

    lens = MedGemmaLogitLens.load(labels, model_name=args.model, revision=args.revision)
    concordant_correct = np.array([
        pairs_all[i].answer is not None
        and labels[int(np.argmax(store.concordant[keep_all[i]][-1]))] == pairs_all[i].answer
        for i in sub
    ])
    print(f"decoding {len(pairs)} cases: image-ignoring {int(image_ignoring.sum())}, "
          f"concordant-correct {int(concordant_correct.sum())}", flush=True)

    # MEDIAN, not mean: the residual-norm distribution across cases is right-skewed, and a mean
    # lets a handful of outsized cases set the unit for the whole grid.
    median_norm = float(np.median(np.linalg.norm(resid_all[sub], axis=-1)))
    rel_scales = [float(s) for s in args.scales.split(":")]
    print(f"median residual norm at layer {args.layer}: {median_norm:.1f}", flush=True)

    layers = _unwrap_layers(lens.model)
    device = next(lens.model.parameters()).device
    unit_t = torch.tensor(direction.unit, dtype=lens.model.dtype, device=device)
    hook = _SteerHook(unit_t, mode=mode)
    handle = layers[args.layer].register_forward_hook(hook)

    results: dict[str, list[dict]] = {}
    try:
        if mode == "ablate":
            # Ablation strength is a fraction of the component, so it is already unitless and
            # capped at 1.0. Scales above 1 would over-subtract, which is a different (and
            # uninterpretable) intervention, so the grid is clipped rather than reused.
            strengths = sorted({min(1.0, s) for s in rel_scales})
            results["ablate"] = sweep_arm(
                lens, pairs, [hook], strengths, image_ignoring, concordant_correct,
                args.arm, "ablate")
        else:
            for sign in [float(s) for s in args.signs.split(":")]:
                absolute = [sign * s * median_norm for s in rel_scales]
                key = f"sign{'+' if sign > 0 else '-'}"
                results[key] = sweep_arm(
                    lens, pairs, [hook], absolute, image_ignoring, concordant_correct,
                    args.arm, f"{args.arm} {key}")
                for row, rel in zip(results[key], rel_scales):
                    row["scale_relative"] = sign * rel
    finally:
        handle.remove()

    all_rows = [r for rows in results.values() for r in rows]
    baseline = next((r for r in all_rows if r["is_baseline"]), None)
    steered = [r for r in all_rows if not r["is_baseline"]]
    best = max(steered, key=lambda r: r["change_rate"]) if steered else baseline

    # SATURATION CHECK. On the first real run three consecutive scales spanning 4x
    # (16042 / 32085 / 64169) returned byte-identical counts, which is not a plateau in the effect,
    # it is the injection saturating: once scale * unit dominates the residual the argmax stops
    # depending on the magnitude at all. A grid whose top scales are indistinguishable carries no
    # dose information above the point where they merge, so this is reported rather than read as a
    # stable ceiling.
    saturated = []
    by_sign: dict[str, list[dict]] = {}
    for key, rows in results.items():
        by_sign.setdefault(key, []).extend(rows)
    for key, rows in by_sign.items():
        ordered = sorted((r for r in rows if not r["is_baseline"]),
                         key=lambda r: abs(r["scale"]))
        for prev, cur in zip(ordered, ordered[1:]):
            if (prev["n_changed"], prev["n_agree"], prev["n_degraded"]) == \
               (cur["n_changed"], cur["n_agree"], cur["n_degraded"]):
                saturated.append({
                    "arm_sign": key,
                    "scale_a": prev["scale"], "scale_b": cur["scale"],
                    "n_changed": cur["n_changed"], "n_agree": cur["n_agree"],
                })
    if saturated:
        print(f"WARNING: {len(saturated)} adjacent scale pairs returned identical counts; the "
              f"injection is saturating and the grid carries no dose information above that "
              f"point. Pairs: {saturated}", flush=True)

    verdict = None
    if args.arm == "answer_axis":
        # Gated on change_rate, which is 0.0 at scale 0 by construction. The previous gate used
        # agreement with discordant_answer, which is the unsteered discordant accuracy (0.339 on
        # the first run) and would have declared the control PASSED with the hook disabled.
        if best is not None and best["change_rate"] >= 0.20:
            verdict = (f"POSITIVE CONTROL FIRES: answer-axis steering changes the prediction on "
                       f"{best['change_rate']:.3f} of image-ignoring cases at relative scale "
                       f"{best['scale_relative']} (net recovery {best['net_recovery_rate']:+.3f}, "
                       f"breakage {best['breakage_rate']:.3f}). The injection path moves real "
                       "answers, so nulls from this machinery are interpretable as real nulls.")
        else:
            rate = 0.0 if best is None else best["change_rate"]
            verdict = (f"POSITIVE CONTROL FAILS: the by-construction-informative answer axis "
                       f"changes at most {rate:.3f} of predictions (< 0.20). The injection "
                       "path does not demonstrably move answers, so every existing steering "
                       "null from this machinery must be retracted until it does.")
        if saturated:
            verdict += (f" Caveat: {len(saturated)} adjacent scale pairs are identical, so the "
                        "top of the grid is saturated and its scales are not separable.")
        print(f"VERDICT: {verdict}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "issue": "#264",
        "experiment": "EXP-M58 steering positive control",
        "arm": args.arm,
        "mode": mode,
        "store": str(args.store),
        "store_sha256": _sha256(args.store),
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256(args.pairs),
        "model": args.model,
        "revision": args.revision,
        "layer": args.layer,
        "answer_labels": labels,
        "seed": args.seed,
        "n_store_cases": len(store.case_ids),
        "n_decoded": len(pairs),
        "n_image_ignoring": int(image_ignoring.sum()),
        "n_concordant_correct": int(concordant_correct.sum()),
        "median_residual_norm": median_norm,
        "scales_relative": rel_scales,
        "direction_norm": float(np.linalg.norm(direction.raw)),
        # The unsteered reference. accuracy_discordant here is nonzero by construction and is NOT
        # a flip rate; change_rate at baseline is 0.0 by definition.
        "baseline_accuracy_discordant": baseline["accuracy_discordant"] if baseline else None,
        "best_change_rate": best["change_rate"] if best else None,
        "best_recovery_rate": best["recovery_rate"] if best else None,
        "best_breakage_rate": best["breakage_rate"] if best else None,
        "best_net_recovery_rate": best["net_recovery_rate"] if best else None,
        "best_scale_relative": best["scale_relative"] if best else None,
        "saturated_scale_pairs": saturated,
        "verdict": verdict,
        "results": results,
    }, indent=2))
    print(f"DONE, wrote {out}", flush=True)


if __name__ == "__main__":
    main()
