"""EXP-M50 #160: real MIMIC steering intervention (IV-01..04) plus the CT-01 random-direction null.

Unlike a post-hoc logit-lens reprojection of a cached residual (a cheap proxy that does not
prove the model's real output would change), this hooks a live MedGemma forward pass so the
measured flip is on the model's actual final-token logits. The steering vector is injected at
the answer-token position of a real decoder layer via ``register_forward_hook``.

IV-01: difference-of-means "look at the image" direction at the commitment layer, from cases
labelled by ``modalens.trajectory.label_image_ignoring`` on the existing cached readout store
(no GPU needed for this half).
IV-02: scale sweep, real forward pass per (case, scale), flip rate on image-ignoring discordant
cases (do they start tracking the swapped image).
IV-03: same sweep with the direction injected at every decoder layer instead of one (global vs
targeted).
IV-04: degradation, re-run the sweep's scale-0 vs best-scale on cases that were already
concordant-correct and see how many break.
CT-01: identical sweep with a random unit direction of the same norm, alongside the real one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from modalens.cache import ReadoutStore
from modalens.controls import random_unit_direction
from modalens.lens import TunedLensReadout
from modalens.render import MedGemmaLogitLens
from modalens.schema import Condition, Pair
from modalens.steer import difference_of_means_direction
from modalens.trajectory import label_image_ignoring


def _unwrap_layers(model):
    decoder = TunedLensReadout._unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    return decoder_core.layers


class _AddDirectionHook:
    """Adds ``scale * unit_direction`` to the answer-token position of a decoder layer's output."""

    def __init__(self, direction: torch.Tensor, position: int):
        self.direction = direction
        self.position = position
        self.scale = 0.0

    def __call__(self, module, inputs, output):
        if self.scale == 0.0:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        hidden[:, self.position, :] = hidden[:, self.position, :] + self.scale * self.direction.to(
            dtype=hidden.dtype, device=hidden.device
        )
        return output


def _answer_position(attention_mask: torch.Tensor) -> int:
    valid = attention_mask[0].nonzero(as_tuple=False).reshape(-1)
    return int(valid[-1].item())


def _forward_answer_logits(
    lens: MedGemmaLogitLens, pair: Pair, condition: Condition, hooks: list
) -> np.ndarray:
    inputs = lens.build_inputs(pair, condition)
    position = _answer_position(inputs["attention_mask"])
    for h in hooks:
        h.position = position
    with torch.inference_mode():
        output = lens.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
    row = output.logits.reshape(-1, output.logits.shape[-1])[-1, lens.answer_token_ids]
    return row.detach().float().cpu().numpy()


def flip_and_degradation(
    lens: MedGemmaLogitLens,
    pairs: list[Pair],
    hooks: list,
    direction: torch.Tensor,
    scale: float,
    image_ignoring: np.ndarray,
    concordant_correct: np.ndarray,
) -> dict:
    for h in hooks:
        h.scale = scale
    flips, eligible, degraded, degrade_eligible = 0, 0, 0, 0
    for pair, ignoring, was_correct in zip(pairs, image_ignoring, concordant_correct):
        logits = _forward_answer_logits(lens, pair, Condition.DISCORDANT, hooks)
        pred = lens.answer_labels[int(np.argmax(logits))]
        if ignoring:
            eligible += 1
            if pred == pair.discordant_answer:
                flips += 1
        if was_correct:
            degrade_eligible += 1
            concordant_logits = _forward_answer_logits(lens, pair, Condition.CONCORDANT, hooks)
            concordant_pred = lens.answer_labels[int(np.argmax(concordant_logits))]
            if concordant_pred != pair.answer:
                degraded += 1
    for h in hooks:
        h.scale = 0.0
    return {
        "flip_rate": flips / eligible if eligible else 0.0,
        "n_eligible": eligible,
        "degradation_rate": degraded / degrade_eligible if degrade_eligible else 0.0,
        "n_degrade_eligible": degrade_eligible,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="cached readout+residual .npz for direction/labels")
    ap.add_argument("--pairs", required=True, help="pairs.json matching --store's case order")
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--revision", default="2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f")
    ap.add_argument("--layer", type=int, default=20, help="commitment layer, 0-indexed decoder block")
    ap.add_argument(
        "--scales",
        default="0:500:1500:3000:6000",
        help="colon-separated (not comma: sbatch --export splits on commas). Must be a real "
        "fraction of the residual norm at --layer (~12,300 at layer 20 for MedGemma-27B on "
        "MIMIC), a unit-direction nudge of a few units is noise.",
    )
    ap.add_argument(
        "--scales-relative",
        action="store_true",
        help="treat --scales as FRACTIONS of the mean residual norm at --layer rather than "
        "absolute units. Required for the EXP-M39 #94 per-layer sweep: the residual norm "
        "grows with depth, so one absolute sweep is a large perturbation at an early layer "
        "and a negligible one late, which would confound intervention layer with "
        "perturbation strength.",
    )
    ap.add_argument("--limit", type=int, default=150, help="real forward passes are expensive")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    with open(args.pairs) as fh:
        pair_dicts = json.load(fh)
    by_id = {d["case_id"]: d for d in pair_dicts}
    case_ids = store.case_ids[: args.limit]
    pairs = [Pair(**by_id[cid]) for cid in case_ids if cid in by_id]
    n = len(pairs)
    keep = [i for i, cid in enumerate(case_ids) if cid in by_id]

    image_ignoring = np.array(
        [label_image_ignoring(store.concordant[i], store.discordant[i]) for i in keep]
    )
    concordant_correct = np.array(
        [
            pairs[j].answer is not None
            and store.answer_labels[int(np.argmax(store.concordant[keep[j]][-1]))] == pairs[j].answer
            for j in range(n)
        ]
    )

    layer_residuals = store.all_layer_residual[keep, args.layer, :]
    direction = difference_of_means_direction(layer_residuals, image_ignoring)
    random_direction = random_unit_direction(dim=layer_residuals.shape[-1], seed=args.seed)

    print(f"=== EXP-M50 #160: real MIMIC steering, {n} cases, layer {args.layer} ===")
    print(f"image-ignoring: {int(image_ignoring.sum())}/{n}, concordant-correct: {int(concordant_correct.sum())}/{n}")

    lens = MedGemmaLogitLens.load(store.answer_labels or ["yes", "no"], model_name=args.model, revision=args.revision)
    layers = _unwrap_layers(lens.model)
    device = next(lens.model.parameters()).device
    dtype = lens.model.dtype
    direction_t = torch.tensor(direction.unit, dtype=dtype, device=device)
    random_t = torch.tensor(random_direction.unit, dtype=dtype, device=device)

    # position is per-case (sequence length varies); each hook's .position is set fresh by
    # _forward_answer_logits before every forward call, this initial value is never used as-is.
    targeted_hook = _AddDirectionHook(direction_t, position=0)
    targeted_handle = layers[args.layer].register_forward_hook(targeted_hook)
    global_hooks = [_AddDirectionHook(direction_t, position=0) for _ in layers]
    global_handles = [layer.register_forward_hook(h) for layer, h in zip(layers, global_hooks)]
    for h in global_hooks:
        h.scale = 0.0
    random_hook = _AddDirectionHook(random_t, position=0)

    scales = [float(s) for s in args.scales.split(":")]
    # Mean per-case L2 norm of the residual at the intervention layer. Reported either way so
    # an absolute sweep can be converted after the fact; used as the unit when --scales-relative.
    # The cast is load-bearing: the store is float16, and the sum of 5376 squared late-layer
    # components overflows fp16's ~65k ceiling to inf, which would silently make every relative
    # scale inf. Norms span ~800 (layer 0) to ~66,000 (layer 41) on real MIMIC residuals.
    mean_residual_norm = float(np.linalg.norm(layer_residuals.astype(np.float32), axis=-1).mean())
    if args.scales_relative:
        scales = [s * mean_residual_norm for s in scales]
        print(f"scales relative to mean residual norm {mean_residual_norm:.1f} at layer {args.layer}")
    print(f"absolute scales: {[round(s, 1) for s in scales]}")
    results: dict = {"targeted": [], "global": [], "random_null": []}

    for scale in scales:
        for h in global_hooks:
            h.scale = 0.0
        r = flip_and_degradation(lens, pairs, [targeted_hook], direction_t, scale, image_ignoring, concordant_correct)
        r["scale"] = scale
        results["targeted"].append(r)
        print(f"targeted scale={scale}: flip={r['flip_rate']:.3f} ({r['n_eligible']}) degrade={r['degradation_rate']:.3f}")

    targeted_handle.remove()
    for h in global_hooks:
        h.scale = 0.0
    for scale in scales:
        r = flip_and_degradation(lens, pairs, global_hooks, direction_t, scale, image_ignoring, concordant_correct)
        r["scale"] = scale
        results["global"].append(r)
        print(f"global   scale={scale}: flip={r['flip_rate']:.3f} ({r['n_eligible']}) degrade={r['degradation_rate']:.3f}")

    for handle in global_handles:
        handle.remove()
    random_handle = layers[args.layer].register_forward_hook(random_hook)
    for scale in scales:
        r = flip_and_degradation(lens, pairs, [random_hook], random_t, scale, image_ignoring, concordant_correct)
        r["scale"] = scale
        results["random_null"].append(r)
        print(f"random   scale={scale}: flip={r['flip_rate']:.3f} ({r['n_eligible']}) degrade={r['degradation_rate']:.3f}")
    random_handle.remove()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_cases": n,
        "layer": args.layer,
        "model": args.model,
        "revision": args.revision,
        "store": str(args.store),
        "n_image_ignoring": int(image_ignoring.sum()),
        "n_concordant_correct": int(concordant_correct.sum()),
        "direction_norm": float(np.linalg.norm(direction.raw)),
        "mean_residual_norm": mean_residual_norm,
        "scales_relative": bool(args.scales_relative),
        "scales": scales,
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"DONE, wrote {out}")


if __name__ == "__main__":
    main()
