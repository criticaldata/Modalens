#!/usr/bin/env python3
"""SLAKE difference-of-means steering intervention (#173 / MIMIC #160).

Real forward-pass intervention on MedGemma:
  1. IV-01, DOM "look at the image" direction at the median commitment layer
     among image-ignoring cases: mean(grounded) - mean(ignoring).
  2. IV-02, scale sweep; flip rate among image-ignoring cases.
  3. IV-04, degradation on cases already correct (unsteered == gold).
  4. CT-01, random unit direction magnitude-matched to DOM (must not flip like DOM).

Uses cached residuals only to *estimate* the direction; answers are re-read from
fresh forwards with a residual hook (same pattern as ``steer_omnimedvqa.py``).

``--resummarize <summary.json> --out <path>`` re-derives the post-sweep selection, null
gate and verdict from an existing summary's committed sweep cells on CPU, without a model
or a store. It cannot repair cells produced by a wrong readout; it only records what the
current selection says about them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.cache import ReadoutStore
from modalens.controls import control_gap, passes_null_control, random_unit_direction
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case, final_answer, partition_commitment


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
    inner = model.model.language_model
    return model, proc, inner


def _answer_ids(proc) -> list[int]:
    # Match GL-02 single-token yes/no continuation.
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


@torch.inference_mode()
def _predict_yes_no(
    model,
    proc,
    inner,
    question: str,
    image: Image.Image,
    answer_ids: list[int],
    layer: int | None = None,
    vec: np.ndarray | None = None,
) -> int:
    msgs = messages_for(image, question)
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    handle = None
    if vec is not None and layer is not None:
        v = torch.tensor(
            vec, dtype=next(inner.layers[layer].parameters()).dtype, device=model.device
        )

        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] = h[:, -1, :] + v
            return out

        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        out = model(**inputs, output_hidden_states=True)
        # Gemma3's hidden_states[-1] is already post-final-norm. Re-projecting it with
        # inner.norm applies the decoder norm twice and can change near-tie answers;
        # use the model's own logits for the fresh forward pass (#382/#388/#390).
        return int(out.logits[0, -1, answer_ids].argmax())
    finally:
        if handle is not None:
            handle.remove()


def _net(cell: dict) -> float:
    return float(cell["flip_toward_gold_rate"] - cell["degradation"])


def _effect_key(cell: dict) -> tuple[float, float]:
    # Select the intervention scale by the directional effect, not by net utility.
    # Net utility is reported as a secondary harm/benefit diagnostic; selecting on it
    # would let a no-op scale hide a direction that moves answers in both directions
    # (every active scale net-negative makes the inert cells the "best" ones).
    return (float(cell["flip_toward_gold_rate"]), -float(cell["degradation"]))


def summarize_sweeps(
    dom_cells: list[dict],
    rnd_cells: list[dict],
    *,
    clamped_from_censored: bool,
    margin: float = 0.05,
    detect_floor: float = 0.05,
) -> dict:
    """Post-sweep selection, null-control gate and verdict from the two sweep tables.

    Pure over the cells, so it can be re-derived on CPU from a committed summary.json
    (``--resummarize``) and unit-tested without a model.
    """
    dom_best = max(dom_cells, key=_effect_key)
    rnd_best = max(rnd_cells, key=_effect_key)
    dom_net = _net(dom_best)
    rnd_net = _net(rnd_best)
    toward_gold_gap = control_gap(
        dom_best["flip_toward_gold_rate"], rnd_best["flip_toward_gold_rate"]
    )
    net_gap = control_gap(dom_net, rnd_net)
    # Protocol teeth: some scale must move answers (else the grid is below threshold).
    max_any_flip = max(
        max(c["flip_rate"] for c in dom_cells), max(c["flip_rate"] for c in rnd_cells)
    )
    protocol_can_detect = bool(max_any_flip >= detect_floor)
    # This is a directional null-control claim.  Keep net utility separate: the
    # intervention can be direction-specific while still harmful overall.
    beats = bool(
        passes_null_control(
            dom_best["flip_toward_gold_rate"],
            rnd_best["flip_toward_gold_rate"],
            margin=margin,
        )
    )
    if not protocol_can_detect:
        verdict = "inconclusive_protocol_below_threshold"
    elif clamped_from_censored and not beats:
        verdict = "inconclusive_right_censored_layer"
    elif beats and dom_net < 0.0:
        verdict = "dom_beats_random_null_net_negative"
    elif beats:
        verdict = "dom_beats_random_null"
    else:
        verdict = "null_or_negative"
    return {
        "scale_selection": "max_flip_toward_gold_rate_tie_break_min_degradation",
        "dom_best_flip": dom_best,
        "random_best_flip": rnd_best,
        "dom_best_net": dom_net,
        "random_best_net": rnd_net,
        "dom_minus_random_best_toward_gold": toward_gold_gap,
        "dom_minus_random_best_net": net_gap,
        "protocol_can_detect": protocol_can_detect,
        "max_observed_flip_rate": float(max_any_flip),
        "beats_random_null": beats,
        "verdict": verdict,
    }


def resummarize(src: Path, out: Path) -> dict:
    """Re-derive the post-sweep fields of an existing summary.json on CPU.

    The sweep cells are copied through unchanged; only the selection, null-control gate
    and verdict are recomputed with the current code. Nothing is re-read from the model,
    so this cannot repair cells produced by a wrong readout. The output says what it is.
    """
    src_bytes = src.read_bytes()
    source = json.loads(src_bytes)
    sel = source.get("steer_layer_selection") or {}
    derived = summarize_sweeps(
        source["steering_diff_of_means"],
        source["null_random_direction"],
        clamped_from_censored=bool(sel.get("right_censored_partition_median", False)),
    )
    summary = dict(source)
    summary.update(derived)
    summary["resummarize"] = {
        "source": str(src),
        "source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "cells_unchanged": True,
        "recomputed_fields": sorted(derived),
        "note": "CPU re-derivation of the post-sweep selection from the committed sweep "
        "cells; not a rerun. The cells carry whatever readout produced the source file.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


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
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--layer", type=int, default=-1, help="-1 = auto from --layer-policy")
    ap.add_argument(
        "--layer-policy",
        choices=("partition_median", "reconverged_median"),
        default="partition_median",
        help="When --layer=-1: partitioned median (incl. still-apart at n_layers) or "
        "reconverged-only median (interior depths only)",
    )
    ap.add_argument(
        "--scales",
        default="0.25,0.5,1,2,4",
        help="Comma-separated scales. Absolute multipliers of DOM raw by default; "
        "fractions of mean residual norm when --scales-relative",
    )
    ap.add_argument(
        "--scales-relative",
        action="store_true",
        help="Treat --scales as fractions of mean residual L2 at the steer layer and "
        "inject scale * unit(DOM). Matches run_mimic_steering.py; needed when late "
        "layers have tiny ||DOM_raw|| but large residual norms (post-final-norm row).",
    )
    ap.add_argument("--limit", type=int, default=0, help="0 = all image-ignoring cases")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--resummarize",
        default=None,
        help="Path to an existing summary.json: re-derive its post-sweep selection, null "
        "gate and verdict from the committed sweep cells on CPU (no model, no store) and "
        "write the result to --out.",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.resummarize:
        summary = resummarize(Path(args.resummarize), Path(args.out))
        print(json.dumps({k: summary[k] for k in (
            "steer_layer", "n_steered", "dom_best_flip", "random_best_flip",
            "beats_random_null", "protocol_can_detect", "verdict",
        )}, indent=2))
        print(f"wrote {args.out}")
        return

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("need all_layer_residual to estimate the steering direction")
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    n = len(store.case_ids)
    X = np.asarray(store.all_layer_residual, dtype=np.float32)
    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    lab = {name: i for i, name in enumerate(labels)}

    traj = [
        analyze_case(
            str(store.case_ids[i]),
            store.concordant[i],
            store.discordant[i],
            threshold=args.threshold,
        )
        for i in range(n)
    ]
    ignoring = np.array([t.image_ignoring for t in traj], dtype=bool)
    # Median over genuinely-diverged image-ignoring cases only. Never-diverged
    # cases carry commitment_layer==0 (not a depth) and must not enter the median.
    ign_part = partition_commitment([t for t in traj if t.image_ignoring])
    # still-apart cases enter the partition at n_layers (paper "62 of 62"), which is
    # one past the last residual index, clamp before indexing all_layer_residual.
    n_resid_layers = int(X.shape[1])
    recon_layers = np.asarray(
        [
            int(t.commitment_layer)
            for t in traj
            if t.image_ignoring
            and (not t.never_diverged)
            and t.commitment_layer is not None
        ],
        dtype=float,
    )
    median_raw = ign_part.median
    if args.layer < 0:
        if args.layer_policy == "reconverged_median":
            if recon_layers.size == 0:
                raise SystemExit("no reconverged image-ignoring cases for --layer-policy")
            layer = int(round(float(np.median(recon_layers))))
            layer_source = "reconverged_median"
        else:
            if median_raw is None:
                raise SystemExit("no diverged image-ignoring cases to pick a steer layer from")
            layer = min(int(round(median_raw)), n_resid_layers - 1)
            layer_source = "partition_median_clamped"
    else:
        layer = int(args.layer)
        layer_source = "cli_pin"
        if not (0 <= layer < n_resid_layers):
            raise SystemExit(f"--layer {layer} out of range for residual store 0..{n_resid_layers-1}")
    gold = np.array([lab[str(p["label"]).lower()] for p in ordered], dtype=int)
    cached_ans = np.array(
        [final_answer(store.concordant[i], as_logits=True) for i in range(n)], dtype=int
    )

    R_layer = X[:, layer, :]
    # float32: late-layer fp16 norms can overflow when squared.
    mean_residual_norm = float(np.linalg.norm(R_layer.astype(np.float32), axis=-1).mean())
    dom = difference_of_means_direction(R_layer, ignoring)
    dom_raw = dom.raw.astype(np.float32)
    dom_norm = float(np.linalg.norm(dom_raw))
    scale_tokens = [float(s) for s in args.scales.split(",")]
    if args.scales_relative:
        # MIMIC-style: inject (fraction * mean residual norm) * unit direction.
        scales_requested = scale_tokens
        scales = [s * mean_residual_norm for s in scale_tokens]
        dom_vec = (dom.unit * 1.0).astype(np.float32)
        rnd_vec = random_unit_direction(X.shape[-1], seed=args.seed).unit.astype(np.float32)
        scale_mode = "relative_to_mean_residual_norm_times_unit"
    else:
        # OmniMed-style: scale multiplies unnormalized DOM (scale=1 = full class gap).
        scales_requested = scale_tokens
        scales = scale_tokens
        dom_vec = dom_raw
        rnd_vec = (random_unit_direction(X.shape[-1], seed=args.seed).unit * dom_norm).astype(
            np.float32
        )
        scale_mode = "multiplier_of_dom_raw"

    idx = [i for i in range(n) if ignoring[i]]
    if args.limit > 0:
        idx = idx[: args.limit]

    print(
        f"SLAKE steer: N={n} ignoring={int(ignoring.sum())} grounded={int((~ignoring).sum())} "
        f"layer={layer} ({layer_source}) n_steer={len(idx)} "
        f"dom_norm={dom_norm:.1f} mean_resid_norm={mean_residual_norm:.1f} "
        f"still_apart={len(ign_part.still_apart)} scale_mode={scale_mode}"
    )
    print(f"absolute scales: {[round(s, 2) for s in scales]}")
    print("loading MedGemma...")
    model, proc, inner = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    # Fresh unsteered baselines for the steered subset (hook off).
    print("baselines...")
    base_pred = {}
    for i in idx:
        p = ordered[i]
        img = Image.open(p["concordant_image_id"]).convert("RGB")
        base_pred[i] = _predict_yes_no(
            model, proc, inner, p["report"], img, answer_ids
        )
    agree_cache = float(np.mean([base_pred[i] == cached_ans[i] for i in idx]))
    print(f"  unsteered agrees with cached final argmax: {agree_cache:.3f}")

    def sweep(vec_base: np.ndarray, tag: str) -> list[dict]:
        cells = []
        for sc in scales:
            vec = sc * vec_base
            flips = 0
            toward_gold = 0
            eligible_toward = 0
            correct_before = 0
            broke = 0
            for i in idx:
                p = ordered[i]
                img = Image.open(p["concordant_image_id"]).convert("RGB")
                before = base_pred[i]
                after = _predict_yes_no(
                    model, proc, inner, p["report"], img, answer_ids, layer, vec
                )
                if after != before:
                    flips += 1
                if before != gold[i]:
                    eligible_toward += 1
                    if after == gold[i]:
                        toward_gold += 1
                if before == gold[i]:
                    correct_before += 1
                    if after != before:
                        broke += 1
            cell = {
                "scale": sc,
                "n": len(idx),
                "flip_rate": round(flips / len(idx), 4),
                "flip_toward_gold_rate": round(toward_gold / max(1, eligible_toward), 4),
                "n_eligible_toward_gold": eligible_toward,
                "degradation": round(broke / max(1, correct_before), 4),
                "n_correct_before": correct_before,
            }
            cells.append(cell)
            print(f"  {tag} scale={sc:g}: flip={cell['flip_rate']:.3f} "
                  f"toward_gold={cell['flip_toward_gold_rate']:.3f} "
                  f"degrad={cell['degradation']:.3f}")
        return cells

    print("DOM sweep...")
    dom_cells = sweep(dom_vec, "dom")
    print("random null sweep...")
    rnd_cells = sweep(rnd_vec, "random")

    clamped_from_censored = bool(
        args.layer < 0
        and args.layer_policy == "partition_median"
        and median_raw is not None
        and int(round(median_raw)) >= n_resid_layers
    )
    derived = summarize_sweeps(
        dom_cells, rnd_cells, clamped_from_censored=clamped_from_censored
    )
    summary = {
        "issue": 173,
        "task": "SLAKE difference-of-means steering intervention",
        "source_store": str(args.store),
        "model": args.model,
        "revision": args.revision,
        "n_cases": n,
        "n_image_ignoring": int(ignoring.sum()),
        "n_grounded": int((~ignoring).sum()),
        "steer_layer": layer,
        "steer_layer_selection": {
            "method": layer_source,
            "layer_policy": args.layer_policy if args.layer < 0 else "cli_pin",
            "n_ignoring": int(ignoring.sum()),
            "n_never_diverged": int(len(ign_part.never_diverged)),
            "n_still_apart": int(len(ign_part.still_apart)),
            "n_reconverged": int(len(ign_part.reconverged)),
            "n_with_commitment_depth": int(ign_part.layers.size),
            "never_diverged_rate": float(ign_part.never_diverged_rate),
            "median_commitment_layer_raw": median_raw,
            "median_commitment_layer_used": float(layer),
            "median_reconverged_only": (
                float(np.median(recon_layers)) if recon_layers.size else None
            ),
            "right_censored_partition_median": clamped_from_censored,
        },
        "n_steered": len(idx),
        "dom_raw_norm": dom_norm,
        "mean_residual_norm": mean_residual_norm,
        "scale_mode": scale_mode,
        "readout": "out.logits_directly",
        "scales_requested": scales_requested,
        "scales_absolute": scales,
        "unsteered_agrees_with_cache": agree_cache,
        "scales": scales,
        "steering_diff_of_means": dom_cells,
        "null_random_direction": rnd_cells,
        **derived,
        "notes": [
            "Direction estimated from cached residuals; answers from hooked forwards using out.logits directly.",
            "The pre-#388 artifact used head(norm(hidden_states[-1])); rerun before interpreting its numbers.",
            "Relative mode: inject (fraction * mean residual norm) * unit(DOM); "
            "absolute mode: scale * DOM raw (OmniMed-style).",
            "Random null is magnitude-matched to the injected DOM vector.",
            "Scale selection is by toward-gold rate (tie-break: lower degradation); net utility is secondary.",
            "beats_random_null gates on toward-gold via passes_null_control, not raw flip or net utility.",
            "A direction-specific null-control pass can coexist with negative net utility; both are reported.",
            "If partition median is n_layers (still-apart right-censoring), clamping to "
            "n_layers-1 is recorded; a no-effect there is inconclusive without protocol teeth.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "steer_layer", "n_steered", "dom_best_flip", "random_best_flip",
        "beats_random_null", "protocol_can_detect", "verdict",
    )}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
