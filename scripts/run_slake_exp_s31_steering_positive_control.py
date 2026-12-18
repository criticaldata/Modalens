#!/usr/bin/env python3
"""EXP-S31 (#282): SLAKE steering positive control (mirrors MIMIC #264 / EXP-M58).

Three real forward-hook arms on MedGemma-27B, norm-relative scale grid:

1. *Answer-axis DOM ceiling* — mean residual of yes-answering cases minus no.
   Per-case sign pushes against the unsteered prediction. If this cannot flip
   ≥20% of cases at some scale, the injection path is broken.
2. *Probe-direction* — unit vector from a LogisticProbe fit at the steer layer
   on the image-ignoring label (weights mapped back to residual space).
3. *Directional ablation* — ``h - scale * (h · u) u`` along the answer-axis unit.

Steer layer via ``partition_commitment`` (clamped into residual index). Scales
default to ``0,0.25,0.5,1,2,4,8`` × **median** residual L2 at that layer.

CPU prep from the cached residual store; GPU for hooked forwards::

    CUDA_VISIBLE_DEVICES=7 python scripts/run_slake_exp_s31_steering_positive_control.py \\
      --out /data/PROJECTS/modalens/runs/<run_id>/metrics/summary.json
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
from modalens.probe import LogisticProbe
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.stats import bootstrap_ci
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
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n <= 0:
        raise SystemExit("zero-norm steering direction")
    return (v / n).astype(np.float32)


@torch.inference_mode()
def _predict(
    model,
    proc,
    inner,
    question: str,
    image: Image.Image,
    answer_ids: list[int],
    layer: int | None = None,
    add_vec: np.ndarray | None = None,
    ablate_u: np.ndarray | None = None,
    ablate_scale: float = 0.0,
) -> int:
    """Greedy yes/no from model logits (not a re-projection of hidden_states[-1]).

    Gemma3 returns ``hidden_states[-1]`` already final-RMSNorm'd (#382/#388). Reading
    ``head(norm(hidden_states[-1]))`` double-norms and can flip near-tie argmaxes; use
    ``out.logits`` instead (same contract as ``modalens.render._logit_lens_rows`` / #390).
    """
    msgs = messages_for(image, question)
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    handle = None
    if layer is not None and (add_vec is not None or ablate_u is not None):
        dtype = next(inner.layers[layer].parameters()).dtype
        device = model.device
        add_t = (
            None
            if add_vec is None
            else torch.tensor(add_vec, dtype=dtype, device=device)
        )
        abl_t = (
            None
            if ablate_u is None
            else torch.tensor(ablate_u, dtype=dtype, device=device)
        )
        scale = float(ablate_scale)

        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if add_t is not None:
                h[:, -1, :] = h[:, -1, :] + add_t
            if abl_t is not None and scale != 0.0:
                v = h[:, -1, :]
                coeff = (v * abl_t).sum(dim=-1, keepdim=True)
                h[:, -1, :] = v - scale * coeff * abl_t
            return out

        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        out = model(**inputs, use_cache=False)
        logits = out.logits[0, -1]
        return int(logits[answer_ids].argmax())
    finally:
        if handle is not None:
            handle.remove()


def _rate_ci(hits: list[int] | np.ndarray) -> list[float] | None:
    arr = np.asarray(hits, dtype=float)
    if arr.size == 0:
        return None
    ci = bootstrap_ci(arr, np.mean, n_boot=10000, seed=0)
    return [float(ci.low), float(ci.high)]


def _cell(scale_rel: float, scale_abs: float, flips: list[int], broke: list[int]) -> dict:
    flip_rate = float(np.mean(flips)) if flips else 0.0
    deg_rate = float(np.mean(broke)) if broke else 0.0
    return {
        "scale_relative": scale_rel,
        "scale_absolute": scale_abs,
        "n": len(flips),
        "flip_rate": flip_rate,
        "flip_rate_ci95": _rate_ci(flips),
        "degradation_rate": deg_rate,
        "degradation_rate_ci95": _rate_ci(broke),
        "n_degrade_eligible": len(broke),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument("--pairs", default="/data/PROJECTS/modalens/data/slake/pairs_full.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--layer", type=int, default=-1, help="-1 = partition_commitment median, clamped")
    ap.add_argument(
        "--scales",
        default="0,0.25,0.5,1,2,4,8,20,40,80",
        help="Fractions of median residual L2 at the steer layer "
        "(includes hi-scale points so the ≥20% ceiling is not underpowered)",
    )
    ap.add_argument("--limit", type=int, default=0, help="0 = all cases")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--arms",
        default="answer_axis,probe,ablation",
        help="Comma subset of answer_axis,probe,ablation",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("need all_layer_residual to estimate steering directions")
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    n = len(store.case_ids)
    X = np.asarray(store.all_layer_residual, dtype=np.float32)
    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    lab = {name: i for i, name in enumerate(labels)}
    yes_i, no_i = lab["yes"], lab["no"]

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
    ign_part = partition_commitment([t for t in traj if t.image_ignoring])
    n_resid_layers = int(X.shape[1])
    if args.layer < 0:
        if ign_part.median is None:
            raise SystemExit("no diverged image-ignoring cases for partition median")
        layer = min(round(float(ign_part.median)), n_resid_layers - 1)
        layer_source = "partition_median_clamped"
    else:
        layer = int(args.layer)
        layer_source = "cli_pin"
        if not (0 <= layer < n_resid_layers):
            raise SystemExit(f"--layer {layer} out of residual range 0..{n_resid_layers - 1}")

    R = X[:, layer, :]
    finite = np.isfinite(R).all(axis=1)
    if not finite.any():
        raise SystemExit(f"no finite residuals at layer {layer}")
    if not finite.all():
        print(f"warning: dropping {int((~finite).sum())} non-finite residual rows at L{layer}")

    med_norm = float(np.median(np.linalg.norm(R[finite], axis=-1)))
    mean_norm = float(np.linalg.norm(R[finite], axis=-1).mean())
    scale_rels = [float(s) for s in args.scales.split(",")]
    scale_abs = [s * med_norm for s in scale_rels]

    cached_ans = np.array(
        [final_answer(store.concordant[i], as_logits=True) for i in range(n)], dtype=int
    )
    gold = np.array([lab[str(p["label"]).lower()] for p in ordered], dtype=int)

    # Arm 1: answer-axis DOM from cached model answers (yes-mean − no-mean).
    yes_mask = finite & (cached_ans == yes_i)
    no_mask = finite & (cached_ans == no_i)
    if yes_mask.sum() < 2 or no_mask.sum() < 2:
        raise SystemExit("need both yes and no answering cases for answer-axis DOM")
    answer_axis = _unit(R[yes_mask].mean(axis=0) - R[no_mask].mean(axis=0))

    # Arm 2: probe weights → residual-space direction.
    probe = LogisticProbe().fit(R[finite], ignoring[finite].astype(float))
    assert probe.weights is not None and probe.std is not None
    probe_raw = (probe.weights / probe.std).astype(np.float32)
    probe_u = _unit(probe_raw)
    probe_acc = probe.accuracy(R[finite], ignoring[finite].astype(int))

    idx = [i for i in range(n) if finite[i]]
    if args.limit > 0:
        idx = idx[: args.limit]

    print(
        f"S31 positive control: N={n} steer={len(idx)} layer={layer} ({layer_source}) "
        f"med_resid_norm={med_norm:.1f} mean_resid_norm={mean_norm:.1f} "
        f"probe_acc={probe_acc:.3f} still_apart={len(ign_part.still_apart)} "
        f"never_diverged_ign={len(ign_part.never_diverged)}"
    )
    print(f"relative scales: {scale_rels}")
    print(f"absolute scales: {[round(s, 2) for s in scale_abs]}")
    print("loading MedGemma...")
    model, proc, inner = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    print("baselines...")
    base_pred: dict[int, int] = {}
    for i in idx:
        p = ordered[i]
        img = Image.open(p["concordant_image_id"]).convert("RGB")
        base_pred[i] = _predict(
            model, proc, inner, p["report"], img, answer_ids
        )
    agree_cache = float(np.mean([base_pred[i] == cached_ans[i] for i in idx]))
    print(f"  unsteered agrees with cached final argmax: {agree_cache:.3f}")

    def sweep_answer_axis() -> list[dict]:
        cells = []
        for rel, abs_s in zip(scale_rels, scale_abs):
            flips: list[int] = []
            broke: list[int] = []
            for i in idx:
                p = ordered[i]
                img = Image.open(p["concordant_image_id"]).convert("RGB")
                before = base_pred[i]
                # Push toward the opposite answer class along the yes−no axis.
                sign = -1.0 if before == yes_i else 1.0
                vec = (sign * abs_s * answer_axis).astype(np.float32)
                after = (
                    before
                    if abs_s == 0.0
                    else _predict(
                        model,
                        proc,
                        inner,
                        p["report"],
                        img,
                        answer_ids,
                        layer,
                        add_vec=vec,
                    )
                )
                flips.append(int(after != before))
                if before == gold[i]:
                    broke.append(int(after != before))
            cell = _cell(rel, abs_s, flips, broke)
            cells.append(cell)
            print(
                f"  answer_axis rel={rel:g}: flip={cell['flip_rate']:.3f} "
                f"degrad={cell['degradation_rate']:.3f}"
            )
        return cells

    def sweep_additive(unit: np.ndarray, tag: str) -> list[dict]:
        cells = []
        for rel, abs_s in zip(scale_rels, scale_abs):
            flips: list[int] = []
            broke: list[int] = []
            vec = (abs_s * unit).astype(np.float32)
            for i in idx:
                p = ordered[i]
                img = Image.open(p["concordant_image_id"]).convert("RGB")
                before = base_pred[i]
                after = (
                    before
                    if abs_s == 0.0
                    else _predict(
                        model,
                        proc,
                        inner,
                        p["report"],
                        img,
                        answer_ids,
                        layer,
                        add_vec=vec,
                    )
                )
                flips.append(int(after != before))
                if before == gold[i]:
                    broke.append(int(after != before))
            cell = _cell(rel, abs_s, flips, broke)
            cells.append(cell)
            print(
                f"  {tag} rel={rel:g}: flip={cell['flip_rate']:.3f} "
                f"degrad={cell['degradation_rate']:.3f}"
            )
        return cells

    def sweep_ablation(unit: np.ndarray) -> list[dict]:
        cells = []
        for rel, abs_s in zip(scale_rels, scale_abs):
            # Interpret relative scale as projection-removal strength (1.0 = full ablate).
            flips: list[int] = []
            broke: list[int] = []
            for i in idx:
                p = ordered[i]
                img = Image.open(p["concordant_image_id"]).convert("RGB")
                before = base_pred[i]
                after = (
                    before
                    if rel == 0.0
                    else _predict(
                        model,
                        proc,
                        inner,
                        p["report"],
                        img,
                        answer_ids,
                        layer,
                        ablate_u=unit,
                        ablate_scale=rel,
                    )
                )
                flips.append(int(after != before))
                if before == gold[i]:
                    broke.append(int(after != before))
            cell = _cell(rel, abs_s, flips, broke)
            cells.append(cell)
            print(
                f"  ablation rel={rel:g}: flip={cell['flip_rate']:.3f} "
                f"degrad={cell['degradation_rate']:.3f}"
            )
        return cells

    want = {a.strip() for a in args.arms.split(",") if a.strip()}
    answer_cells = probe_pos = probe_neg = abl_cells = []
    if "answer_axis" in want:
        print("arm1 answer-axis DOM...")
        answer_cells = sweep_answer_axis()
    if "probe" in want:
        print("arm2 probe direction (+ignore)...")
        probe_pos = sweep_additive(probe_u, "probe+")
        print("arm2 probe direction (−ignore)...")
        probe_neg = sweep_additive(-probe_u, "probe-")
    if "ablation" in want:
        print("arm3 directional ablation (answer-axis)...")
        abl_cells = sweep_ablation(answer_axis)

    def best(cells: list[dict]) -> dict:
        return max(cells, key=lambda c: c["flip_rate"])

    empty = {"scale_relative": None, "scale_absolute": None, "n": 0, "flip_rate": 0.0,
             "flip_rate_ci95": None, "degradation_rate": 0.0, "degradation_rate_ci95": None,
             "n_degrade_eligible": 0}
    answer_best = best(answer_cells) if answer_cells else empty
    probe_best = best(probe_pos + probe_neg) if (probe_pos or probe_neg) else empty
    abl_best = best(abl_cells) if abl_cells else empty
    # Selective ceiling: flip must exceed degradation by >=20pp. Raw flip that tracks
    # degradation is collapse/disruption, not controlled steering (#392 review).
    for cell in answer_cells:
        cell["excess_over_degradation"] = float(
            cell["flip_rate"] - cell["degradation_rate"]
        )
    best_excess_cell = (
        max(answer_cells, key=lambda c: c["excess_over_degradation"])
        if answer_cells
        else empty
    )
    best_excess = float(best_excess_cell.get("excess_over_degradation", 0.0))
    ceiling_ok = bool(answer_cells and best_excess >= 0.20)

    summary = {
        "issue": 282,
        "exp": "EXP-S31",
        "task": "SLAKE steering positive control (mirrors #264 / EXP-M58)",
        "applies": "Yes",
        "source_store": str(args.store),
        "model": args.model,
        "revision": args.revision,
        "n_cases": n,
        "n_steered": len(idx),
        "n_image_ignoring": int(ignoring.sum()),
        "n_grounded": int((~ignoring).sum()),
        "steer_layer": layer,
        "layer_source": layer_source,
        "never_diverged_rate_ignoring": len(ign_part.never_diverged) / max(1, int(ignoring.sum())),
        "still_apart_rate_ignoring": len(ign_part.still_apart) / max(1, int(ignoring.sum())),
        "n_never_diverged_ignoring": len(ign_part.never_diverged),
        "n_still_apart_ignoring": len(ign_part.still_apart),
        "median_residual_norm": med_norm,
        "mean_residual_norm": mean_norm,
        "scale_mode": "relative_to_median_residual_norm",
        "scales_relative": scale_rels,
        "scales_absolute": scale_abs,
        "unsteered_agrees_with_cache": agree_cache,
        "probe_train_accuracy": probe_acc,
        "arms": {
            "answer_axis_dom": answer_cells,
            "probe_direction_positive": probe_pos,
            "probe_direction_negative": probe_neg,
            "directional_ablation_answer_axis": abl_cells,
        },
        "best": {
            "answer_axis_dom": answer_best,
            "probe_direction": probe_best,
            "directional_ablation": abl_best,
        },
        "ceiling_criterion": "excess_over_degradation = flip_rate - degradation_rate >= 0.20",
        "ceiling_fires_ge_20pct": ceiling_ok,
        "ceiling_fires_ge_20pct_raw_flip": bool(
            answer_cells and answer_best["flip_rate"] >= 0.20
        ),
        "best_excess_over_degradation": best_excess,
        "injection_path": "ok" if ceiling_ok else "broken_or_collapse",
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S31 steering positive control",
            "mimic_counterpart": "#264 / EXP-M58",
            "steer_layer": layer,
            "answer_axis_best_flip": answer_best["flip_rate"],
            "answer_axis_best_scale_rel": answer_best["scale_relative"],
            "answer_axis_best_degradation": answer_best["degradation_rate"],
            "answer_axis_best_excess_over_degradation": best_excess,
            "probe_best_flip": probe_best["flip_rate"],
            "ablation_best_flip": abl_best["flip_rate"],
            "ceiling_fires_ge_20pct": ceiling_ok,
            "status": "Yes",
        },
        "notes": [
            "Answer-axis sign is per-case anti-prediction along yes−no DOM.",
            "Probe ± reported separately; best taken over both signs.",
            "Ablation scale is projection-removal strength (rel=1 full ablate).",
            "Norm reference is median residual L2 (issue #264/#282), not mean.",
            "Readout uses out.logits (not head(norm(hidden_states[-1]))); fixes #388 double-norm (#390).",
            "Ceiling uses excess_over_degradation, not raw flip (#392 review).",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                "steer_layer": layer,
                "ceiling_fires_ge_20pct": ceiling_ok,
                "best_excess_over_degradation": best_excess,
                "answer_best": answer_best,
                "probe_best": probe_best,
                "ablation_best": abl_best,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
