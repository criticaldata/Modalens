#!/usr/bin/env python3
"""EXP-S34 (#285): SLAKE attention knockout to image tokens (mirrors MIMIC #267 / EXP-M61).

Causal depth probe: at each swept decoder layer, block text-query attention to the 256
image-token keys (eager additive mask → −inf), re-decode yes/no from ``out.logits``, and
measure answer flip vs the unhooked baseline.

**Primary result is the all-layer arm.** Default per-layer sweep ``0:62:4`` only hits
Gemma-3 *sliding* layers (full-attn is 5 mod 6, including NLA L41). Treat the curve as
sliding-only exploratory unless ``--layers 5:62:6`` (or denser) is used.

Controls:

* ``noop``   — hook path enabled with nothing masked; must be bit-identical to baseline
* ``all``    — mask text→image at every layer; positive control (must move answers)
* ``random`` — non-image keys (SLAKE: ~15–26 eligible tokens; **cannot** count-match 256
  image keys — report the asymmetry; do not read peak−random as image-specificity)
* ``image``  — the per-layer measurement

Masking is text-query rows only (full key-column masking NaNs the first image row).
Attention is pinned to ``eager``: under SDPA the mask is ``None`` and the hook is a silent
no-op that fabricates a flat zero-flip curve.

    CUDA_VISIBLE_DEVICES=6 HF_HOME=/data/.cache/huggingface HF_HUB_OFFLINE=1 \\
      python scripts/run_slake_exp_s34_attention_knockout.py \\
      --layers 0:62:4 \\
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
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.stats import bootstrap_ci
from modalens.trajectory import final_answer

IMAGE_TOKEN_ID = 262144
MM_TOKENS_PER_IMAGE = 256
ARMS = ("noop", "image", "random", "all")


class KnockoutHook:
    """Rewrite the additive attention mask so text queries cannot see chosen key positions."""

    def __init__(self, layer_index: int):
        self.layer_index = layer_index
        self.enabled = False
        self.key_positions: np.ndarray | None = None
        self.query_positions: np.ndarray | None = None
        self.n_calls = 0
        self.n_masked_calls = 0
        self.saw_none_mask = False
        self.last_mask_shape: tuple[int, ...] | None = None

    def __call__(self, module, args, kwargs):
        self.n_calls += 1
        mask = kwargs.get("attention_mask")
        if mask is None:
            self.saw_none_mask = True
            raise RuntimeError(
                f"layer {self.layer_index} received attention_mask=None; load with "
                f"attn_implementation='eager' (SDPA makes the knockout a silent no-op)"
            )
        self.last_mask_shape = tuple(mask.shape)
        if not self.enabled or self.key_positions is None or len(self.key_positions) == 0:
            return None

        mask = mask.clone()
        neg = torch.finfo(mask.dtype).min
        keys = torch.as_tensor(self.key_positions, device=mask.device, dtype=torch.long)
        if self.query_positions is None:
            mask[..., keys] = neg
        else:
            queries = torch.as_tensor(
                self.query_positions, device=mask.device, dtype=torch.long
            )
            mask[..., queries.unsqueeze(-1), keys.unsqueeze(0)] = neg

        live = (mask > neg / 2).any(dim=-1)
        if not bool(live.all()):
            raise RuntimeError(
                f"layer {self.layer_index}: {int((~live).sum())} query rows fully masked "
                f"(softmax would NaN)"
            )
        self.n_masked_calls += 1
        kwargs["attention_mask"] = mask
        return args, kwargs


def _parse_layers(spec: str, n_layers: int) -> list[int]:
    """Parse ``a:b:step`` slices or comma-separated explicit layer lists.

    Colons mean slice; commas always mean an explicit list (so ``0,31,61`` is three
    layers, not ``range(0, 31, 61)``).
    """
    if not spec:
        return list(range(n_layers))
    text = spec.strip()
    if ":" in text:
        parts = [t.strip() for t in text.split(":")]
        if len(parts) != 3 or not all(p.lstrip("-").isdigit() for p in parts):
            raise SystemExit(f"layer slice must be a:b:step, got {spec!r}")
        a, b, step = (int(p) for p in parts)
        return list(range(a, min(b, n_layers), step))
    layers = [int(t) for t in text.split(",") if t.strip()]
    bad = [layer for layer in layers if not 0 <= layer < n_layers]
    if bad:
        raise SystemExit(f"layers out of range for a {n_layers}-layer model: {bad}")
    return layers


def _load_model(model_id: str, revision: str, device: str):
    proc = AutoProcessor.from_pretrained(model_id, revision=revision)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="eager",
        )
    model.eval()
    impl = getattr(model.config, "_attn_implementation", None)
    if impl != "eager":
        raise SystemExit(
            f"attention implementation is {impl!r}, not 'eager'; knockout would be a silent no-op"
        )
    return model, proc


def _decoder_layers(model):
    # MedGemma ImageTextToText: model.model.language_model.layers
    decoder = getattr(model, "language_model", None)
    if decoder is None and hasattr(model, "model"):
        decoder = getattr(model.model, "language_model", model.model)
    core = getattr(decoder, "model", decoder)
    layers = getattr(core, "layers", None)
    if layers is None:
        raise SystemExit("could not locate decoder layers for knockout hooks")
    return layers


def _answer_ids(proc) -> list[int]:
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


def image_token_positions(inputs) -> np.ndarray:
    ids = inputs["input_ids"][0].detach().cpu().numpy()
    by_id = np.flatnonzero(ids == IMAGE_TOKEN_ID)
    if "token_type_ids" in inputs:
        tt = inputs["token_type_ids"][0].detach().cpu().numpy()
        by_type = np.flatnonzero(tt == 1)
        if not np.array_equal(by_id, by_type):
            raise RuntimeError(
                f"image token signals disagree: {len(by_id)} by input_ids vs "
                f"{len(by_type)} by token_type_ids"
            )
    if len(by_id) != MM_TOKENS_PER_IMAGE:
        raise RuntimeError(
            f"expected {MM_TOKENS_PER_IMAGE} image tokens, found {len(by_id)}"
        )
    return by_id


def _rate(flags: np.ndarray) -> dict:
    ci = bootstrap_ci(flags.astype(float), np.mean, n_boot=10000, seed=0)
    return {
        "rate": float(ci.point),
        "ci95": [float(ci.low), float(ci.high)],
        "n": int(flags.size),
        "n_flipped": int(flags.sum()),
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
    ap.add_argument("--layers", default="0:62:4", help="layer list or a:b:step (default stride-4)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    if args.limit > 0:
        ordered = ordered[: args.limit]
    n = len(ordered)

    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    cached = [
        labels[int(final_answer(store.concordant[i], as_logits=True))] for i in range(n)
    ]

    print(f"S34 attention knockout: n={n} loading MedGemma (eager)...", flush=True)
    model, proc = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)
    layer_modules = _decoder_layers(model)
    n_layers = len(layer_modules)
    swept = _parse_layers(args.layers, n_layers)
    layer_types = list(getattr(model.config.text_config, "layer_types", []) or [])
    sliding_window = getattr(model.config.text_config, "sliding_window", None)
    device = getattr(model, "device", None) or next(model.parameters()).device

    hooks = [KnockoutHook(i) for i in range(n_layers)]
    handles = [
        layer_modules[i].self_attn.register_forward_pre_hook(hooks[i], with_kwargs=True)
        for i in range(n_layers)
    ]
    print(
        f"  n_layers={n_layers} sweep={swept} arms={args.arms} "
        f"sliding_window={sliding_window}",
        flush=True,
    )

    def clear() -> None:
        for h in hooks:
            h.enabled = False
            h.key_positions = None
            h.query_positions = None

    def build(pair: dict):
        image = Image.open(pair["concordant_image_id"]).convert("RGB")
        inputs = proc.apply_chat_template(
            messages_for(image, pair["report"]),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        img_pos = image_token_positions(inputs)
        seq_len = int(inputs["input_ids"].shape[1])
        if sliding_window and seq_len > sliding_window:
            raise RuntimeError(
                f"{pair['case_id']} is {seq_len} tokens > sliding_window {sliding_window}"
            )
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        return moved, img_pos, seq_len

    @torch.inference_mode()
    def predict(moved) -> tuple[str, np.ndarray]:
        out = model(**moved, use_cache=False, return_dict=True, logits_to_keep=1)
        row = out.logits.reshape(-1, out.logits.shape[-1])[-1, answer_ids].float()
        arr = row.detach().cpu().numpy()
        return ["yes", "no"][int(arr.argmax())], arr

    # Baseline once per case (hooks installed but disabled).
    prepared = []
    baseline_pred: dict[str, str] = {}
    baseline_logits: dict[str, np.ndarray] = {}
    clear()
    for i, pair in enumerate(ordered):
        moved, img_pos, seq_len = build(pair)
        pred, logits = predict(moved)
        baseline_pred[pair["case_id"]] = pred
        baseline_logits[pair["case_id"]] = logits
        prepared.append((pair, moved, img_pos, seq_len))
        if (i + 1) % 25 == 0:
            print(f"  baseline {i + 1}/{n}", flush=True)
    if any(h.saw_none_mask for h in hooks):
        raise SystemExit("hook saw attention_mask=None during baseline; refusing")

    agree_cache = float(
        np.mean(
            [baseline_pred[p["case_id"]] == cached[i] for i, p in enumerate(ordered)]
        )
    )
    print(f"baseline done; agrees_with_cache={agree_cache:.3f}", flush=True)

    rng = np.random.default_rng(args.seed)
    random_positions: dict[str, np.ndarray] = {}
    image_shares = []
    for pair, _moved, img_pos, seq_len in prepared:
        non_image = np.setdiff1d(np.arange(seq_len), img_pos)
        non_image = non_image[(non_image > 0) & (non_image < seq_len - 1)]
        k = min(len(img_pos), len(non_image))
        random_positions[pair["case_id"]] = rng.choice(non_image, size=k, replace=False)
        image_shares.append(len(img_pos) / seq_len)

    def run_arm(arm: str, layer: int | None) -> tuple[dict, dict[str, str]]:
        clear()
        preds: dict[str, str] = {}
        flip_flags = []
        identical = []
        correct = []
        for pair, moved, img_pos, seq_len in prepared:
            text_pos = np.setdiff1d(np.arange(seq_len), img_pos)
            if arm == "noop":
                pass
            elif arm == "image":
                hooks[layer].enabled = True
                hooks[layer].key_positions = img_pos
                hooks[layer].query_positions = text_pos
            elif arm == "random":
                hooks[layer].enabled = True
                hooks[layer].key_positions = random_positions[pair["case_id"]]
                hooks[layer].query_positions = text_pos
            elif arm == "all":
                for h in hooks:
                    h.enabled = True
                    h.key_positions = img_pos
                    h.query_positions = text_pos
            pred, logits = predict(moved)
            cid = pair["case_id"]
            preds[cid] = pred
            flip_flags.append(pred != baseline_pred[cid])
            identical.append(np.array_equal(logits, baseline_logits[cid]))
            correct.append(pred == str(pair["label"]).lower())
            clear()
        flags = np.array(flip_flags, dtype=float)
        block = _rate(flags)
        row = {
            "arm": arm,
            "layer": layer,
            "layer_type": layer_types[layer] if layer is not None and layer_types else None,
            **{k: block[k] for k in ("rate", "ci95", "n", "n_flipped")},
            "flip_rate": block["rate"],
            "flip_rate_ci95": block["ci95"],
            "identical_logit_rate": float(np.mean(identical)),
            "accuracy": float(np.mean(correct)),
        }
        return row, preds

    controls: dict = {}
    sweep: list[dict] = []
    per_case: dict[str, dict] = {
        p["case_id"]: {
            "case_id": p["case_id"],
            "gt": str(p["label"]).lower(),
            "baseline": baseline_pred[p["case_id"]],
            "cached_concordant": cached[i],
            "n_image_tokens": int(len(prepared[i][2])),
            "seq_len": int(prepared[i][3]),
            "image_token_share": float(image_shares[i]),
            "per_layer_image": {},
            "per_layer_random": {},
        }
        for i, p in enumerate(ordered)
    }

    if "noop" in args.arms:
        noop, _ = run_arm("noop", None)
        controls["noop"] = noop
        print(
            f"noop: flip={noop['flip_rate']:.4f} identical={noop['identical_logit_rate']:.4f}",
            flush=True,
        )
        if noop["identical_logit_rate"] != 1.0 or noop["flip_rate"] != 0.0:
            raise SystemExit(
                f"no-op not bit-identical (identical={noop['identical_logit_rate']}, "
                f"flip={noop['flip_rate']}); refusing"
            )

    if "all" in args.arms:
        all_layer, all_preds = run_arm("all", None)
        controls["all_layer"] = all_layer
        for cid, pred in all_preds.items():
            per_case[cid]["all_layers_image"] = pred
        print(
            f"all_layer: flip={all_layer['flip_rate']:.4f} "
            f"identical={all_layer['identical_logit_rate']:.4f} acc={all_layer['accuracy']:.3f}",
            flush=True,
        )
        if all_layer["identical_logit_rate"] > 0.5:
            raise SystemExit(
                f"all-layer left {all_layer['identical_logit_rate']:.1%} bit-identical; "
                f"mask not reaching attention"
            )

    for layer in swept:
        for arm in ("image", "random"):
            if arm not in args.arms:
                continue
            row, preds = run_arm(arm, layer)
            sweep.append(row)
            key = "per_layer_image" if arm == "image" else "per_layer_random"
            for cid, pred in preds.items():
                per_case[cid][key][str(layer)] = pred
            print(
                f"L{layer:02d} {arm:6s} flip={row['flip_rate']:.4f} "
                f"ci={row['flip_rate_ci95']} type={row['layer_type']}",
                flush=True,
            )

    for handle in handles:
        handle.remove()

    image_rows = [r for r in sweep if r["arm"] == "image"]
    random_rows = {r["layer"]: r for r in sweep if r["arm"] == "random"}
    if image_rows:
        peak = max(image_rows, key=lambda r: r["flip_rate"])
        ctrl = random_rows.get(peak["layer"])
        margin = peak["flip_rate"] - ctrl["flip_rate"] if ctrl else None
        if peak["flip_rate"] < 0.01:
            verdict = (
                f"no layer reached 1% flip (peak {peak['flip_rate']:.4f} at L{peak['layer']}); "
                f"image access not causally load-bearing at any single swept layer"
            )
        elif ctrl is not None and margin is not None and margin <= 0:
            verdict = (
                f"peak image flip {peak['flip_rate']:.4f} at L{peak['layer']} does not exceed "
                f"random-token {ctrl['flip_rate']:.4f}; effect is attention-mass removal, not image"
            )
        else:
            verdict = (
                f"peak image flip {peak['flip_rate']:.4f} at L{peak['layer']}, "
                f"{margin:+.4f} over random-token control"
            )
    else:
        peak = None
        margin = None
        verdict = "no verdict: image sweep arms were not run"
    print(f"VERDICT: {verdict}", flush=True)

    all_ctrl = controls.get("all_layer")
    summary = {
        "issue": 285,
        "exp": "EXP-S34",
        "task": "SLAKE attention knockout to image tokens (mirrors #267 / EXP-M61)",
        "applies": "Yes",
        "model": args.model,
        "revision": args.revision,
        "n": n,
        "n_layers": n_layers,
        "layers_swept": swept,
        "attn_implementation": "eager",
        "readout": "out.logits",
        "mask_scope": "text query rows → image keys",
        "image_token_id": IMAGE_TOKEN_ID,
        "mm_tokens_per_image": MM_TOKENS_PER_IMAGE,
        "mean_image_token_share_of_sequence": float(np.mean(image_shares)),
        "source_store": str(args.store),
        "source_pairs": str(args.pairs),
        "unsteered_agrees_with_cache": agree_cache,
        "seed": args.seed,
        "controls": {
            k: {kk: vv for kk, vv in v.items() if kk != "predictions"}
            for k, v in controls.items()
        },
        "per_layer_image": [
            {
                "layer": r["layer"],
                "layer_type": r["layer_type"],
                "flip_rate": r["flip_rate"],
                "flip_rate_ci95": r["flip_rate_ci95"],
                "n_flipped": r["n_flipped"],
            }
            for r in image_rows
        ],
        "per_layer_random": [
            {
                "layer": r["layer"],
                "flip_rate": r["flip_rate"],
                "flip_rate_ci95": r["flip_rate_ci95"],
                "n_flipped": r["n_flipped"],
            }
            for r in sweep
            if r["arm"] == "random"
        ],
        "peak_layer": None if peak is None else peak["layer"],
        "peak_layer_flip_rate": None if peak is None else peak["flip_rate"],
        "peak_minus_random": margin,
        "all_layers_image_flip_rate": None if all_ctrl is None else all_ctrl["flip_rate"],
        "all_layers_image_flip_rate_ci95": None
        if all_ctrl is None
        else all_ctrl["flip_rate_ci95"],
        "verdict": verdict,
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S34 attention knockout",
            "mimic_counterpart": "#267 / EXP-M61",
            "n": n,
            "layers_swept": swept,
            "peak_layer": None if peak is None else peak["layer"],
            "peak_layer_flip_rate": None if peak is None else peak["flip_rate"],
            "peak_minus_random": margin,
            "all_layers_image_flip_rate": None
            if all_ctrl is None
            else all_ctrl["flip_rate"],
            "status": "Yes",
        },
        "notes": [
            "Port of MIMIC KnockoutHook (eager, text-query→image-key, fail on None mask).",
            "Default sweep is stride-4; densify around peak if a transition appears.",
            "Readout uses out.logits (avoids #388 double-norm).",
            "Random keys drawn once per case and reused across layers.",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    per_path = out.parent / "per_case.json"
    per_path.write_text(json.dumps(list(per_case.values()), indent=2) + "\n")
    print(
        json.dumps(
            {
                "peak_layer": summary["peak_layer"],
                "peak_layer_flip_rate": summary["peak_layer_flip_rate"],
                "peak_minus_random": summary["peak_minus_random"],
                "all_layers_image_flip_rate": summary["all_layers_image_flip_rate"],
                "verdict": verdict,
                "matrix_row": summary["matrix_row"],
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    print(f"wrote {per_path}")


if __name__ == "__main__":
    main()
