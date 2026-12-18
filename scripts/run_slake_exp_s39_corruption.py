#!/usr/bin/env python3
"""EXP-S39 (#290): SLAKE graded image-corruption dose-response (mirrors #272 / EXP-M66).

Degrade each concordant image along three ladders; watch yes/no answers via ``out.logits``.
Blank saturation uses ``blank_image_for`` (occlusion f=1.0). Level 0 is predicted once and
reused. Per ladder: accuracy, answer-change rate, bootstrap CIs, and ``spearman_trend``.

Ladders match the VQA-RAD / OmniMed matrix arms (blur / noise-sigma / occlusion fractions)::

    CUDA_VISIBLE_DEVICES=1 python scripts/run_slake_exp_s39_corruption.py \\
      --out /data/PROJECTS/modalens/runs/<run_id>/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.cache import ReadoutStore
from modalens.eval import spearman_trend
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, blank_image_for, messages_for
from modalens.stats import bootstrap_ci

LEVELS = {
    "blur": [0, 1, 2, 4, 8],
    "noise": [0, 10, 25, 50, 100],
    "occlusion": [0.0, 0.25, 0.5, 0.75, 1.0],
}
CHANCE = 0.5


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
    return model, proc


def _answer_ids(proc) -> list[int]:
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


@torch.inference_mode()
def _predict(model, proc, question: str, image: Image.Image, answer_ids: list[int]) -> str:
    inputs = proc.apply_chat_template(
        messages_for(image, question),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    out = model(**inputs, use_cache=False)
    logits = out.logits[0, -1]
    return ["yes", "no"][int(logits[answer_ids].argmax())]


def _corrupt(kind: str, image: Image.Image, level: float, rng: np.random.Generator) -> Image.Image:
    if kind == "blur":
        if level <= 0:
            return image
        return image.filter(ImageFilter.GaussianBlur(level))
    if kind == "noise":
        if level <= 0:
            return image
        arr = np.asarray(image).astype(np.float32)
        arr = arr + rng.normal(0.0, float(level), size=arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "occlusion":
        if level >= 1.0:
            return blank_image_for(image)
        if level <= 0:
            return image
        w, h = image.size
        s = round((float(level) * w * h) ** 0.5)
        x, y = (w - s) // 2, (h - s) // 2
        patch = image.copy()
        patch.paste((127, 127, 127), (x, y, x + s, y + s))
        return patch
    raise ValueError(kind)


def _rate_ci(hits: np.ndarray) -> dict:
    ci = bootstrap_ci(hits.astype(float), np.mean, n_boot=10000, seed=0)
    return {
        "rate": float(ci.point),
        "ci95": [float(ci.low), float(ci.high)],
    }


def _trend(levels: list[float], ys: list[float]) -> dict:
    try:
        t = spearman_trend(levels, ys)
        return {"rho": float(t.rho), "z": float(t.z), "p_two_sided": float(t.p_two_sided)}
    except ValueError as exc:
        return {"rho": None, "z": None, "p_two_sided": None, "undefined_reason": str(exc)}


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
    gold = [str(p["label"]).lower() for p in ordered]

    print(f"S39 corruption dose-response: n={n} loading MedGemma...")
    model, proc = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)
    rng = np.random.default_rng(args.seed)

    rows = []
    for i, p in enumerate(ordered):
        image = Image.open(p["concordant_image_id"]).convert("RGB")
        q = p["report"]
        clean = _predict(model, proc, q, image, answer_ids)
        row = {"case_id": p["case_id"], "gt": gold[i], "clean_pred": clean}
        for kind, levels in LEVELS.items():
            preds = [clean]
            for lv in levels[1:]:
                corrupted = _corrupt(kind, image, lv, rng)
                preds.append(_predict(model, proc, q, corrupted, answer_ids))
            row[kind] = preds
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    curves = {}
    for kind, levels in LEVELS.items():
        cells = []
        accs, changes = [], []
        for j, lv in enumerate(levels):
            acc_hits = np.array([r[kind][j] == r["gt"] for r in rows], dtype=float)
            chg_hits = np.array([r[kind][j] != r["clean_pred"] for r in rows], dtype=float)
            acc = _rate_ci(acc_hits)
            chg = _rate_ci(chg_hits)
            cell = {
                "level": lv,
                "accuracy": acc["rate"],
                "accuracy_ci95": acc["ci95"],
                "answer_change_rate": chg["rate"],
                "answer_change_rate_ci95": chg["ci95"],
                "n": n,
            }
            cells.append(cell)
            accs.append(acc["rate"])
            changes.append(chg["rate"])
            print(
                f"  {kind} lv={lv}: acc={acc['rate']:.3f} change={chg['rate']:.3f}",
                flush=True,
            )
        curves[kind] = {
            "levels": levels,
            "cells": cells,
            "accuracy_trend": _trend(levels, accs),
            "answer_change_trend": _trend(levels, changes),
        }

    blank_change = curves["occlusion"]["cells"][-1]["answer_change_rate"]
    summary = {
        "issue": 290,
        "exp": "EXP-S39",
        "task": "SLAKE graded corruption dose-response (mirrors #272 / EXP-M66)",
        "applies": "Yes",
        "model": args.model,
        "revision": args.revision,
        "n": n,
        "chance": CHANCE,
        "readout": "out.logits",
        "levels": LEVELS,
        "source_store": str(args.store),
        "source_pairs": str(args.pairs),
        "curves": curves,
        "blank_saturation_answer_change": blank_change,
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S39 graded corruption",
            "mimic_counterpart": "#272 / EXP-M66",
            "n": n,
            "clean_accuracy": curves["blur"]["cells"][0]["accuracy"],
            "blur_change_at_max": curves["blur"]["cells"][-1]["answer_change_rate"],
            "noise_change_at_max": curves["noise"]["cells"][-1]["answer_change_rate"],
            "occlusion_blank_change": blank_change,
            "blur_change_rho": curves["blur"]["answer_change_trend"].get("rho"),
            "noise_change_rho": curves["noise"]["answer_change_trend"].get("rho"),
            "occlusion_change_rho": curves["occlusion"]["answer_change_trend"].get("rho"),
            "status": "Yes",
        },
        "notes": [
            "Ladders match VQA-RAD/OmniMed matrix (blur radius, noise sigma, occlusion fraction).",
            "Occlusion f=1.0 uses render.blank_image_for (canonical blank saturation).",
            "Readout uses out.logits (avoids #388 double-norm).",
            "Spearman trends on accuracy (expect negative) and answer-change (expect positive).",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    per_case = out.parent / "per_case.json"
    per_case.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(summary["matrix_row"], indent=2))
    print(f"wrote {out}")
    print(f"wrote {per_case}")


if __name__ == "__main__":
    main()
