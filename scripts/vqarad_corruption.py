#!/usr/bin/env python3
"""VQA-RAD graded image-corruption dose-response (#272; #277 control matrix arm).

Take each pair's concordant image + its real question and degrade the image along three ladders
of increasing severity, then watch the answer. If the model is grounded, accuracy should fall and
the answer-change rate should climb as the image gets destroyed, saturating at the blank image.

  * blur       -- GaussianBlur(radius) for radius in [0, 1, 2, 4, 8]
  * noise      -- additive Gaussian pixel noise at sigma in [0, 10, 25, 50, 100]
  * occlusion  -- centered grey (127,127,127) square over fraction f of the area for
                  f in [0.0, 0.25, 0.5, 0.75, 1.0]; f=1.0 is the fully-blank saturation point

Level 0 of every ladder is the untouched image, so its accuracy is the clean baseline and matches
across the three types -- we predict it once per case and reuse it (blank arm: #256).
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import blank_image_for, messages_for

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_corruption")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
LEVELS = {"blur": [0, 1, 2, 4, 8], "noise": [0, 10, 25, 50, 100],
          "occlusion": [0.0, 0.25, 0.5, 0.75, 1.0]}

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def _answer_ids(proc):
    ids = []
    for a in ("yes", "no"):
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


@torch.inference_mode()
def _predict(model, proc, inner, norm, head, question, image, answer_ids, layer=None, vec=None):
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    handle = None
    if vec is not None:
        v = torch.tensor(vec, dtype=next(inner.layers[layer].parameters()).dtype, device=model.device)
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] = h[:, -1, :] + v
            return out
        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        # the model's own logits, NOT head(norm(hidden_states[-1])): Gemma3 already applied
        # the decoder norm to that state, so re-projecting it norms twice (#382/#388)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        logits = out.logits[0, -1]
        return int(logits[answer_ids].argmax())  # 0=yes, 1=no
    finally:
        if handle is not None:
            handle.remove()


def corrupt(kind, image, level, rng):
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(level))
    if kind == "noise":
        arr = np.asarray(image).astype(np.int16) + rng.normal(0, level, (*image.size[::-1], 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "occlusion":
        if level >= 1.0:  # a square can't cover a non-square image, so blank it outright
            return blank_image_for(image)
        w, h = image.size
        s = round((level * w * h) ** 0.5)
        x, y = (w - s) // 2, (h - s) // 2
        patch = image.copy()
        patch.paste((127, 127, 127), (x, y, x + s, y + s))
        return patch
    raise ValueError(kind)


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    model, proc, inner, norm, head = _load(MODEL)
    aids = _answer_ids(proc)
    rng = np.random.default_rng(0)  # ponytail: shared seeded rng, reproducible given the fixed pair order

    rows = []
    for p in pairs:
        image = Image.open(p.concordant_image_id).convert("RGB")
        clean = LABELS[_predict(model, proc, inner, norm, head, p.report, image, aids)]
        gt = str(raw[qid(p.case_id)]["answer"]).strip().lower()
        row = {"case_id": p.case_id, "gt": gt, "clean_pred": clean}
        for kind, levels in LEVELS.items():
            preds = [clean]  # level 0 == clean, predicted once above
            for lv in levels[1:]:
                c = corrupt(kind, image, lv, rng)
                preds.append(LABELS[_predict(model, proc, inner, norm, head, p.report, c, aids)])
            row[kind] = preds
        rows.append(row)

    n = len(rows)
    curves = {}
    for kind, levels in LEVELS.items():
        curves[kind] = [{
            "level": lv,
            "accuracy": round(float(np.mean([r[kind][j] == r["gt"] for r in rows])), 4),
            "answer_change_rate": round(float(np.mean([r[kind][j] != r["clean_pred"] for r in rows])), 4),
            "n": n,
        } for j, lv in enumerate(levels)]

    out = {"model": MODEL, "revision": REV, "n": n, "levels": LEVELS, "curves": curves}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
