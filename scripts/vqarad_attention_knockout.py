#!/usr/bin/env python3
"""VQA-RAD attention knockout to the image tokens (#267; #277 control matrix arm).

Layer-swept: at one decoder layer, block every query from attending to the image-token key
positions (add -inf to those columns of the 4D additive mask, eager attention), re-run, and see if
the answer moves vs the unmasked baseline. A layer whose knockout flips answers is a layer where the
model's reading of the image is load-bearing. Controls: no-op (the baseline), all-layers (mask the
image everywhere at once, an upper bound on image reliance), and random-token (mask the same number
of random non-image text keys at every layer, so a flip means "the image specifically", not "any K
tokens removed"). image token = <image_soft_token> (id 262144).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import messages_for

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_attention_knockout")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
IMAGE_TOKEN_ID = 262144
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = all 52 cases

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager")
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


def _mask_keys_hook(key_positions):
    """Pre-hook: block attention to `key_positions` by driving those mask columns to -inf, for this
    layer's call only (clone, never mutate the shared mask)."""
    def hook(_module, args, kwargs):
        am = kwargs.get("attention_mask")
        idx = None
        if am is None:
            for i, a in enumerate(args):
                if torch.is_tensor(a) and a.dim() == 4:
                    am, idx = a, i
                    break
        if am is None:
            return None  # no editable mask (should not happen under eager)
        am = am.clone()
        am[..., key_positions] = torch.finfo(am.dtype).min
        if idx is None:
            return args, {**kwargs, "attention_mask": am}
        args = list(args)
        args[idx] = am
        return tuple(args), kwargs
    return hook


@torch.inference_mode()
def _predict(model, proc, head, norm, question, image, answer_ids, layers=(), key_positions=None):
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    handles = []
    if key_positions is not None and len(layers):
        hook = _mask_keys_hook(key_positions)
        for layer in layers:
            handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        # the model's own logits, NOT head(norm(hidden_states[-1])): Gemma3 already applied
        # the decoder norm to that state, so re-projecting it norms twice (#382/#388)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        logits = out.logits[0, -1]
        return int(logits[answer_ids].argmax()), inputs["input_ids"][0]
    finally:
        for h in handles:
            h.remove()


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    if LIMIT:
        pairs = pairs[:LIMIT]
    model, proc, inner, norm, head = _load("google/medgemma-27b-it")
    aids = _answer_ids(proc)
    layers = list(inner.layers)
    nl = len(layers)
    rng = np.random.default_rng(0)

    per_layer_change = np.zeros(nl)
    all_img_change = 0
    rand_change = 0
    rows = []
    for p in pairs:
        image = Image.open(p.concordant_image_id).convert("RGB")
        base, ids = _predict(model, proc, head, norm, p.report, image, aids)
        img_pos = torch.nonzero(ids == IMAGE_TOKEN_ID, as_tuple=True)[0]
        # random control: same count of non-image, non-special text keys (exclude the last/answer pos)
        text_pos = [i for i in range(len(ids) - 1) if int(ids[i]) != IMAGE_TOKEN_ID]
        rand_pos = torch.tensor(rng.choice(text_pos, size=min(len(img_pos), len(text_pos)), replace=False))

        layer_preds = []
        for li in range(nl):
            pred, _ = _predict(model, proc, head, norm, p.report, image, aids,
                               layers=[layers[li]], key_positions=img_pos)
            layer_preds.append(pred)
            per_layer_change[li] += pred != base
        all_pred, _ = _predict(model, proc, head, norm, p.report, image, aids,
                               layers=layers, key_positions=img_pos)
        rand_pred, _ = _predict(model, proc, head, norm, p.report, image, aids,
                                layers=layers, key_positions=rand_pos)
        all_img_change += all_pred != base
        rand_change += rand_pred != base
        rows.append({"case_id": p.case_id, "gt": str(raw[qid(p.case_id)]["answer"]).strip().lower(),
                     "baseline": LABELS[base], "n_image_tokens": len(img_pos),
                     "per_layer": [LABELS[x] for x in layer_preds],
                     "all_layers_image": LABELS[all_pred], "random_token": LABELS[rand_pred]})

    n = len(rows)
    curve = [{"layer": li, "answer_change_rate": round(float(per_layer_change[li] / n), 4)} for li in range(nl)]
    out = {"model": "google/medgemma-27b-it", "revision": REV, "n": n, "n_layers": nl,
           "per_layer_answer_change": curve,
           "all_layers_image_answer_change": round(float(all_img_change / n), 4),
           "random_token_answer_change": round(float(rand_change / n), 4),
           "peak_layer": int(np.argmax(per_layer_change)),
           "peak_layer_change": round(float(per_layer_change.max() / n), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
