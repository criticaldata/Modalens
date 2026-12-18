#!/usr/bin/env python3
"""OmniMedVQA attention knockout to the image tokens (#295, arm 4 of 10; mirrors MIMIC #267).

Layer-swept: at one decoder layer, block every query from attending to the image-token key
positions (add -inf to those columns of the 4D additive mask, eager attention), re-run, and see if
the predicted letter moves vs the unmasked baseline. A layer whose knockout changes the answer is a
layer where the model's reading of the image is load-bearing. Controls: no-op (the baseline),
all-layers (mask the image everywhere at once, an upper bound on image reliance), and random-key
(mask the same NUMBER of non-image keys at every layer, so a change means "the image specifically",
not "any K keys removed"). image token = <image_soft_token> (id 262144).

The answer space is the MCQ letter A/B/C/D, so chance is 0.25, not 0.5: a knockout that destroys
the answer signal outright leaves a uniform guess, which changes the letter on 1 - 0.25 = 0.75 of
cases. Every rate here is therefore reported against that ceiling, and with a bootstrap 95% CI --
the pool is the whole admissible release (#296), so n cannot be grown and the width is the result.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets.omnimedvqa import build_manifest, build_pairs_for_omnimedvqa
from modalens.render import free_max_memory
from modalens.stats import bootstrap_ci

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_attention_knockout")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = ["A", "B", "C", "D"]
CHANCE = 0.25
IMAGE_TOKEN_ID = 262144
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
LIMIT = int(os.environ.get("OMNI_LIMIT", "0")) or None  # smoke-test knob; None = the whole pool


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=free_max_memory(), attn_implementation="eager")
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def _letter_ids(proc):
    ids = []
    for letter in LETTERS:
        t = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (letter, t)
        ids.append(int(t[0]))
    assert len(set(ids)) == len(LETTERS), ids
    return ids


def _render(proc, model, question, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": question},
                                         {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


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
def _predict(model, proc, head, norm, question, image, letter_ids, layers=(), key_positions=None):
    inputs = _render(proc, model, question, image)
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
        return int(logits[letter_ids].argmax()), inputs["input_ids"][0]
    finally:
        for h in handles:
            h.remove()


def _rate(flags):
    c = bootstrap_ci(np.asarray(flags, dtype=float), seed=0)
    return {"rate": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)]}


def _change(flags):
    # a knockout that destroys the answer signal leaves a uniform guess over four letters, which
    # lands on a different letter 1 - CHANCE of the time: that, not 1.0, is the rate's ceiling
    r = _rate(flags)
    return {**r, "share_of_guessing_ceiling": round(r["rate"] / (1 - CHANCE), 4)}


def main():
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    build_manifest(ROOT, MANIFEST)
    pairs, _ = build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    if LIMIT:
        pairs = pairs[:LIMIT]
    model, proc, inner, norm, head = _load(MODEL)
    assert proc.tokenizer.convert_tokens_to_ids("<image_soft_token>") == IMAGE_TOKEN_ID
    lids = _letter_ids(proc)
    layers = list(inner.layers)
    nl = len(layers)
    rng = np.random.default_rng(0)

    rows = []
    for i, p in enumerate(pairs):
        image = Image.open(p.concordant_image_id).convert("RGB")
        base, ids = _predict(model, proc, head, norm, p.report, image, lids)
        img_pos = torch.nonzero(ids == IMAGE_TOKEN_ID, as_tuple=True)[0]
        # random control: same count of non-image keys (excluding the last/answer position). Image
        # tokens dominate the prompt, so this usually takes the entire text remainder.
        text_pos = [j for j in range(len(ids) - 1) if int(ids[j]) != IMAGE_TOKEN_ID]
        rand_pos = torch.tensor(rng.choice(text_pos, size=min(len(img_pos), len(text_pos)),
                                           replace=False))

        layer_preds = []
        for li in range(nl):
            pred, _ = _predict(model, proc, head, norm, p.report, image, lids,
                               layers=[layers[li]], key_positions=img_pos)
            layer_preds.append(pred)
        all_pred, _ = _predict(model, proc, head, norm, p.report, image, lids,
                               layers=layers, key_positions=img_pos)
        rand_pred, _ = _predict(model, proc, head, norm, p.report, image, lids,
                                layers=layers, key_positions=rand_pos)
        rows.append({"case_id": p.case_id, "modality": p.label, "gt": p.answer,
                     "baseline": LETTERS[base], "n_tokens": len(ids),
                     "n_image_tokens": len(img_pos), "n_random_keys": len(rand_pos),
                     "per_layer": [LETTERS[x] for x in layer_preds],
                     "all_layers_image": LETTERS[all_pred], "random_key": LETTERS[rand_pred]})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)} cases", flush=True)

    curve = [{"layer": li, **_change([r["per_layer"][li] != r["baseline"] for r in rows])}
             for li in range(nl)]
    peak = int(np.argmax([c["rate"] for c in curve]))
    acc = _rate([r["baseline"] == r["gt"] for r in rows])
    img_share = float(np.mean([r["n_image_tokens"] / r["n_tokens"] for r in rows]))
    out = {"model": MODEL, "revision": REV, "n": len(rows), "n_layers": nl,
           "answer_space": LETTERS, "chance": CHANCE,
           "baseline_accuracy": {**acc, "above_chance": round(acc["rate"] - CHANCE, 4)},
           "per_layer_answer_change": curve,
           "peak_layer": peak, "peak_layer_answer_change": curve[peak],
           "all_layers_image_answer_change":
               _change([r["all_layers_image"] != r["baseline"] for r in rows]),
           "random_key_answer_change": _change([r["random_key"] != r["baseline"] for r in rows]),
           "image_token_share_of_sequence": round(img_share, 4),
           "note": (f"image tokens are {img_share:.0%} of the prompt, so matching their count forces "
                    f"the random-key control to mask essentially the whole text remainder. It is a "
                    f"conservative control: it deletes more text than the image knockout deletes "
                    f"image, so the image rate exceeding it is a floor on image specificity, not an "
                    f"estimate of it. Rates are 4-way (chance {CHANCE}); a uniform guess changes the "
                    f"letter on {1 - CHANCE:.2f} of cases, which is what the guessing-ceiling share "
                    f"divides by. n is the whole admissible release (#296) and cannot be grown, so "
                    f"read every cell through its CI.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
