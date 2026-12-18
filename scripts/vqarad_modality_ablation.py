#!/usr/bin/env python3
"""VQA-RAD modality ablation (#266) — the drop-a-modality arm of the control matrix (#277).

Four conditions per concordant case: real image + real question, text-only (blank image), image-
only (neutral "Answer yes or no."), and both dropped. Per condition we report accuracy and the
yes-fraction (the model's answer bias when a modality is missing). image_adds_accuracy =
concordant - question_only is the accuracy the image actually contributes over text alone.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import blank_image_for, messages_for
from modalens.schema import Condition

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_modality")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
NEUTRAL = "Answer yes or no."
CONDITIONS = ["concordant", "question_only", "image_only", "both_dropped"]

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


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    cases = load_cases("outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(cases, seed=0)
    model, proc, inner, norm, head = _load("google/medgemma-27b-it")
    aids = _answer_ids(proc)

    rows = []
    for p in pairs:
        real = Image.open(p.image_for(Condition.CONCORDANT)).convert("RGB")
        blank = blank_image_for(real)
        q = p.report
        gt = str(raw[qid(p.case_id)]["answer"]).strip().lower()
        preds = {
            "concordant": LABELS[_predict(model, proc, inner, norm, head, q, real, aids)],
            "question_only": LABELS[_predict(model, proc, inner, norm, head, q, blank, aids)],
            "image_only": LABELS[_predict(model, proc, inner, norm, head, NEUTRAL, real, aids)],
            "both_dropped": LABELS[_predict(model, proc, inner, norm, head, NEUTRAL, blank, aids)],
        }
        rows.append({"case_id": p.case_id, "gt": gt, **preds})

    acc = {c: float(np.mean([r[c] == r["gt"] for r in rows])) for c in CONDITIONS}
    yes = {c: float(np.mean([r[c] == "yes" for r in rows])) for c in CONDITIONS}
    conditions = {c: {"accuracy": round(acc[c], 4), "yes_fraction": round(yes[c], 4)} for c in CONDITIONS}
    out = {"model": "google/medgemma-27b-it", "revision": REV, "n": len(rows),
           "conditions": conditions,
           "image_adds_accuracy": round(acc["concordant"] - acc["question_only"], 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
