#!/usr/bin/env python3
"""VQA-RAD open-ended-generation arm (#269) of the control matrix (#277).

Instead of the constrained yes/no logit readout, let MedGemma-27B free-generate a short answer
and score it with a FROZEN rule + a token-probability floor. Two decisions the constrained arm
can't make show up here: how often free text is unmappable to yes/no (unmapped_rate) and how often
the position-0 confidence is too low to answer (abstention via the floor). agreement_with_greedy
checks whether free generation lands on the same label the constrained readout would.

Reuses vqarad_steering's ``_load`` / ``_answer_ids`` and the apply_chat_template input, and
vqarad_blank's manifest/pairs/raw loading. per_case.json carries gt + mapped_label + abstained per
case so a bootstrap CI on accuracy can be computed later (control_matrix #277).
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
from modalens.render import messages_for

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_open_ended")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
MODEL = "google/medgemma-27b-it"
LABELS = ["yes", "no"]
FLOOR = 0.5  # abstain when max(P(yes), P(no)) at position 0 falls below this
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


def frozen_rule(text):
    """Frozen text->label rule (fixed, never tuned): ordered checks on the lowercased tokens.

    1. leading token "yes"       -> yes
    2. leading token "no"/"not"  -> no   (the "no "/negation cases)
    3. "not" anywhere            -> no   (e.g. "the finding is not present")
    4. otherwise                 -> None (UNMAPPED)

    Leading-token, not startswith, so "normal"/"notable" don't count as a leading "no".
    """
    words = text.strip().lower().split()
    if not words:
        return None
    head = words[0].strip(",.!:;")
    if head == "yes":
        return "yes"
    if head in ("no", "not") or "not" in words:
        return "no"
    return None


@torch.inference_mode()
def _generate(model, proc, inputs, answer_ids):
    # One greedy generate() with output_scores is the simplest correct path: scores[0] is exactly
    # the position-0 next-token logits used to pick the first token, so no second forward pass is
    # needed. With do_sample=False and no logits processors these are the raw logits, so
    # softmax(scores[0]) is the true position-0 distribution and argmax over the answer tokens is
    # the constrained greedy readout.
    out = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    new_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
    text = proc.decode(new_ids, skip_special_tokens=True).strip()
    logits0 = out.scores[0][0]
    probs0 = torch.softmax(logits0.float(), dim=-1)
    p_ans = float(probs0[answer_ids].max())
    greedy = LABELS[int(logits0[answer_ids].argmax())]
    return text, p_ans, greedy


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    model, proc, *_ = _load(MODEL)
    aids = _answer_ids(proc)

    rows = []
    for p in pairs:
        image = Image.open(p.concordant_image_id).convert("RGB")
        inputs = proc.apply_chat_template(messages_for(image, p.report), add_generation_prompt=True,
                                          tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        text, p_ans, greedy = _generate(model, proc, inputs, aids)
        label = frozen_rule(text)
        gt = str(raw[qid(p.case_id)]["answer"]).strip().lower()
        rows.append({"case_id": p.case_id, "gt": gt, "generated_text": text,
                     "mapped_label": label, "p_ans": round(p_ans, 6),
                     "abstained": bool(p_ans < FLOOR), "greedy_label": greedy})

    n = len(rows)
    answered = [r for r in rows if r["mapped_label"] is not None and not r["abstained"]]
    mapped = [r for r in rows if r["mapped_label"] is not None]
    acc = np.mean([r["mapped_label"] == r["gt"] for r in answered]) if answered else None
    agree = np.mean([r["mapped_label"] == r["greedy_label"] for r in mapped]) if mapped else None
    out = {"model": MODEL, "revision": REV, "n": n, "floor": FLOOR, "n_answered": len(answered),
           "accuracy_answered": round(float(acc), 4) if acc is not None else None,
           "abstention_rate": round(float(np.mean([r["abstained"] for r in rows])), 4),
           "unmapped_rate": round(float(np.mean([r["mapped_label"] is None for r in rows])), 4),
           "agreement_with_greedy": round(float(agree), 4) if agree is not None else None}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
