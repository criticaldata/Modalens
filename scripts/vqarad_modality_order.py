#!/usr/bin/env python3
"""VQA-RAD modality-order ablation (#347; mirrors MIMIC EXP-M43 #98).

Is the residual grounding failure a decoder-ordering effect rather than a real one? Render every
case both ways -- image then question, and question then image -- and re-measure. Per order:
accuracy vs ground truth on the concordant image, the image-ignoring rate recomputed from that
order's own concordant/discordant pair, and the answer-change rate between the two orders on the
same case. If the ignoring rate collapses when the order flips, the lane's 0.385 image-ignoring
rate is a rendering artifact rather than a grounding failure; the verdict line says which way it
came out.

n=52 is the lane's hard ceiling (#268), so every rate carries a bootstrap 95% CI and the
order difference goes through a paired bootstrap -- at this n only a large shift is readable.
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
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_modality_order")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
# modalens.render.messages_for renders [image, text], so image_first is the order every existing
# VQA-RAD number was measured under. question_first is the new one.
ORDERS = ("image_first", "question_first")
BASELINE = "image_first"
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = all 52 cases

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def _free_max_memory(headroom=0.85):
    """Per-GPU caps from ACTUAL free memory (the #346 lesson).

    device_map="auto" sizes from each card's TOTAL memory, so on this shared box it packs the
    27B onto the first cards and collides with whoever is already resident. Sizing from
    mem_get_info spreads it over what is actually free instead.
    """
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    # device_map="auto": the 27B does not fit on one of the box's GPUs, accelerate shards it
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=_free_max_memory())
    model.eval()
    return model, proc


def _answer_ids(proc):
    ids = []
    for a in ("yes", "no"):
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


def _messages(image, question, order):
    """messages_for's conversation, but with the content parts in either order."""
    question = str(question).strip()
    if not question:
        raise ValueError("question/report must be non-empty")
    parts = [{"type": "image", "image": image}, {"type": "text", "text": question}]
    if order == "question_first":
        parts.reverse()
    elif order != "image_first":
        raise ValueError(order)
    return [{"role": "user", "content": parts}]


def _tokenize(proc, image, question, order):
    return proc.apply_chat_template(_messages(image, question, order), add_generation_prompt=True,
                                    tokenize=True, return_dict=True, return_tensors="pt")


@torch.inference_mode()
def _predict(model, proc, question, image, answer_ids, order):
    inputs = _tokenize(proc, image, question, order).to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])): the last hidden state is already
    # final-normed, so re-projecting norms twice and misreads ~35% of near-tie answers (#382)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    logits = out.logits[0, -1]
    return int(logits[answer_ids].argmax())  # 0=yes, 1=no


def _ci(values):
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)]}


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    if LIMIT:
        pairs = pairs[:LIMIT]
    model, proc = _load(MODEL)
    aids = _answer_ids(proc)

    # the arm is a silent no-op if the chat template serializes both orders the same way
    probe = Image.open(pairs[0].concordant_image_id).convert("RGB")
    ids = {o: _tokenize(proc, probe, pairs[0].report, o)["input_ids"] for o in ORDERS}
    if torch.equal(ids[ORDERS[0]], ids[ORDERS[1]]):
        raise ValueError("chat template renders both content orders identically")

    rows = []
    for p in pairs:
        con = Image.open(p.concordant_image_id).convert("RGB")
        dis = Image.open(p.discordant_image_id).convert("RGB")
        row = {"case_id": p.case_id, "gt": str(raw[qid(p.case_id)]["answer"]).strip().lower()}
        for order in ORDERS:
            row[order] = {
                "concordant": LABELS[_predict(model, proc, p.report, con, aids, order)],
                "discordant": LABELS[_predict(model, proc, p.report, dis, aids, order)],
            }
        rows.append(row)

    n = len(rows)
    per_order, ignoring = {}, {}
    for order in ORDERS:
        acc = [r[order]["concordant"] == r["gt"] for r in rows]
        ign = np.array([r[order]["concordant"] == r[order]["discordant"] for r in rows], float)
        ignoring[order] = ign
        per_order[order] = {"accuracy": _ci(acc), "image_ignoring_rate": _ci(ign),
                            "flip_rate": _ci(1.0 - ign)}

    change = [r[ORDERS[0]]["concordant"] != r[ORDERS[1]]["concordant"] for r in rows]
    alt = ORDERS[1] if ORDERS[0] == BASELINE else ORDERS[0]
    d = paired_bootstrap_diff_ci(ignoring[alt], ignoring[BASELINE], seed=0)
    moved = f"{ignoring[BASELINE].mean():.3f} ({BASELINE}) -> {ignoring[alt].mean():.3f} ({alt})"
    # only a COLLAPSE under the alternative order supports the artifact reading: it would mean the
    # lane's own rendering is what manufactures its ignoring rate. A rise says the opposite -- the
    # lane already renders in the more favourable order, so its residual survives the check.
    if d.low <= 0 <= d.high:
        verdict = (f"order-invariant: image-ignoring {moved}, difference CI spans 0 -- the "
                   f"residual image-ignoring is not a rendering artifact")
    elif d.point < 0:
        verdict = (f"order-sensitive: image-ignoring falls {abs(d.point):.3f}, {moved} -- the "
                   f"lane's {BASELINE} rendering inflates its own ignoring rate, so the residual "
                   f"is at least partly a rendering artifact")
    else:
        verdict = (f"order-sensitive: image-ignoring rises {d.point:.3f}, {moved} -- order is "
                   f"load-bearing, but the lane already uses the LESS ignoring-prone order, so its "
                   f"residual image-ignoring is not explained away as a rendering artifact")

    out = {"model": MODEL, "revision": REV, "n": n, "orders": list(ORDERS),
           "baseline_order": BASELINE, "per_order": per_order,
           "answer_change_rate_between_orders": _ci(change),  # concordant image, same case
           f"image_ignoring_delta_{alt}_minus_{BASELINE}": {
               "point": round(d.point, 4), "ci95": [round(d.low, 4), round(d.high, 4)]},
           "verdict": verdict}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
