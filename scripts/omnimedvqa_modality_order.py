#!/usr/bin/env python3
"""OmniMedVQA modality-order ablation (#333; mirrors VQA-RAD #347 / MIMIC EXP-M43 #98).

Is the lane's image-ignoring rate a decoder-ordering effect? Render every case both ways --
question then image (the lane's own convention, see #391/d8f0ca0) and image then question --
and re-measure per order: accuracy vs gt on the concordant image, the image-ignoring rate
recomputed from that order's own concordant/discordant pair, and the answer-change rate
between orders on the same case. Only a COLLAPSE under the alternative order supports the
rendering-artifact reading.

The answer space is the 4-way MCQ letter (chance 0.25). n is the 427-pair admissible release
(#296 hard ceiling); every rate carries a bootstrap 95% CI and the order difference goes
through a paired bootstrap.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.render import free_max_memory
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci

RAW = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_modality_order")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = "ABCD"
CHANCE = 1 / len(LETTERS)
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
# The lane renders question then image (per-dataset convention made explicit in #391), so
# question_first is the order every existing OmniMedVQA number was measured under.
ORDERS = ("question_first", "image_first")
BASELINE = "question_first"


def _load():
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=free_max_memory())
    model.eval()
    return model, proc


def _letter_ids(proc):
    ids = []
    for letter in LETTERS:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


def _messages(image, question, order):
    parts = [{"type": "text", "text": str(question)}, {"type": "image", "image": image}]
    if order == "image_first":
        parts.reverse()
    elif order != "question_first":
        raise ValueError(order)
    return [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": parts}]


def _tokenize(proc, image, question, order):
    return proc.apply_chat_template(_messages(image, question, order), add_generation_prompt=True,
                                    tokenize=True, return_dict=True, return_tensors="pt")


@torch.inference_mode()
def _predict(model, proc, question, image, letter_ids, order):
    inputs = _tokenize(proc, image, question, order).to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])): the last hidden state is
    # already final-normed, so re-projecting norms twice (#382/#388)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    return LETTERS[int(out.logits[0, -1][letter_ids].argmax())]


def _ci(values):
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)]}


def main():
    d = load_omnimedvqa_cache()
    lane = [str(c) for c in d["case_ids"]]
    gt = {cid: str(g).strip().upper() for cid, g in zip(lane, d["gt_con"])}

    O.build_manifest(RAW, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}
    missing = [c for c in lane if c not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} lane cases missing from rebuilt pairs; first: {missing[0]}")

    model, proc = _load()
    lids = _letter_ids(proc)

    # the arm is a silent no-op if the chat template serializes both orders identically
    probe_pair = by_id[lane[0]]
    probe = Image.open(probe_pair.concordant_image_id).convert("RGB")
    ids = {o: _tokenize(proc, probe, probe_pair.report, o)["input_ids"] for o in ORDERS}
    if torch.equal(ids[ORDERS[0]], ids[ORDERS[1]]):
        raise ValueError("chat template renders both content orders identically")

    rows = []
    for i, cid in enumerate(lane):
        p = by_id[cid]
        con = Image.open(p.concordant_image_id).convert("RGB")
        dis = Image.open(p.discordant_image_id).convert("RGB")
        row = {"case_id": cid, "gt": gt[cid]}
        for order in ORDERS:
            row[order] = {
                "concordant": _predict(model, proc, p.report, con, lids, order),
                "discordant": _predict(model, proc, p.report, dis, lids, order),
            }
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(lane)} done", flush=True)

    per_order, ignoring = {}, {}
    for order in ORDERS:
        acc = [r[order]["concordant"] == r["gt"] for r in rows]
        ign = np.array([r[order]["concordant"] == r[order]["discordant"] for r in rows], float)
        ignoring[order] = ign
        per_order[order] = {"accuracy": _ci(acc), "image_ignoring_rate": _ci(ign),
                            "flip_rate": _ci(1.0 - ign)}

    change = [r[ORDERS[0]]["concordant"] != r[ORDERS[1]]["concordant"] for r in rows]
    alt = ORDERS[1]
    dlt = paired_bootstrap_diff_ci(ignoring[alt], ignoring[BASELINE], seed=0)
    moved = f"{ignoring[BASELINE].mean():.3f} ({BASELINE}) -> {ignoring[alt].mean():.3f} ({alt})"
    if dlt.low <= 0 <= dlt.high:
        verdict = (f"order-invariant: image-ignoring {moved}, difference CI spans 0 -- the "
                   f"lane's image-ignoring is not a rendering artifact")
    elif dlt.point < 0:
        verdict = (f"order-sensitive: image-ignoring falls {abs(dlt.point):.3f}, {moved} -- the "
                   f"lane's {BASELINE} rendering inflates its own ignoring rate, so the number "
                   f"is at least partly a rendering artifact")
    else:
        verdict = (f"order-sensitive: image-ignoring rises {dlt.point:.3f}, {moved} -- order is "
                   f"load-bearing, but the lane already uses the LESS ignoring-prone order, so "
                   f"its image-ignoring is not explained away as a rendering artifact")

    out = {"model": MODEL, "revision": REV, "n": len(rows), "chance": CHANCE,
           "source_cache": d.source_readouts, "orders": list(ORDERS),
           "baseline_order": BASELINE, "per_order": per_order,
           "answer_change_rate_between_orders": _ci(change),
           f"image_ignoring_delta_{alt}_minus_{BASELINE}": {
               "point": round(dlt.point, 4), "ci95": [round(dlt.low, 4), round(dlt.high, 4)]},
           "verdict": verdict}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
