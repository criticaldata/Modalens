#!/usr/bin/env python3
"""Rater-free validation of the automatic image-ignoring label on VQA-RAD (#259 / #280 review).

The rating sheet's agreement pass was parked on a human. MIMIC hit the same wall on #104 and used
labels already on disk instead; VQA-RAD has an equivalent free signal, in its own answer key.

**The proxy rater.** Take every closed yes/no question that VQA-RAD asks about more than one image.
If the recorded answers differ across those images, the image is *provably* needed to answer the
question -- no judgement involved, the dataset says so. If every image carries the same answer, the
question is answerable without looking. That is exactly the construct the human rater was being
asked for ("would swapping the image change the answer"), derived from the dataset rather than from
a person. It reproduces the lane's own count: 32 image-decisive questions (#268).

**The 2x2.** For each row the model answers its own image and one other image of the same question,
and the automatic label is the usual one: answer unchanged under the swap = image-ignoring. The
swap partner is drawn from the same question, so the two strata differ in what a grounded model
*should* do -- on a decisive question the partner's answer differs, so a grounded model must change
its answer; on a non-decisive one it must not. A perfectly grounded model therefore scores kappa 1
and a pure text-prior model scores 0, which is what makes this a validation rather than a
restatement.

Rows within a question are not independent (one question can appear on 16 images), so the kappa CI
is a cluster bootstrap over QUESTIONS, not rows.

Note this deliberately runs on a wider pool than the 52-case cached lane: the counterfactual filter
that builds that pool keeps only image-decisive questions, so the proxy label is constant there and
kappa is undefined by construction. The non-decisive half has to be re-run to exist at all.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.datasets import vqarad as V
from modalens.render import messages_for
from modalens.stats import bootstrap_ci, cohens_kappa

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
IMAGES = Path("/data/DATASETS/VQA-RAD/VQA_RAD Image Folder")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_proxy_rater")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
SEED = 0
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = whole pool


def _free_max_memory(headroom=0.85):
    """Per-GPU caps from ACTUAL free memory (the #346 lesson).

    device_map="auto" sizes from each card's TOTAL memory, so on this shared box it packs the
    27B onto the first GPUs and collides with whoever is already resident -- and right now
    GPU0 has ~3GB free out of 80. Sizing from mem_get_info spreads it over what is actually
    available instead.
    """
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=_free_max_memory())
    model.eval()
    return model, proc


def _answer_ids(proc):
    ids = []
    for a in LABELS:
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


@torch.inference_mode()
def _predict(model, proc, question, image, answer_ids):
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])): the last hidden state is already
    # final-normed, so re-projecting norms twice and misreads ~35% of near-tie answers (#382)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    return LABELS[int(out.logits[0, -1][answer_ids].argmax())]


def build_pool():
    """Rows of (question, own image, swap image, proxy label), from the raw answer key alone."""
    by_q = defaultdict(list)
    for r in json.loads(RAW.read_text()):
        if str(r.get("answer_type", "")).strip().upper() != "CLOSED":
            continue
        answer = str(r["answer"]).strip().lower()
        if answer not in LABELS:
            continue
        by_q[V._normalize_question(r["question"])].append(
            {"qid": str(r["qid"]), "image": str(r["image_name"]),
             "answer": answer, "question": str(r["question"]).strip()})

    rng = np.random.default_rng(SEED)
    rows = []
    for q, entries in sorted(by_q.items()):
        by_image = {}
        for e in entries:  # one row per image; a question asked twice of one image adds nothing
            by_image.setdefault(e["image"], e)
        entries = list(by_image.values())
        if len(entries) < 2:
            continue
        decisive = len({e["answer"] for e in entries}) > 1
        for e in entries:
            if decisive:
                # the lane's counterfactual filter: partner must carry the opposite answer
                pool = [o for o in entries if o["answer"] != e["answer"]]
            else:
                pool = [o for o in entries if o["image"] != e["image"]]
            partner = pool[int(rng.integers(len(pool)))]
            rows.append({"qid": e["qid"], "question": e["question"], "norm_question": q,
                         "image": e["image"], "swap_image": partner["image"],
                         "gt": e["answer"], "swap_gt": partner["answer"],
                         # the proxy rater's judgement: True = image not needed = "image-ignoring"
                         "proxy_image_ignoring": not decisive})
    return rows


def main():
    rows = build_pool()
    if LIMIT:
        rows = rows[:LIMIT]

    model, proc = _load(MODEL)
    aids = _answer_ids(proc)
    cache = {}

    def answer(image_name, question):
        k = (image_name, question)
        if k not in cache:
            with Image.open(IMAGES / image_name) as im:
                cache[k] = _predict(model, proc, question, im.convert("RGB"), aids)
        return cache[k]

    for i, r in enumerate(rows):
        r["model_answer"] = answer(r["image"], r["question"])
        r["swap_answer"] = answer(r["swap_image"], r["question"])
        r["auto_image_ignoring"] = r["model_answer"] == r["swap_answer"]
        r["correct"] = r["model_answer"] == r["gt"]
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)} rows", flush=True)

    proxy = np.array([r["proxy_image_ignoring"] for r in rows])
    auto = np.array([r["auto_image_ignoring"] for r in rows])
    kappa = cohens_kappa(proxy, auto)

    # rows sharing a question are not independent -- resample questions, not rows
    groups = sorted({r["norm_question"] for r in rows})
    index = {g: np.array([i for i, r in enumerate(rows) if r["norm_question"] == g])
             for g in groups}

    def kappa_of(sample):
        idx = np.concatenate([index[groups[int(g)]] for g in sample])
        k = cohens_kappa(proxy[idx], auto[idx])
        return float("nan") if k is None else k

    ci = bootstrap_ci(np.arange(len(groups), dtype=float), statistic=kappa_of, n_boot=2000,
                      seed=SEED)

    def cell(p, a):
        return int(np.sum((proxy == p) & (auto == a)))

    strata = {}
    for name, mask in (("image_decisive", ~proxy), ("image_non_decisive", proxy)):
        sub = [r for r, m in zip(rows, mask) if m]
        strata[name] = {
            "n_rows": len(sub),
            "n_questions": len({r["norm_question"] for r in sub}),
            "accuracy_on_own_image": round(float(np.mean([r["correct"] for r in sub])), 4),
            "auto_image_ignoring_rate": round(
                float(np.mean([r["auto_image_ignoring"] for r in sub])), 4),
        }

    agree = float((proxy == auto).mean())
    out = {
        "model": MODEL, "revision": REV, "seed": SEED,
        "n_rows": len(rows), "n_questions": len(groups),
        "proxy_rater": "VQA-RAD's own answer key: a closed yes/no question asked of several images "
                       "is image-decisive iff the recorded answers differ across those images",
        "auto_label": "model answer unchanged when the image is swapped for another image of the "
                      "same question = image-ignoring",
        "raw_agreement": round(agree, 4),
        "cohens_kappa": None if kappa is None else round(kappa, 4),
        "cohens_kappa_ci95_question_clustered": [round(ci.low, 4), round(ci.high, 4)],
        "contingency": {
            "proxy_ignoring_auto_ignoring": cell(True, True),
            "proxy_ignoring_auto_grounded": cell(True, False),
            "proxy_grounded_auto_ignoring": cell(False, True),
            "proxy_grounded_auto_grounded": cell(False, False),
        },
        "by_stratum": strata,
        "measures": "construct alignment between the automatic image-swap label and a dataset-"
                    "derived judgement of whether the image is needed. On decisive questions the "
                    "swap partner carries the opposite answer, so a grounded model must change its "
                    "answer; on non-decisive questions the partner carries the same answer, so it "
                    "must not. Kappa 1 = perfectly grounded, 0 = no better than chance alignment.",
    }
    if kappa is None:
        out["cohens_kappa_undefined_because"] = (
            "one side used a single class for every row, so chance agreement is 1.0 and kappa is "
            "0/0. Raw agreement alone cannot be read as agreement here.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
