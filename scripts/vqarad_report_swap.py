#!/usr/bin/env python3
"""VQA-RAD report-swap symmetry (#265; text-side arm of the control matrix #277).

The concordant-vs-discordant image flip (question held, image swapped) is the image-side
number. This is its text-side analogue: VQA-RAD has no report, so we swap the QUESTION and
hold the image. Each case keeps its concordant image but is re-asked a DIFFERENT case's
question via a deterministic roll-by-1 derangement over the case_id-sorted cases (every case
gets another's question, none its own), then re-predicted. answer_change_rate is the fraction
of cases whose label moves vs its own concordant prediction, reported next to the image-swap
flip rate on the same cases: a text perturbation that moves answers comparably is the symmetry
result; if question-swap barely moves them, the model is image-anchored.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from vqarad_steering import _answer_ids, _load, _predict

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs

MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ("yes", "no")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_report_swap")


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    order = sorted(pairs, key=lambda p: p.case_id)
    swapped_from = order[-1:] + order[:-1]  # roll by 1: case i gets case i-1's question

    model, proc, inner, norm, head = _load(MODEL)
    aids = _answer_ids(proc)

    preds, rows = [], []
    for p, src in zip(order, swapped_from):
        img = Image.open(p.concordant_image_id).convert("RGB")
        base = _predict(model, proc, inner, norm, head, p.report, img, aids)
        swap = _predict(model, proc, inner, norm, head, src.report, img, aids)
        disc = _predict(model, proc, inner, norm, head, p.report,
                        Image.open(p.discordant_image_id).convert("RGB"), aids)
        preds.append((base, swap, disc))
        rows.append({"case_id": p.case_id, "baseline_pred": LABELS[base],
                     "swapped_pred": LABELS[swap], "swapped_question_from": src.case_id})

    base, swap, disc = (np.array(x) for x in zip(*preds))
    out = {"model": MODEL, "revision": REV, "n": len(base),
           "answer_change_rate": round(float((base != swap).mean()), 4),
           "image_swap_flip_rate": round(float((base != disc).mean()), 4),
           "baseline_yes_fraction": round(float((base == 0).mean()), 4),
           "finding": "question-swap answer_change_rate vs image-swap flip_rate on the same "
                      "cases; a text perturbation moving answers comparably is the symmetry "
                      "result, a near-zero change means the model is image-anchored."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
