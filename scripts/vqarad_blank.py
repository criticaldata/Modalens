#!/usr/bin/env python3
"""VQA-RAD blank-image ablation (#256; mirrors OmniMedVQA #194 / MIMIC #82).

With a blank grey image, how often does MedGemma-27B repeat its real-image answer, and how much
accuracy does the image actually add? On a grounded dataset like VQA-RAD we expect the image to
matter a lot (unlike the ~88% blank-matches-real text-dominance floor on OmniMedVQA).
"""
import json
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import MedGemmaLogitLens
from modalens.schema import Condition

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_blank")

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    cases = load_cases("outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(cases, seed=0)
    lens = MedGemmaLogitLens.load(LABELS, model_name="google/medgemma-27b-it",
                                  revision=REV, device_map="cuda:0")
    rows = []
    for p in pairs:
        lc, _ = lens(p, Condition.CONCORDANT)
        lb, _ = lens(p, Condition.BLANK_IMAGE)
        real = LABELS[int(lc[-1].argmax())]
        blank = LABELS[int(lb[-1].argmax())]
        gt = str(raw[qid(p.case_id)]["answer"]).strip().lower()
        rows.append({"case_id": p.case_id, "real": real, "blank": blank, "gt": gt})
    n = len(rows)
    match = np.mean([r["real"] == r["blank"] for r in rows])
    real_acc = np.mean([r["real"] == r["gt"] for r in rows])
    blank_acc = np.mean([r["blank"] == r["gt"] for r in rows])
    out = {"model": "google/medgemma-27b-it", "revision": REV, "n": n,
           "blank_matches_real_rate": round(float(match), 4),
           "real_accuracy": round(float(real_acc), 4),
           "blank_accuracy": round(float(blank_acc), 4),
           "image_adds_accuracy_points": round(float(real_acc - blank_acc), 4)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
