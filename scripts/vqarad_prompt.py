#!/usr/bin/env python3
"""VQA-RAD prompt-template robustness (#250; mirrors OmniMedVQA #188).

Is the grounding a prompt artifact? Re-run the concordant/discordant yes/no readout across
paraphrased question templates and report the image-ignoring (= no-flip) rate spread. Small
spread → robust. VQA-RAD is grounded, so we're checking the flip rate is stable, not the
text-dominance.
"""
import dataclasses
import json
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import MedGemmaLogitLens
from modalens.schema import Condition

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_prompt")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]

TEMPLATES = {
    "v0_bare": "{q}",
    "v1_qa": "Question: {q}\nAnswer yes or no.",
    "v2_image": "Based on the image, {q}",
    "v3_suffix": "{q} Answer with a single word: yes or no.",
}


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    lens = MedGemmaLogitLens.load(LABELS, model_name="google/medgemma-27b-it",
                                  revision=REV, device_map="cuda:0")
    gt = {p.case_id: (0 if str(raw[qid(p.case_id)]["answer"]).strip().lower() == "yes" else 1) for p in pairs}

    per_template = {}
    for name, tmpl in TEMPLATES.items():
        ign, corr = [], []
        for p in pairs:
            mp = dataclasses.replace(p, report=tmpl.format(q=p.report))
            lc, _ = lens(mp, Condition.CONCORDANT)
            ld, _ = lens(mp, Condition.DISCORDANT)
            cpred, dpred = int(lc[-1].argmax()), int(ld[-1].argmax())
            ign.append(cpred == dpred)             # image-ignoring = swap didn't change the answer
            corr.append(cpred == gt[p.case_id])
        per_template[name] = {"image_ignoring_rate": round(float(np.mean(ign)), 4),
                              "flip_rate": round(float(1 - np.mean(ign)), 4),
                              "concordant_accuracy": round(float(np.mean(corr)), 4)}

    rates = [v["image_ignoring_rate"] for v in per_template.values()]
    out = {"model": "google/medgemma-27b-it", "revision": REV, "n_pairs": len(pairs),
           "per_template": per_template,
           "image_ignoring_spread": round(float(max(rates) - min(rates)), 4),
           "verdict": "robust" if (max(rates) - min(rates)) < 0.15 else "prompt-sensitive"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
