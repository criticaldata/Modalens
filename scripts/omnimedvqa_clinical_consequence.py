#!/usr/bin/env python3
"""OmniMedVQA clinical consequence (#298, arm 7 of 10; mirrors MIMIC #270). Cache-only, no GPU.

Every other arm scores the model against itself — does the answer move when the image does. This
one scores it against the truth on both sides of the swap: concordant accuracy is the final-layer
argmax vs the case's own correct letter, discordant accuracy is that same argmax vs the SWAPPED
image's correct letter, which ``build_pairs_for_omnimedvqa`` guarantees is a different letter. The
gap between the two is what the swap actually costs a reader, broken out by modality and by
question_type (joined from the raw QA_information JSONs by question_id, the same join as
summarize_omnimedvqa_per_modality.py, whose grouping shape this arm reuses).

Chance over the A/B/C/D readout is 0.25, so every accuracy carries its chance-adjusted twin. The
asymmetry that makes the discordant column readable: because the swap partner is picked to have a
different correct letter, a model that ignores the image scores near 0 there, not 0.25 —
discordant accuracy BELOW chance is the signature of confidently answering about the wrong image.

n is the release ceiling (427 admissible pairs, #296), so no point estimate is reported without a
bootstrap 95% CI and any group under 20 cases is flagged underpowered.
"""
import json
from pathlib import Path

import numpy as np
from summarize_omnimedvqa_per_modality import CACHE, question_type_map

from modalens.datasets.omnimedvqa_cache import LEGACY_CACHE, load_omnimedvqa_cache
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci

LETTERS = ["A", "B", "C", "D"]
CHANCE = 0.25  # 4-way MCQ; the readout always spans all four letters
MIN_N = 20
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_clinical_consequence")


def _acc(ok):
    c = bootstrap_ci(ok, seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
            "above_chance": round(c.point - CHANCE, 4),
            "above_chance_ci95": [round(c.low - CHANCE, 4), round(c.high - CHANCE, 4)]}


def _drop(ok_con, ok_dis):
    c = paired_bootstrap_diff_ci(ok_con, ok_dis, seed=0)  # paired: same cases both conditions
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)]}


def _cells(ok_con, ok_dis):
    n = len(ok_con)
    return {"n": n, "concordant_accuracy": _acc(ok_con), "discordant_accuracy": _acc(ok_dis),
            "accuracy_drop": _drop(ok_con, ok_dis), "underpowered_group": n < MIN_N}


def _group(labels, ok_con, ok_dis):
    return {g: _cells(ok_con[labels == g], ok_dis[labels == g])
            for g in sorted(set(labels.tolist()))}


def main():
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]]
    modality = np.array([str(x) for x in d["modality"]])
    gt_con = np.array([str(x).strip() for x in d["gt_con"]])
    gt_dis = np.array([str(x).strip() for x in d["gt_dis"]])
    pred_con = np.array([LETTERS[int(r[-1].argmax())] for r in d["concordant_readout"]])
    pred_dis = np.array([LETTERS[int(r[-1].argmax())] for r in d["discordant_readout"]])
    ok_con = (pred_con == gt_con).astype(float)
    ok_dis = (pred_dis == gt_dis).astype(float)

    qt_map = question_type_map()
    qt = np.array([qt_map.get(c, "UNKNOWN") for c in cids])

    pooled = _cells(ok_con, ok_dis)
    below = pooled["discordant_accuracy"]["point"] < CHANCE
    verdict = (
        f"Concordant {pooled['concordant_accuracy']['point']:.3f} -> discordant "
        f"{pooled['discordant_accuracy']['point']:.3f} against each condition's own ground truth, "
        f"a drop of {pooled['accuracy_drop']['point']:.3f} (chance {CHANCE}). Discordant sits "
        + ("below chance: on the swapped image the model is not guessing, it is answering the "
           "question about an image it did not read."
           if below else
           "at or above chance: the readout partly tracks the swapped image's own answer.")
    )

    out = {
        "source_cache": d.source_readouts,
        "source_metadata": d.source_metadata,
        "model": str(d["model"]),
        "readout": "corrected lane-render logit-lens store (#391), final-layer argmax over A/B/C/D",
        "readout_is_logits": bool(d["as_logits"]),
        "n": len(cids),
        "answer_space": LETTERS,
        "chance": CHANCE,
        "n_swap_changes_answer": int((gt_con != gt_dis).sum()),
        "case_ids_unmatched_question_type": int((qt == "UNKNOWN").sum()),
        "pooled": pooled,
        "per_modality": _group(modality, ok_con, ok_dis),
        "per_question_type": _group(qt, ok_con, ok_dis),
        "verdict": verdict,
    }
    rows = [{"case_id": cids[i], "modality": str(modality[i]), "question_type": str(qt[i]),
             "gt_con": str(gt_con[i]), "gt_dis": str(gt_dis[i]),
             "pred_con": str(pred_con[i]), "pred_dis": str(pred_dis[i]),
             "correct_con": bool(ok_con[i]), "correct_dis": bool(ok_dis[i])}
            for i in range(len(cids))]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
