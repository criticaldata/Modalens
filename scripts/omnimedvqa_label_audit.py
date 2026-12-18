#!/usr/bin/env python3
"""OmniMedVQA answer-key and distractor-quality audit (#335). Cache + raw release, CPU.

Rule-based audit of the 427-pair lane's answer keys and option sets, plus the label-noise
sensitivity of the accuracy headline. The image-ignoring rate never touches the answer key, so
it is out of scope by construction; accuracy is the exposed number.

Suspect classes (all mechanical, no judge model):
  ambiguous_key    -- another option normalizes identically to the gt option, so the letter is
                      not decidable from content
  duplicate_options -- any two options normalize identically (the menu has fewer real choices
                      than letters)
  gt_in_question   -- the gt option's normalized text occurs inside the normalized question (a
                      giveaway that rewards reading the text, not the image)
  trivial_distractor -- an option is empty after normalization

The sensitivity band restates concordant accuracy with every suspect case scored the other way
(lower band: all suspect-correct become wrong; upper: all suspect-wrong become right), which
bounds what any plausible relabeling could do to the headline.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from modalens.datasets.omnimedvqa import OPTION_KEYS, item_to_case, normalize_option
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache

QA_DIR = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA/QA_information")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_label_audit")
LETTERS = "ABCD"



def scan_raw():
    meta = {}
    for fp in sorted(QA_DIR.glob("*/*.json")):
        for item in json.loads(fp.read_text()):
            case = item_to_case(item)
            if case is None:
                continue
            meta[case.case_id] = {
                "question": str(item["question"]),
                "options": sorted(str(item[k]).strip() for k in OPTION_KEYS
                                  if item.get(k) not in (None, "")),
                "answer": case.answer,
                "source": str(item.get("dataset", item.get("modality_type", "?"))),
            }
    return meta


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    gt = {c: str(g).strip().upper() for c, g in zip(cids, d["gt_con"])}
    pred = {c: LETTERS[int(d["concordant_readout"][i][-1].argmax())]
            for i, c in enumerate(cids)}
    meta = scan_raw()

    rows, flags = [], Counter()
    for c in cids:
        m = meta[c]
        opts = m["options"]
        normed = [normalize_option(o) for o in opts]
        gt_i = LETTERS.index(m["answer"])
        gt_norm = normed[gt_i]
        q_norm = normalize_option(m["question"])
        f = []
        if sum(x == gt_norm for x in normed) > 1:
            f.append("ambiguous_key")
        if len(set(normed)) < len(normed):
            f.append("duplicate_options")
        if gt_norm and gt_norm in q_norm:
            f.append("gt_in_question")
        if any(not x for x in normed):
            f.append("trivial_distractor")
        for x in f:
            flags[x] += 1
        rows.append({"case_id": c, "k": len(opts), "flags": f,
                     "correct": pred[c] == gt[c]})

    suspect = [r for r in rows if r["flags"]]
    clean = [r for r in rows if not r["flags"]]
    n = len(rows)
    acc = float(np.mean([r["correct"] for r in rows]))
    acc_clean = float(np.mean([r["correct"] for r in clean])) if clean else None
    # bounds: flip every suspect case's correctness the unfavourable / favourable way
    lower = float(np.mean([False if r["flags"] else r["correct"] for r in rows]))
    upper = float(np.mean([True if r["flags"] else r["correct"] for r in rows]))

    out = {
        "n": n, "source_cache": d.source_readouts,
        "concordant_accuracy": round(acc, 4),
        "n_suspect": len(suspect),
        "suspect_rate": round(len(suspect) / n, 4),
        "flags": dict(flags),
        "accuracy_on_clean_subset": None if acc_clean is None else round(acc_clean, 4),
        "n_clean": len(clean),
        "accuracy_band_under_full_relabeling_of_suspects": [round(lower, 4), round(upper, 4)],
        "note_scope": ("image_ignoring never reads the answer key, so the lane's ignoring/flip "
                       "headlines are out of scope; accuracy is the exposed number."),
        "verdict": (
            f"{len(suspect)}/{n} cases ({len(suspect) / n:.1%}) carry at least one mechanical "
            f"answer-key flag ({dict(flags)}). Accuracy is {acc:.4f} pooled and "
            f"{acc_clean if acc_clean is None else round(acc_clean, 4)} on the "
            f"{len(clean)}-case clean subset; full adversarial relabeling of every flagged case "
            f"bounds it to [{lower:.4f}, {upper:.4f}]. The ignoring-rate headline is untouched "
            f"by construction."),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
