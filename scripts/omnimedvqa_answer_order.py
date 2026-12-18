#!/usr/bin/env python3
"""OmniMedVQA answer-order / option-position sensitivity (#332; the MCQ analogue of EXP-M42 #97).

The lane's 4-way MCQ letters are assigned by option-list position, so a position-biased model
(the concordant top-letter share is 0.82 on B) could owe part of its accuracy and its ignoring
rate to where answers happen to sit. Rotate every case's option list through all cyclic
positions, re-ask con and dis at each rotation, and map predicted letters back to option
CONTENT so rotations are comparable. Reported per rotation: content-level accuracy and
image-ignoring; across rotations: the min-max band (the EXP-M42 convention -- a band, not a
test), the fraction of cases whose predicted content survives every rotation, and the
predicted-position distribution pooled over rotations (a position-blind model is uniform).

n is the 427-pair admissible release (#296). Cases carry 2-4 options; rotations and letters
run over each case's own option count, and chance is per-case 1/k (pooled chance is reported).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa import OPTION_KEYS, item_to_case, normalize_option, render_options
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.render import free_max_memory
from modalens.stats import bootstrap_ci

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_answer_order")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = "ABCD"
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")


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


def scan_raw():
    """case_id -> question/options/answer, via the shipped adapter's own rules (as in #293)."""
    meta = {}
    for fp in sorted((ROOT / "QA_information").glob("*/*.json")):
        for item in json.loads(fp.read_text()):
            case = item_to_case(item)
            if case is None:
                continue
            meta[case.case_id] = {
                "question": str(item["question"]),
                "options": sorted(str(item[k]).strip() for k in OPTION_KEYS
                                  if item.get(k) not in (None, "")),
                "answer": case.answer,
            }
    return meta


@torch.inference_mode()
def _predict(model, proc, question, image, letter_ids):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": str(question)},
                                         {"type": "image", "image": image}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt").to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])) (#382/#388)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    return out.logits[0, -1][letter_ids]


def _ci(values):
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)]}


def main():
    d = load_omnimedvqa_cache()
    lane = [str(c) for c in d["case_ids"]]
    meta = scan_raw()
    missing = [c for c in lane if c not in meta]
    if missing:
        raise ValueError(f"{len(missing)} lane cases missing from the raw release")

    O.build_manifest(ROOT, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}

    model, proc = _load()
    all_lids = _letter_ids(proc)

    max_k = max(len(meta[c]["options"]) for c in lane)
    rows = []
    for i, cid in enumerate(lane):
        m, p = meta[cid], by_id[cid]
        opts = m["options"]
        k = len(opts)
        lids = all_lids[:k]
        gt_text = normalize_option(opts[LETTERS.index(m["answer"])])
        con = Image.open(p.concordant_image_id).convert("RGB")
        dis = Image.open(p.discordant_image_id).convert("RGB")
        # the arm is a silent no-op if rotation does not change the rendered block
        if k > 1 and render_options(m["question"], opts) == render_options(m["question"], opts[1:] + opts[:1]):
            raise ValueError(f"rotation left the rendered block unchanged for {cid}")
        row = {"case_id": cid, "k": k, "gt_text": gt_text, "rotations": []}
        for r in range(k):
            rotated = opts[r:] + opts[:r]
            q = render_options(m["question"], rotated)
            pos_con = int(_predict(model, proc, q, con, lids).argmax())
            pos_dis = int(_predict(model, proc, q, dis, lids).argmax())
            row["rotations"].append({
                "rotation": r,
                "con_position": pos_con, "con_text": normalize_option(rotated[pos_con]),
                "dis_position": pos_dis, "dis_text": normalize_option(rotated[pos_dis]),
            })
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(lane)} done", flush=True)

    # per-rotation-index cells only pool cases that have that rotation (k varies)
    per_rotation = []
    for r in range(max_k):
        sub = [row for row in rows if r < row["k"]]
        acc = [row["rotations"][r]["con_text"] == row["gt_text"] for row in sub]
        ign = [row["rotations"][r]["con_text"] == row["rotations"][r]["dis_text"] for row in sub]
        per_rotation.append({"rotation": r, "n": len(sub), "accuracy": _ci(acc),
                             "image_ignoring_rate": _ci(ign)})

    acc_band = [c["accuracy"]["point"] for c in per_rotation]
    ign_band = [c["image_ignoring_rate"]["point"] for c in per_rotation]
    stable = [len({rot["con_text"] for rot in row["rotations"]}) == 1 for row in rows]
    positions = Counter(rot["con_position"] for row in rows for rot in row["rotations"])
    total = sum(positions.values())
    chance_pooled = float(np.mean([1.0 / row["k"] for row in rows]))

    out = {"model": MODEL, "revision": REV, "n": len(rows),
           "source_cache": d.source_readouts, "chance_pooled": round(chance_pooled, 4),
           "option_counts": dict(Counter(row["k"] for row in rows)),
           "per_rotation": per_rotation,
           "accuracy_band": {"min": min(acc_band), "max": max(acc_band),
                             "spread": round(max(acc_band) - min(acc_band), 4)},
           "image_ignoring_band": {"min": min(ign_band), "max": max(ign_band),
                                   "spread": round(max(ign_band) - min(ign_band), 4)},
           "content_stable_across_all_rotations": _ci(stable),
           "predicted_position_share": {str(pos): round(c / total, 4)
                                        for pos, c in sorted(positions.items())}}
    out["verdict"] = (
        f"accuracy band {out['accuracy_band']['min']:.3f}-{out['accuracy_band']['max']:.3f} "
        f"(spread {out['accuracy_band']['spread']:.3f}), image-ignoring band "
        f"{out['image_ignoring_band']['min']:.3f}-{out['image_ignoring_band']['max']:.3f}, and the "
        f"predicted content survives every rotation on "
        f"{out['content_stable_across_all_rotations']['point']:.1%} of cases. Position shares "
        f"{out['predicted_position_share']} against a position-blind uniform; the lane's baseline "
        f"(rotation 0) sits inside the band, so read the band width, not any single cell, as the "
        f"option-position sensitivity."
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
