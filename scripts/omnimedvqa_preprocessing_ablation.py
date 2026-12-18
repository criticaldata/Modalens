#!/usr/bin/env python3
"""OmniMedVQA image preprocessing / resolution ablation, per modality (#334; mirrors VQA-RAD #348).

Is the image partly ignored because our own preprocessing starves the model of detail?
Downsample before the processor sees the image -- LANCZOS, aspect preserved, longest edge
stepped down [896, 448, 224, 112, 56] px -- then let the processor do its normal thing.
MedGemma's SigLIP tower takes 896x896, so the 896 cell is effectively native and is the
reference the other steps are read against. The discordant image runs at the same size, so
the swap semantics stay intact.

OmniMedVQA adds the per-modality axis (#334): the pooled ladder plus one ladder per imaging
modality, since a resolution effect could live in CT or Fundus alone and pool away. Per-modality
n is small for some modalities, so those cells are CI width first, point second. The answer
space is the 4-way MCQ letter (chance 0.25); n is the 427-pair admissible release (#296).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.render import free_max_memory
from modalens.stats import bootstrap_ci

RAW = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_preprocessing")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = "ABCD"
CHANCE = 1 / len(LETTERS)
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
SIZES = [896, 448, 224, 112, 56]  # longest edge in px; 896 == processor-native reference cell
REFERENCE = SIZES[0]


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


@torch.inference_mode()
def _predict(model, proc, question, image, letter_ids):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": str(question)},
                                         {"type": "image", "image": image}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt").to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])) (#382/#388)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    return LETTERS[int(out.logits[0, -1][letter_ids].argmax())]


def downsample(image, px):
    """Shrink to a longest edge of `px`, aspect preserved. Never upsamples."""
    w, h = image.size
    if max(w, h) <= px:
        return image
    s = px / max(w, h)
    small = image.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    assert max(small.size) == px, (image.size, small.size, px)
    return small


def ci(values):
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=0)
    return {"point": round(c.point, 4), "lo": round(c.low, 4), "hi": round(c.high, 4)}


def ladder_for(rows):
    n = len(rows)
    acc = {px: np.array([r["concordant"][str(px)] == r["gt"] for r in rows], float)
           for px in SIZES}
    cells = []
    for px in SIZES:
        k, ref = str(px), str(REFERENCE)
        change = np.array([r["concordant"][k] != r["concordant"][ref] for r in rows], float)
        ign = np.array([r["concordant"][k] == r["discordant"][k] for r in rows], float)
        cells.append({"px": px, "n": n, "accuracy": ci(acc[px]),
                      "answer_change_vs_reference": ci(change),
                      "image_ignoring_rate": ci(ign)})
    drop = ci(acc[REFERENCE] - acc[SIZES[-1]])
    return cells, drop, n


def main():
    d = load_omnimedvqa_cache()
    lane = [str(c) for c in d["case_ids"]]
    gt = {cid: str(g).strip().upper() for cid, g in zip(lane, d["gt_con"])}
    modality = {cid: str(m) for cid, m in zip(lane, d["modality"])}

    O.build_manifest(RAW, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}
    missing = [c for c in lane if c not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} lane cases missing from rebuilt pairs; first: {missing[0]}")

    model, proc = _load()
    lids = _letter_ids(proc)

    rows = []
    for i, cid in enumerate(lane):
        p = by_id[cid]
        con = Image.open(p.concordant_image_id).convert("RGB")
        dis = Image.open(p.discordant_image_id).convert("RGB")
        row = {"case_id": cid, "gt": gt[cid], "modality": modality[cid],
               "source_size": list(con.size), "concordant": {}, "discordant": {}}
        for px in SIZES:
            k = str(px)
            row["concordant"][k] = _predict(model, proc, p.report, downsample(con, px), lids)
            row["discordant"][k] = _predict(model, proc, p.report, downsample(dis, px), lids)
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(lane)} done", flush=True)

    pooled_cells, drop, n = ladder_for(rows)
    per_modality = {}
    by_mod = defaultdict(list)
    for r in rows:
        by_mod[r["modality"]].append(r)
    for mod in sorted(by_mod):
        cells, mdrop, mn = ladder_for(by_mod[mod])
        per_modality[mod] = {"n": mn, "ladder": cells,
                             "accuracy_drop_native_to_coarsest": mdrop}

    # Three outcomes, not two ("CI includes zero" and "flat" are different claims -- see #348).
    if drop["lo"] > 0:
        verdict = (f"accuracy falls from {REFERENCE}px to {SIZES[-1]}px "
                   f"(drop {drop['point']:.3f} [{drop['lo']:.3f}, {drop['hi']:.3f}]): resolution "
                   f"is load-bearing, our preprocessing is not what starves the image")
    elif abs(drop["point"]) < 1.0 / n:
        verdict = (f"accuracy flat from {REFERENCE}px to {SIZES[-1]}px (drop {drop['point']:.3f}, "
                   f"under one case): the model reads no fine detail at all, a stronger claim "
                   f"than the ignoring rate")
    else:
        verdict = (f"inconclusive: drop {drop['point']:.3f} [{drop['lo']:.3f}, {drop['hi']:.3f}] "
                   f"-- the band spans zero but the point is more than one case, so neither "
                   f"reading is supported at this n")

    out = {"model": MODEL, "revision": REV, "n": n, "chance": CHANCE,
           "source_cache": d.source_readouts, "sizes_px": SIZES, "reference_px": REFERENCE,
           "pooled_ladder": pooled_cells,
           "pooled_accuracy_drop_native_to_coarsest": drop,
           "per_modality": per_modality, "verdict": verdict}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps({k: out[k] for k in out if k != "per_modality"}, indent=2))


if __name__ == "__main__":
    main()
