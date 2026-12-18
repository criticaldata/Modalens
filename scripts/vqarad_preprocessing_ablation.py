#!/usr/bin/env python3
"""VQA-RAD image preprocessing / resolution ablation (#348; mirrors MIMIC EXP-M45 #100).

Is the image partly ignored because our own preprocessing starves the model of detail? Downsample
the image before the processor sees it -- LANCZOS, aspect preserved, longest edge stepped down
[896, 448, 224, 112, 56] px -- and then let the processor do its normal thing. MedGemma's SigLIP
tower takes 896x896, so the 896 cell is effectively native (a no-op for nearly every VQA-RAD image)
and is the reference the other steps are read against.

Per size: accuracy vs ground truth, answer-change rate vs the 896 reference, and the image-ignoring
rate -- the discordant image is run at the same size too, so the swap semantics stay intact. Flat
accuracy down to 56px is the stronger statement: it says the model reads no fine detail at all,
which the ignoring rate on its own cannot. Every rate carries a bootstrap 95% CI; n is capped at 52
(#268) so the CI width, not the point estimate, is the claim.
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
from modalens.render import messages_for
from modalens.stats import bootstrap_ci

RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_preprocessing")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
SIZES = [896, 448, 224, 112, 56]  # longest edge in px; 896 == processor-native reference cell
REFERENCE = SIZES[0]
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


@torch.inference_mode()
def _predict(model, proc, question, image, answer_ids):
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])): the last hidden state is already
    # final-normed, so re-projecting norms twice and misreads ~35% of near-tie answers (#382)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    return int(out.logits[0, -1][answer_ids].argmax())  # 0=yes, 1=no


def downsample(image, px):
    """Shrink to a longest edge of `px`, aspect preserved. Never upsamples -- a source smaller than
    the step already carries less detail than the step asks for."""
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


def main():
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    if LIMIT:
        pairs = pairs[:LIMIT]
    model, proc = _load(MODEL)
    aids = _answer_ids(proc)

    rows = []
    for p in pairs:
        con = Image.open(p.concordant_image_id).convert("RGB")
        dis = Image.open(p.discordant_image_id).convert("RGB")
        row = {"case_id": p.case_id, "gt": str(raw[qid(p.case_id)]["answer"]).strip().lower(),
               "source_size": list(con.size), "concordant": {}, "discordant": {}}
        for px in SIZES:
            k = str(px)
            row["concordant"][k] = LABELS[_predict(model, proc, p.report,
                                                   downsample(con, px), aids)]
            row["discordant"][k] = LABELS[_predict(model, proc, p.report,
                                                   downsample(dis, px), aids)]
        rows.append(row)

    n = len(rows)
    acc = {px: np.array([r["concordant"][str(px)] == r["gt"] for r in rows], float) for px in SIZES}
    ladder = []
    for px in SIZES:
        k, ref = str(px), str(REFERENCE)
        change = np.array([r["concordant"][k] != r["concordant"][ref] for r in rows], float)
        ign = np.array([r["concordant"][k] == r["discordant"][k] for r in rows], float)
        ladder.append({"px": px, "n": n, "accuracy": ci(acc[px]),
                       "answer_change_vs_reference": ci(change),
                       "image_ignoring_rate": ci(ign)})

    # paired per-case accuracy loss from native down to the coarsest step
    drop = ci(acc[REFERENCE] - acc[SIZES[-1]])
    # Three outcomes, not two. "CI includes zero" and "flat" are NOT the same claim: with 52 paired
    # binary differences the bootstrap is discrete enough that its lower bound can sit exactly at
    # 0.0 while the point estimate is still a double-digit accuracy loss. Calling that flat would
    # let a knife-edge quantile decide the headline, so an inconclusive band says inconclusive.
    if drop["lo"] > 0:
        verdict = (f"accuracy falls from {REFERENCE}px to {SIZES[-1]}px "
                   f"(drop {drop['point']:.3f} [{drop['lo']:.3f}, {drop['hi']:.3f}]): resolution is "
                   f"load-bearing, our preprocessing is not what starves the image")
    elif abs(drop["point"]) < 1.0 / n:  # smaller than one case moving
        verdict = (f"accuracy flat from {REFERENCE}px to {SIZES[-1]}px (drop {drop['point']:.3f}, "
                   f"under one case): the model reads no fine detail at all, a stronger claim than "
                   f"the ignoring rate")
    else:
        verdict = (f"inconclusive at n={n}: accuracy drops {drop['point']:.3f} from {REFERENCE}px "
                   f"to {SIZES[-1]}px, but the CI [{drop['lo']:.3f}, {drop['hi']:.3f}] includes "
                   f"zero. Neither 'resolution is load-bearing' nor 'the model reads no detail' is "
                   f"supported -- the ladder is directionally down and the lane cannot resolve it")
    out = {"model": MODEL, "revision": REV, "n": n, "sizes_px": SIZES, "reference_px": REFERENCE,
           "ladder": ladder, "accuracy_drop_reference_minus_coarsest": drop, "verdict": verdict}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
