#!/usr/bin/env python3
"""OmniMedVQA graded image-corruption dose-response (#300, arm 9 of 10; mirrors MIMIC #272).

The concordant image of every admissible pair is degraded along three ladders of increasing
severity and we watch the MCQ letter:

  * blur       -- GaussianBlur(radius) for radius in [0, 1, 2, 4, 8]
  * noise      -- additive Gaussian pixel noise at sigma in [0, 10, 25, 50, 100]
  * occlusion  -- centered grey (127,127,127) square over fraction f of the area for
                  f in [0.0, 0.25, 0.5, 0.75, 1.0]; at f=1.0 this delegates to
                  ``render.blank_image_for`` so the saturation point is the repo's canonical blank

Level 0 is the untouched image on all three ladders, so it is predicted once per case and reused
as the clean baseline. Per ladder per level we report accuracy against the gt letter and the
answer-change rate against that clean prediction.

The answer space is A/B/C/D, so chance is 0.25, not 0.5: every rate carries a chance-adjusted twin
and a bootstrap CI over cases. n is the whole admissible release (427, #296) and cannot be grown,
so no cell here is a point estimate.

A FLAT curve is the expected result and is itself the finding. Nearly all of this lane ignores the
image outright (#231), and corruption cannot move an answer the image never entered -- the opposite
regime from VQA-RAD #272, where these same three ladders moved answers monotonically. The rate is
measured off whichever store is loaded rather than pinned: the corrected lane store and the legacy
cache disagree (0.9321 against 0.9227), so a literal here silently belongs to one of them (#459).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import (
    CORRECTED_READOUT_STORE as CACHE,
)
from modalens.datasets.omnimedvqa_cache import (
    LEGACY_CACHE,
    load_omnimedvqa_cache,
)
from modalens.render import blank_image_for, free_max_memory
from modalens.trajectory import analyze_case

ROOT = Path("/data/PROJECTS/modalens")
RAW = ROOT / "data/omnimedvqa/extracted/OmniMedVQA"
MANIFEST = ROOT / "outputs/omnimedvqa_full/manifest.csv"
OUT = ROOT / "outputs/omnimedvqa_corruption"
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = ["A", "B", "C", "D"]
CHANCE = 1 / len(LETTERS)
LEVELS = {"blur": [0, 1, 2, 4, 8], "noise": [0, 10, 25, 50, 100],
          "occlusion": [0.0, 0.25, 0.5, 0.75, 1.0]}
BOOT = 2000
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")


def load_model(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV,
                                                        dtype=torch.bfloat16, device_map="auto",
                                                        max_memory=free_max_memory())
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def _letter_ids(proc):
    ids = []
    for letter in LETTERS:
        t = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (letter, t)
        ids.append(int(t[0]))
    return ids


def render(proc, model, question, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": question},
                                         {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.inference_mode()
def readout(model, proc, inner, norm, head, question, image, letter_ids):
    inputs = render(proc, model, question, image)
    out = model(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    hs = out.hidden_states
    resid = torch.stack([hs[layer][0, -1] for layer in range(1, len(hs) - 1)])   # (L, d)
    # the final row must come from the model's own logits: Gemma3 already applied the
    # decoder norm to hidden_states[-1], so re-projecting it norms twice (#382/#388).
    # Intermediate rows are raw block outputs and DO need the norm -- see
    # modalens/render.py::_logit_lens_rows, which is the reference for this split.
    lens_rows = head(norm(resid.to(head.weight.dtype)))
    # under device_map sharding the lens rows and out.logits can land on different cards, so
    # bring both onto one device before concatenating
    logits = torch.cat([lens_rows.to(device=out.logits.device, dtype=out.logits.dtype),
                        out.logits[0, -1:]])
    return F.softmax(logits[:, letter_ids].float(), dim=-1).cpu().numpy()    # (L, 4)


def predict(model, proc, inner, norm, head, question, image, letter_ids):
    probs = readout(model, proc, inner, norm, head, question, image, letter_ids)
    return LETTERS[int(probs[-1].argmax())]


def corrupt(kind, image, level, rng):
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(level))
    if kind == "noise":
        arr = np.asarray(image).astype(np.int16) + rng.normal(0, level, (*image.size[::-1], 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "occlusion":
        if level >= 1.0:  # a square can't cover a non-square image, so blank it outright
            return blank_image_for(image)
        w, h = image.size
        s = round((level * w * h) ** 0.5)
        x, y = (w - s) // 2, (h - s) // 2
        patch = image.copy()
        patch.paste((127, 127, 127), (x, y, x + s, y + s))
        return patch
    raise ValueError(kind)


def _image_ignoring_rate(cache):
    """Readout image-ignoring rate of the store actually loaded (#459).

    Same construction as summarize_omnimedvqa_per_modality.py, which is what #231 reported.
    Pinning it as a literal was wrong once the driver was repointed: the corrected lane store
    reads 0.9321 where the legacy cache read 0.9227, and the verdict quoted whichever number
    was typed rather than the one belonging to the store it had just opened.
    """
    cids = [str(c) for c in cache["case_ids"]]
    con, dis = cache["concordant_readout"], cache["discordant_readout"]
    as_logits = bool(cache["as_logits"])
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(len(cids))]
    return float(np.mean([t.image_ignoring for t in traj]))


def _ci(flags, rng):
    a = np.asarray(flags, dtype=float)
    draws = a[rng.integers(0, len(a), (BOOT, len(a)))].mean(axis=1)
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def main():
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    O.build_manifest(RAW, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    # pin to the cached lane: #296 showed that pool already is the whole admissible release
    cache = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    lane = {str(c) for c in cache["case_ids"]}
    pairs = [p for p in pairs if p.case_id in lane]
    image_ignoring = _image_ignoring_rate(cache)

    model, proc, inner, norm, head = load_model(MODEL)
    lids = _letter_ids(proc)
    rng = np.random.default_rng(0)  # shared seeded rng, reproducible given the fixed pair order

    rows = []
    for p in pairs:
        image = Image.open(p.concordant_image_id).convert("RGB")
        clean = predict(model, proc, inner, norm, head, p.report, image, lids)
        row = {"case_id": p.case_id, "modality": p.label, "gt": p.answer, "clean_pred": clean}
        for kind, levels in LEVELS.items():
            preds = [clean]  # level 0 == clean, predicted once above
            for lv in levels[1:]:
                c = corrupt(kind, image, lv, rng)
                preds.append(predict(model, proc, inner, norm, head, p.report, c, lids))
            row[kind] = preds
        rows.append(row)

    n = len(rows)
    curves = {}
    for kind, levels in LEVELS.items():
        pts = []
        for j, lv in enumerate(levels):
            hit = [r[kind][j] == r["gt"] for r in rows]
            chg = [r[kind][j] != r["clean_pred"] for r in rows]
            acc, change = float(np.mean(hit)), float(np.mean(chg))
            pts.append({
                "level": lv,
                "accuracy": round(acc, 4),
                "accuracy_ci95": _ci(hit, rng),
                "accuracy_above_chance": round((acc - CHANCE) / (1 - CHANCE), 4),
                "answer_change_rate": round(change, 4),
                "answer_change_rate_ci95": _ci(chg, rng),
                "answer_change_rate_vs_random": round(change / (1 - CHANCE), 4),
                "n": n,
            })
        curves[kind] = pts

    clean_acc = curves["blur"][0]["accuracy"]
    saturated = [c[-1] for c in curves.values()]
    changed = [s["answer_change_rate"] for s in saturated]
    flat = all(s["accuracy_ci95"][0] <= clean_acc <= s["accuracy_ci95"][1] for s in saturated)
    verdict = (
        f"FLAT, which is the expected result and is itself the finding. Fully destroying the image "
        f"moves the answer on {min(changed):.1%}-{max(changed):.1%} of cases against the "
        f"{1 - CHANCE:.0%} a uniform re-answer would produce, and the clean accuracy "
        f"({clean_acc:.3f}) sits inside the 95% CI of every ladder's saturated level, so no ladder "
        f"shows a dose-response. That is exactly what a {image_ignoring:.2%} image-ignoring rate "
        f"(#231) predicts: corruption cannot move an answer the image never entered. Opposite "
        f"regime from VQA-RAD #272, where these same three ladders moved answers monotonically. "
        f"n={n} is the entire admissible release (#296), so read every cell with its CI."
    ) if flat else (
        f"NOT flat: at full destruction accuracy leaves the clean 95% CI on at least one ladder "
        f"and the answer changes on up to {max(changed):.1%} of cases. That is a real "
        f"dose-response and it sits against a {image_ignoring:.2%} image-ignoring rate measured "
        f"on this same cache (#231), so the two have to be reconciled before either is reported. "
        f"n={n}."
    )

    out = {
        "model": MODEL, "revision": REV, "n": n, "levels": LEVELS,
        "source_cache": cache.source_readouts, "source_metadata": cache.source_metadata,
        # which store the lane membership came from, and which readout convention it holds
        "readout_is_logits": bool(cache["as_logits"]),
        "image_ignoring_rate": round(image_ignoring, 4),
        "chance": {"accuracy": CHANCE, "answer_change_under_uniform": round(1 - CHANCE, 4)},
        "bootstrap_draws": BOOT,
        "clean_accuracy": clean_acc,
        "curves": curves,
        "flat": flat,
        "verdict": verdict,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
