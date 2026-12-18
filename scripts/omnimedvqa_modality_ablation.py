#!/usr/bin/env python3
"""OmniMedVQA modality ablation (#294, arm 3 of 10; mirrors MIMIC #266) — drop a modality, keep
the letter readout.

Four conditions per cached case: concordant (real image + the question with its options),
question_only (blank image + the real question), image_only (real image + a neutral prompt that
still demands a letter), both_dropped. Conditions 1 and 2 are READ FROM corrected stores:
concordant from the lane-render store and question_only from the corrected blank-image store
(#477). Only conditions 3 and 4 need fresh forward passes. Per condition we report accuracy
against ground truth joined from the adapter (``_item_to_case``, not the cache's gt_con, so the
join is explicit) and the predicted-letter distribution, which is where position bias ("always A")
shows up. image_adds_accuracy = concordant - question_only, paired.

The answer space is the 4-way MCQ letter, so chance is 0.25, not 0.5: every accuracy carries a
chance-adjusted twin and a bootstrap CI. n is the 427 cached pairs, which arm 5 (#296) showed is
the whole admissible pool of the release — no cell here gets stronger by running more.

load_model/render/readout keep run_omnimedvqa.py's shape so the fresh conditions are read exactly
the way the cached ones were.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.datasets.omnimedvqa import _item_to_case
from modalens.datasets.omnimedvqa_cache import (
    CORRECTED_READOUT_STORE as CACHE,
)
from modalens.datasets.omnimedvqa_cache import (
    LEGACY_CACHE,
    load_omnimedvqa_cache,
)
from modalens.render import blank_image_for, free_max_memory
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_modality")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = ["A", "B", "C", "D"]
CHANCE = 0.25
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
# image_only keeps the letter demand but drops the option list, so the letter has nothing to bind
# to. Whatever it answers is unanchored by construction — that is the finding, not a bug.
NEUTRAL = "Answer with the letter of the correct option."
CONDITIONS = ["concordant", "question_only", "image_only", "both_dropped"]
SOURCES = {"concordant": "corrected lane-render ReadoutStore (#391)",
           "question_only": "corrected blank-image readout store (#477)",
           "image_only": "fresh forward pass",
           "both_dropped": "fresh forward pass"}


def load_model(model_id, revision=REV):
    proc = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision,
                                                        dtype=torch.bfloat16, device_map="auto",
                                                        max_memory=free_max_memory())
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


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
    resid = torch.stack([hs[layer][0, -1] for layer in range(1, len(hs) - 1)])
    # the final row must come from the model's own logits: Gemma3 already applied the
    # decoder norm to hidden_states[-1], so re-projecting it norms twice (#382/#388).
    # Intermediate rows are raw block outputs and DO need the norm -- see
    # modalens/render.py::_logit_lens_rows, which is the reference for this split.
    lens_rows = head(norm(resid.to(head.weight.dtype)))
    # under device_map sharding the lens rows and out.logits can land on different cards, so
    # bring both onto one device before concatenating
    logits = torch.cat([lens_rows.to(device=out.logits.device, dtype=out.logits.dtype),
                        out.logits[0, -1:]])
    return F.softmax(logits[:, letter_ids].float(), dim=-1).cpu().numpy()   # (L, 4)


def letter_ids_for(proc):
    ids = []
    for letter in LETTERS:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


def dist(rows, key, n):
    counts = Counter(r[key] for r in rows)
    return {letter: round(counts.get(letter, 0) / n, 4) for letter in LETTERS}


def main():
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]]
    modality = [str(m) for m in d["modality"]]
    con, blank = d["concordant_readout"], d["blank_readout"]
    gt_cached = [str(g) for g in d["gt_con"]]

    raw = {}
    for fp in sorted((ROOT / "QA_information").glob("*/*.json")):
        for item in json.loads(fp.read_text()):
            raw[str(item["question_id"])] = item

    model, proc, inner, norm, head = load_model(MODEL)
    lids = letter_ids_for(proc)

    rows, gt_mismatch = [], 0
    for i, cid in enumerate(cids):
        item = raw[cid]
        gt = _item_to_case(item).answer
        gt_mismatch += gt != gt_cached[i]
        image = Image.open(ROOT / str(item["image_path"])).convert("RGB")
        r_img = readout(model, proc, inner, norm, head, NEUTRAL, image, lids)
        r_both = readout(model, proc, inner, norm, head, NEUTRAL, blank_image_for(image), lids)
        rows.append({"case_id": cid, "modality": modality[i], "gt": gt,
                     "concordant": LETTERS[int(con[i][-1].argmax())],
                     "question_only": LETTERS[int(blank[i][-1].argmax())],
                     "image_only": LETTERS[int(r_img[-1].argmax())],
                     "both_dropped": LETTERS[int(r_both[-1].argmax())]})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(cids)} done", flush=True)

    n = len(rows)
    correct = {c: np.array([r[c] == r["gt"] for r in rows], float) for c in CONDITIONS}
    conditions = {}
    for c in CONDITIONS:
        acc = bootstrap_ci(correct[c], seed=0)
        conditions[c] = {
            "source": SOURCES[c],
            "accuracy": round(acc.point, 4),
            "accuracy_ci95": [round(acc.low, 4), round(acc.high, 4)],
            "accuracy_above_chance": round((acc.point - CHANCE) / (1 - CHANCE), 4),
            "letter_distribution": dist(rows, c, n),
            "top_letter_share": round(max(Counter(r[c] for r in rows).values()) / n, 4),
        }
    adds = paired_bootstrap_diff_ci(correct["concordant"], correct["question_only"], seed=0)

    out = {"model": MODEL, "revision": REV, "n": n, "chance": CHANCE,
           "source_cache": d.source_readouts,
           "source_blank_readouts": d.source_blank_readouts,
           "source_metadata": d.source_metadata,
           "readout_is_logits": bool(d["as_logits"]),
           "gt_join": "modalens.datasets.omnimedvqa._item_to_case over the raw QA JSONs",
           "gt_disagreements_vs_cache": int(gt_mismatch),
           "conditions": conditions,
           "gt_letter_distribution": dist(rows, "gt", n),
           "image_adds_accuracy": round(adds.point, 4),
           "image_adds_accuracy_ci95": [round(adds.low, 4), round(adds.high, 4)],
           "note": "n is the whole admissible pool of the release (#296), not a sample — read "
                   "every cell at its CI width. image_only carries no option list, so its letter "
                   "is unanchored and its distribution measures position bias, not accuracy; "
                   "compare it against gt_letter_distribution before calling a skew a bias."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
