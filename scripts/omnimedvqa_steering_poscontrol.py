#!/usr/bin/env python3
"""OmniMedVQA steering positive control (#292; arm 1 of the control matrix, mirrors MIMIC #264).

The lane's steering run moved answers at p~0.036 — too weak to call an effect. Before reading that
as "steering does nothing on OmniMedVQA", the intervention has to be shown capable of moving an
answer at all; this arm is that ceiling. At the commitment layer we add a steering vector to the
last-token residual and re-run, for three magnitude-matched directions on a norm-relative scale grid:

  1. answer-axis DOM (the ceiling) — diff-of-means over the cached concordant residuals labelled by
     the predicted LETTER. The answer space is 4-way, so there is no yes/no axis: the direction is
     mean(cases predicting the modal letter) - mean(all other cases).
  2. probe-direction DOM — the same construction labelled by image_ignoring, i.e. the direction the
     lane's own steering used.
  3. random unit direction — the null, magnitude-matched to the answer-axis norm.

Metric per (direction, scale): flip-from-baseline = fraction of cases whose steered letter differs
from the cached concordant prediction. Chance is 0.25 here, so re-rolling the letter uniformly
already flips 75% of the baselines; every rate carries that chance-adjusted twin. n = 427 is the
entire admissible pool (#296), so per_case.json keeps the rows a bootstrap CI is computed from.
427 cases x 3 directions x 4 scales forward passes.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.controls import random_unit_direction
from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import (
    CORRECTED_READOUT_STORE as CACHE,
)
from modalens.datasets.omnimedvqa_cache import (
    LEGACY_CACHE,
    load_omnimedvqa_cache,
)
from modalens.render import free_max_memory
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case

RAW = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = "outputs/omnimedvqa_full/manifest.csv"
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_steering_poscontrol")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = ["A", "B", "C", "D"]
CHANCE = 0.25  # 4-way MCQ; a uniform re-roll of the letter flips 1 - CHANCE of the baselines
LAYER = 45  # pooled median commitment layer on this cache
SCALES = [0.5, 1.0, 2.0, 4.0]
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
LIMIT = int(os.environ.get("OMNI_LIMIT", "0")) or None  # smoke-test knob; None = all 427 cases


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV, dtype=torch.bfloat16, device_map="auto", max_memory=free_max_memory())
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


def _render(model, proc, question, image):
    # the MCQ framing the cache was built with (run_omnimedvqa.render): letter system prompt, text
    # before image — a different framing would not be comparable to the cached baseline letters
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": question},
                                         {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.inference_mode()
def _predict(model, proc, inner, norm, head, question, image, letter_ids, layer=None, vec=None):
    inputs = _render(model, proc, question, image)
    handle = None
    if vec is not None:
        # the injected vector has to live on the layer's OWN shard, not model.device: under
        # device_map sharding those differ, and the hook then adds across devices (#388)
        p = next(inner.layers[layer].parameters())
        v = torch.tensor(vec, dtype=p.dtype, device=p.device)
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] = h[:, -1, :] + v
            return out
        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        # the model's own logits, NOT head(norm(hidden_states[-1])): Gemma3 already applied
        # the decoder norm to that state, so re-projecting it norms twice (#382/#388)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        logits = out.logits[0, -1]
        return int(logits[letter_ids].argmax())  # index into LETTERS
    finally:
        if handle is not None:
            handle.remove()


def main():
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]][:LIMIT]
    n = len(cids)
    con, dis = d["concordant_readout"][:n], d["discordant_readout"][:n]
    modality = [str(m) for m in d["modality"][:n]]
    X = np.asarray(d["concordant_residual"][:n], dtype=np.float32)

    # baseline = the cached concordant final-layer letter; doubles as the answer-axis label
    answer_label = np.array([int(con[i, -1].argmax()) for i in range(n)])
    ignoring = np.array([analyze_case(cids[i], con[i], dis[i],
                                      as_logits=bool(d["as_logits"])).image_ignoring
                         for i in range(n)])

    # four letters, so no yes/no axis: take modal-letter vs everything else. The helper returns
    # mean(~mask) - mean(mask), hence the mask is "not the modal letter".
    modal = int(np.bincount(answer_label, minlength=len(LETTERS)).argmax())
    dom_answer = difference_of_means_direction(X[:, LAYER, :], answer_label != modal)
    dom_ign = difference_of_means_direction(X[:, LAYER, :], ignoring)
    base_norm = float(np.linalg.norm(dom_answer.raw))  # common magnitude for all three directions
    rnd = random_unit_direction(X.shape[-1], seed=0)   # null

    directions = {
        "answer_axis_dom": dom_answer.unit.astype(np.float32),
        "probe_direction_dom": dom_ign.unit.astype(np.float32),
        "random_direction": rnd.unit.astype(np.float32),
    }

    # inputs per case (concordant image + rendered question), reconciled to cache order by case_id
    O.build_manifest(RAW, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    info = {p.case_id: (p.concordant_image_id, p.report) for p in pairs}

    model, proc, inner, norm, head = _load(str(d["model"]))
    lids = _letter_ids(proc)

    def run(vec):
        preds = np.empty(n, int)
        for i, c in enumerate(cids):
            img_path, q = info[c]
            preds[i] = _predict(model, proc, inner, norm, head, q,
                                Image.open(img_path).convert("RGB"), lids, layer=LAYER, vec=vec)
        return preds

    steered, dir_summary = {}, {}
    for label, unit in directions.items():
        rates = []
        for s in SCALES:
            p = run((s * base_norm * unit).astype(np.float32))
            steered[(label, s)] = p
            flip = float((p != answer_label).mean())
            rates.append({"scale": s, "flip_from_baseline": round(flip, 4),
                          "flip_above_chance": round((flip - (1 - CHANCE)) / CHANCE, 4)})
        dir_summary[label] = rates

    out = {"model": str(d["model"]), "revision": REV, "layer": LAYER, "n": n,
           "source_cache": d.source_readouts, "source_metadata": d.source_metadata,
           # the corrected store holds logits where the legacy cache held probabilities (#391)
           "readout_is_logits": bool(d["as_logits"]),
           "answer_space": LETTERS, "chance": CHANCE, "chance_flip_rate": 1 - CHANCE,
           "modal_baseline_letter": LETTERS[modal], "base_norm": round(base_norm, 2),
           "scales": SCALES, "directions": dir_summary}
    rows = [{"case_id": c, "modality": modality[i], "baseline_pred": LETTERS[int(answer_label[i])],
             "image_ignoring": bool(ignoring[i]),
             "steered_pred": {label: {str(s): LETTERS[int(steered[(label, s)][i])] for s in SCALES}
                              for label in directions}}
            for i, c in enumerate(cids)]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
