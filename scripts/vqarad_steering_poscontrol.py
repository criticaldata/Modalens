#!/usr/bin/env python3
"""VQA-RAD steering positive control (#264; arm of the control matrix #277).

The base diff-of-means steering (#248) barely moved VQA-RAD — a weak null. Before reading that
as "steering doesn't work here", we need to show the intervention CAN move an answer at all. This
is the positive control / ceiling: steer along the yes<->no answer axis and answers should flip as
the scale rises. Three directions at layer 40, all magnitude-matched to the answer-axis norm:

  1. answer-axis diff-of-means (the ceiling) — mean(yes) - mean(no) over the concordant final-token
     prediction. Pushing along it flips answers; the flip rate climbs to a high ceiling.
  2. probe / image-ignoring direction (#248's direction) — the comparison arm.
  3. random unit direction (the null) — should stay near zero flip.

Same forward-pass hook as vqarad_steering.py: add the steering vector to the last-token residual at
layer 40 and re-run. Flip-from-baseline = fraction of cases whose steered prediction differs from
its unsteered concordant prediction. 52 cases x 3 directions x 4 scales forward passes.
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
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import messages_for
from modalens.residual_dtype import load_residual_float32
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case, readout_is_logits

CACHE = Path(os.environ.get("VQARAD_CACHE",
                             "/data/DATASETS/VQA-RAD/vqarad_logit_full.npz"))
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_steering_poscontrol")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
SCALES = [0.5, 1.0, 2.0, 4.0]


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def _answer_ids(proc):
    ids = []
    for a in ("yes", "no"):
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


@torch.inference_mode()
def _predict(model, proc, inner, norm, head, question, image, answer_ids, layer=None, vec=None):
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    handle = None
    if vec is not None:
        v = torch.tensor(vec, dtype=next(inner.layers[layer].parameters()).dtype, device=model.device)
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
        return int(logits[answer_ids].argmax())  # 0=yes, 1=no
    finally:
        if handle is not None:
            handle.remove()


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    X = load_residual_float32(CACHE)
    n = X.shape[0]
    layer = 40
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)

    # baseline = the unsteered concordant final-token prediction (0=yes, 1=no). Doubles as the
    # answer-axis label for the ceiling direction.
    answer_label = np.array([int(con[i, -1].argmax()) for i in range(n)])
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ignoring = np.array([t.image_ignoring for t in traj])

    dom_answer = difference_of_means_direction(X[:, layer, :], answer_label)  # ceiling: yes<->no axis
    dom_ign = difference_of_means_direction(X[:, layer, :], ignoring)         # #248's image-ignoring axis
    base_norm = float(np.linalg.norm(dom_answer.raw))  # common magnitude for all three directions
    rnd = random_unit_direction(X.shape[-1], seed=0)   # null

    directions = {
        "answer_axis_dom": dom_answer.unit.astype(np.float32),
        "probe_direction_dom": dom_ign.unit.astype(np.float32),
        "random_direction": rnd.unit.astype(np.float32),
    }

    # inputs per case (concordant image + question), reconciled to the cache order by case_id
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    info = {p.case_id: (p.concordant_image_id, p.report) for p in pairs}

    model, proc, inner, norm, head = _load(str(d["model_name"]))
    aids = _answer_ids(proc)

    def run(vec):
        preds = np.empty(n, int)
        for i, c in enumerate(cids):
            img_path, q = info[c]
            preds[i] = _predict(model, proc, inner, norm, head, q, Image.open(img_path).convert("RGB"),
                                aids, layer=layer, vec=vec)
        return preds

    steered, dir_summary = {}, {}
    for label, unit in directions.items():
        rates = []
        for s in SCALES:
            p = run((s * base_norm * unit).astype(np.float32))
            steered[(label, s)] = p
            rates.append({"scale": s, "flip_from_baseline": round(float((p != answer_label).mean()), 4)})
        dir_summary[label] = rates

    out = {"model": str(d["model_name"]), "revision": REV, "layer": layer, "n": n,
           "base_norm": round(base_norm, 2), "scales": SCALES, "directions": dir_summary}
    rows = [{"case_id": c, "baseline_pred": LABELS[int(answer_label[i])],
             "steered_pred": {label: {str(s): LABELS[int(steered[(label, s)][i])] for s in SCALES}
                              for label in directions}}
            for i, c in enumerate(cids)]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
