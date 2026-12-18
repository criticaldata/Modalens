#!/usr/bin/env python3
"""VQA-RAD activation patching across conditions (#343; mirrors MIMIC EXP-M35 #90).

Causal localization of the depth where the image becomes load-bearing. Per case: run the
DISCORDANT input once and capture its last-token residual at every decoder layer, then re-run the
CONCORDANT input 62 times, each run overwriting the last-token residual at one layer L with the
discordant vector from that same layer. Sweeping L, the depth at which patching starts dragging
the answer onto the discordant baseline is where the image evidence is causally carried.

The trajectory commitment layer (TR-04) answers the same question correlationally — it reads off
where the two readout trajectories reconverge. This arm is its causal counterpart, so the summary
reports both side by side. Layer 61 is the built-in ceiling: patching the last block hands the
readout the discordant state outright, so its patch-success rate is what "fully effective" looks
like on this lane.

Residuals are captured fresh instead of read from vqarad_logit_full.npz on purpose — the cached
all_layer_residual is float16 and overflows to inf around layers 50-56 here, i.e. exactly the
depths the sweep needs to resolve. The cache is used only for the trajectory comparison.

n=52 is a hard ceiling (#268), so every headline rate carries a bootstrap 95% CI and nothing is
read past the width of that CI.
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
from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_activation_patching")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = all 52 cases

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def _load(model_id):
    # device_map="auto": the 27B does not fit on a single card on this box, accelerate shards it
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return model, proc, model.model.language_model


def _answer_ids(proc):
    ids = []
    for a in ("yes", "no"):
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


@torch.inference_mode()
def _predict(model, proc, inner, question, image, answer_ids, capture=None, patch=None):
    """One forward pass. `capture` is a dict filled with the last-token residual per layer;
    `patch` is (layer, vec) overwriting that layer's last-token residual on the way out.

    Read from the model's own logits rather than re-projecting hidden_states[-1]: under
    device_map="auto" the final norm and the (tied) unembedding sit on different shards, and the
    last hidden state is already normed.
    """
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    handles = []
    if capture is not None:
        for li, layer in enumerate(inner.layers):
            def grab(_m, _i, out, li=li):
                h = out[0] if isinstance(out, tuple) else out
                capture[li] = h[:, -1, :].clone()
            handles.append(layer.register_forward_hook(grab))
    if patch is not None:
        li, vec = patch
        def swap(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] = vec
            return out
        handles.append(inner.layers[li].register_forward_hook(swap))
    try:
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        return int(out.logits[0, -1][answer_ids].argmax())  # 0=yes, 1=no
    finally:
        for h in handles:
            h.remove()


def ci(values):
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=0)
    return [round(c.point, 4), round(c.low, 4), round(c.high, 4)]


def main():
    d = np.load(CACHE, allow_pickle=True)  # loaded first so a bad cache fails before the model
    cids = [str(c) for c in d["case_ids"]]
    con_r, dis_r = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    as_logits = readout_is_logits(con_r, d["readout_method"] if "readout_method" in d.files else None)

    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    if LIMIT:
        pairs = pairs[:LIMIT]
    model, proc, inner = _load(MODEL)
    aids = _answer_ids(proc)
    nl = len(inner.layers)

    rows = []
    for p in pairs:
        con_img = Image.open(p.concordant_image_id).convert("RGB")
        dis_img = Image.open(p.discordant_image_id).convert("RGB")
        resid = {}
        dis = _predict(model, proc, inner, p.report, dis_img, aids, capture=resid)
        con = _predict(model, proc, inner, p.report, con_img, aids)
        patched = [_predict(model, proc, inner, p.report, con_img, aids, patch=(L, resid[L]))
                   for L in range(nl)]
        rows.append({"case_id": p.case_id, "gt": str(raw[qid(p.case_id)]["answer"]).strip().lower(),
                     "concordant_pred": LABELS[con], "discordant_pred": LABELS[dis],
                     "baselines_differ": con != dis,
                     "per_layer": [LABELS[x] for x in patched]})

    n = len(rows)
    # patch success only means anything where the two baselines actually disagree; everywhere else
    # "matches the discordant answer" is satisfied by doing nothing.
    flip = [r for r in rows if r["baselines_differ"]]
    succ = np.array([[r["per_layer"][L] == r["discordant_pred"] for L in range(nl)] for r in flip],
                    dtype=float) if flip else None
    chg = np.array([[r["per_layer"][L] != r["concordant_pred"] for L in range(nl)] for r in rows],
                   dtype=float)
    srate = succ.mean(0) if flip else np.zeros(nl)
    crate = chg.mean(0)
    above = np.flatnonzero(srate > 0.5) if flip else np.array([], dtype=int)
    peak = int(srate.argmax()) if flip else None

    curve = [{"layer": L, "patch_success_rate": round(float(srate[L]), 4) if flip else None,
              "change_from_concordant": round(float(crate[L]), 4)} for L in range(nl)]

    want = {r["case_id"] for r in rows}
    traj = [analyze_case(c, con_r[i], dis_r[i], as_logits=as_logits)
            for i, c in enumerate(cids) if c in want]
    commit = partition_commitment(traj)

    out = {"model": MODEL, "revision": REV, "n": n, "n_layers": nl, "n_flip_cases": len(flip),
           "per_layer": curve,
           "first_layer_patch_success_above_half": int(above[0]) if above.size else None,
           "peak_layer": peak,
           "peak_patch_success_ci": ci(succ[:, peak]) if flip else None,
           "peak_change_from_concordant_ci": ci(chg[:, peak]) if flip else None,
           "last_layer_patch_success_ci": ci(succ[:, -1]) if flip else None,
           "trajectory_commitment_layer_median": commit.median,
           "trajectory_never_diverged_rate": round(commit.never_diverged_rate, 4),
           "finding": "per-layer patch-success (concordant run, discordant last-token residual "
                      "spliced in at layer L) vs the correlational commitment layer; the causal "
                      "depth is where patch-success crosses half, bounded by its CI at n=52 "
                      "(#268)."}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
