#!/usr/bin/env python3
"""OmniMedVQA activation patching across conditions (#328; mirrors VQA-RAD #343 / EXP-M35 #90).

Causal localization of the depth where the image becomes load-bearing. Per case: run the
DISCORDANT input once and capture its last-token residual at every decoder layer, then re-run
the CONCORDANT input once per layer, overwriting the last-token residual at that layer with the
discordant vector. The depth where patching starts dragging the answer onto the discordant
baseline is where the image evidence is causally carried. Patch success is only counted on
cases whose two baselines actually disagree (the flip cases); everywhere else "matches the
discordant answer" is satisfied by doing nothing.

The trajectory commitment layer answers the same question correlationally; the summary reports
both side by side. Layer 61 is the built-in ceiling. Residuals are captured fresh (bf16), not
read from the cache.
"""
import json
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
from modalens.trajectory import analyze_case, partition_commitment

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_activation_patching")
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
    return model, proc, model.model.language_model


def _letter_ids(proc):
    ids = []
    for letter in LETTERS:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


@torch.inference_mode()
def _predict(model, proc, inner, question, image, letter_ids, capture=None, patch=None):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": str(question)},
                                         {"type": "image", "image": image}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt").to(model.device)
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
            h[:, -1, :] = vec.to(device=h.device, dtype=h.dtype)
            return out
        handles.append(inner.layers[li].register_forward_hook(swap))
    try:
        # the model's own logits, NOT head(norm(hidden_states[-1])) (#382/#388)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        letter_logits = out.logits[0, -1][letter_ids].detach().clone()
        return int(letter_logits.argmax()), letter_logits
    finally:
        for h in handles:
            h.remove()


def ci(values):
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=0)
    return [round(c.point, 4), round(c.low, 4), round(c.high, 4)]


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con_r, dis_r = d["concordant_readout"], d["discordant_readout"]
    as_logits = bool(d["as_logits"])

    O.build_manifest(ROOT, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}

    model, proc, inner = _load()
    lids = _letter_ids(proc)
    nl = len(inner.layers)

    # no-op patch control (the EXP-M35 guard): patching a pass with its OWN captured residual
    # must reproduce the unhooked forward bit-exactly at every layer, which proves the hook
    # sits at the right position and dtype. One extra forward per layer, on the first case.
    p0 = by_id[cids[0]]
    img0 = Image.open(p0.concordant_image_id).convert("RGB")
    cap0 = {}
    _, base_logits = _predict(model, proc, inner, p0.report, img0, lids, capture=cap0)
    for L in range(nl):
        _, self_logits = _predict(model, proc, inner, p0.report, img0, lids,
                                  patch=(L, cap0[L]))
        assert torch.equal(self_logits, base_logits), (
            f"self-patch at layer {L} changed the letter logits; the hook is not inert")
    print(f"no-op patch control passed at all {nl} layers", flush=True)

    rows = []
    for i, cid in enumerate(cids):
        p = by_id[cid]
        con_img = Image.open(p.concordant_image_id).convert("RGB")
        dis_img = Image.open(p.discordant_image_id).convert("RGB")
        resid = {}
        dis, _ = _predict(model, proc, inner, p.report, dis_img, lids, capture=resid)
        con, _ = _predict(model, proc, inner, p.report, con_img, lids)
        patched = [_predict(model, proc, inner, p.report, con_img, lids, patch=(L, resid[L]))[0]
                   for L in range(nl)]
        rows.append({"case_id": cid,
                     "concordant_pred": LETTERS[con], "discordant_pred": LETTERS[dis],
                     "baselines_differ": con != dis,
                     "per_layer": [LETTERS[x] for x in patched]})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(cids)} done", flush=True)
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "per_case_partial.json").write_text(json.dumps(rows) + "\n")

    n = len(rows)
    flip = [r for r in rows if r["baselines_differ"]]
    succ = (np.array([[r["per_layer"][L] == r["discordant_pred"] for L in range(nl)]
                      for r in flip], dtype=float) if flip else None)
    chg = np.array([[r["per_layer"][L] != r["concordant_pred"] for L in range(nl)]
                    for r in rows], dtype=float)
    srate = succ.mean(0) if flip else np.zeros(nl)
    crate = chg.mean(0)
    above = np.flatnonzero(srate > 0.5) if flip else np.array([], dtype=int)
    peak = int(srate.argmax()) if flip else None

    curve = [{"layer": L,
              "patch_success_rate": round(float(srate[L]), 4) if flip else None,
              "change_from_concordant": round(float(crate[L]), 4)} for L in range(nl)]

    traj = [analyze_case(cids[i], con_r[i], dis_r[i], as_logits=as_logits)
            for i in range(len(cids))]
    commit = partition_commitment(traj)

    out = {"model": MODEL, "revision": REV, "n": n, "n_layers": nl,
           "n_flip_cases": len(flip), "source_cache": d.source_readouts,
           "per_layer": curve,
           "first_layer_patch_success_above_half": int(above[0]) if above.size else None,
           "peak_layer": peak,
           "peak_patch_success_ci": ci(succ[:, peak]) if flip else None,
           "ceiling_layer_success_ci": ci(succ[:, nl - 1]) if flip else None,
           "trajectory_commitment_median": commit.median,
           "trajectory_never_diverged_rate": round(commit.never_diverged_rate, 4),
           "verdict": (
               f"{len(flip)} of {n} cases have disagreeing baselines and carry the causal "
               f"signal. First layer where patch success clears 0.5: "
               f"{int(above[0]) if above.size else None}; peak at layer {peak}; the trajectory "
               f"commitment median (correlational) is {commit.median}. Judge the causal depth "
               f"against the layer-{nl - 1} ceiling cell, which is what fully-effective looks "
               f"like on this lane.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps({k: out[k] for k in out if k != "per_layer"}, indent=2))


if __name__ == "__main__":
    main()
