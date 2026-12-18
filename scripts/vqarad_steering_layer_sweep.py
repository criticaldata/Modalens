#!/usr/bin/env python3
"""VQA-RAD per-layer steering efficacy sweep (#345; mirrors MIMIC EXP-M39 #94).

Is the commitment layer actually the best place to intervene, or did the lane guess a plausible
one? Same "look at the image" direction as #248 -- diff-of-means(grounded - image-ignoring) over
the cached all-layer residual -- rebuilt at EVERY decoder layer and injected at that layer alone
with the usual last-token residual-add hook. Read off against the intervention layer: flip rate
among the image-ignoring cases, and new-error rate among the already-correct cases.

Scale is norm-relative -- a multiple of the MEDIAN residual norm at the injection layer. Residual
norms grow ~100x with depth here, so one absolute grid carried across layers is a huge perturbation
early and a rounding error late; it guarantees a 0% flip and reads as "steering does nothing". That
trap is exactly what #94's --scales-relative exists for. A magnitude-matched random unit direction
runs at every layer as the null.

The #263 lane steers at layer 40, not at a commitment layer: the ignoring-commitment recipe
degenerates on grounded VQA-RAD (the image-ignoring cases mostly diverge and stay apart, so their
commitment layer clamps to the output, where the direction is negligible). Layer 40 is therefore
the reference line this curve is judged against, and the argmax is the answer to whether it was the
right pick.

The cached float16 residuals overflow to inf around layers 50-56. Those layers are skipped and
named in the summary rather than steered along a direction full of inf.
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
from modalens.stats import bootstrap_ci
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_steering_layer_sweep")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
SCALES = [1.0, 2.0]  # multiples of the median residual norm AT the injection layer
LANE_LAYER = 40      # where #263 steers; the line the argmax is compared against
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = all 52 cases

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    # device_map="auto": no single GPU on the box has 54GB free, accelerate shards the 27B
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
def _predict(model, proc, inner, question, image, answer_ids, layer=None, vec=None):
    inputs = proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                      tokenize=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    handle = None
    if vec is not None:
        p = next(inner.layers[layer].parameters())
        v = torch.tensor(vec, dtype=p.dtype, device=p.device)
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, -1, :] = h[:, -1, :] + v
            return out
        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        # the model's own logits, NOT head(norm(hidden_states[-1])): the last hidden state is
        # already final-normed, so re-projecting norms twice and misreads near-tie answers (#382)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        return int(out.logits[0, -1][answer_ids].argmax())  # 0=yes, 1=no
    finally:
        if handle is not None:
            handle.remove()


def rate(values):
    """Per-case 0/1 outcomes -> point estimate + bootstrap 95% CI. n=52 is a hard ceiling (#268),
    so no rate on this lane is reported without its band."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return None
    c = bootstrap_ci(v, seed=0)
    return {"rate": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
            "n": int(v.size)}


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    X = load_residual_float32(CACHE)
    nl = X.shape[1]
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(len(cids))]
    ignoring = np.array([t.image_ignoring for t in traj])

    # Directions come from the full cache even under VQARAD_LIMIT, so a smoke run steers along the
    # real direction and a 2-case subset can't collapse the diff-of-means to one class.
    finite = np.isfinite(X).all(axis=(0, 2))
    norms = {li: float(np.median(np.linalg.norm(X[:, li, :], axis=-1)))
             for li in range(nl) if finite[li]}
    usable = [li for li in range(nl) if norms.get(li, 0.0) > 0]
    skipped = [li for li in range(nl) if li not in set(usable)]
    rnd = random_unit_direction(X.shape[-1], seed=0).unit.astype(np.float32)  # one draw, swept
    dom = {li: difference_of_means_direction(X[:, li, :], ignoring).unit.astype(np.float32)
           for li in usable}
    dirs = {li: {"dom": dom[li], "random": rnd} for li in usable}

    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    info = {p.case_id: (p.concordant_image_id, p.report) for p in pairs}

    model, proc, inner = _load(str(d["model_name"]))
    aids = _answer_ids(proc)
    run_ids = cids[:LIMIT] if LIMIT else cids
    images = {c: Image.open(info[c][0]).convert("RGB") for c in run_ids}

    def run(layer, vec):
        return np.array([_predict(model, proc, inner, info[c][1], images[c], aids,
                                  layer=layer, vec=vec) for c in run_ids])

    base = run(None, None)
    gt = np.array([0 if str(raw[qid(c)]["answer"]).strip().lower() == "yes" else 1
                   for c in run_ids])
    ign = ignoring[:len(run_ids)]
    correct0 = base == gt

    preds, curve = {}, []
    for li in usable:
        row = {"layer": li, "median_residual_norm": round(float(norms[li]), 2)}
        for name, unit in dirs[li].items():
            for s in SCALES:
                p = run(li, (s * norms[li] * unit).astype(np.float32))
                preds[(li, name, s)] = p
                row[f"{name}_s{s}"] = {
                    "flip_among_ignoring": rate(p[ign] != base[ign]),
                    "new_error_among_correct": rate(p[correct0] != gt[correct0]),
                }
        curve.append(row)

    def dom_flip(row, s):
        r = row[f"dom_s{s}"]["flip_among_ignoring"]
        return r["rate"] if r else 0.0

    best = max(((r, s) for r in curve for s in SCALES), key=lambda k: dom_flip(*k))
    lane = next((r for r in curve if r["layer"] == LANE_LAYER), None)

    out = {"model": str(d["model_name"]), "revision": REV, "n": len(run_ids), "n_layers": nl,
           "layers_swept": usable, "layers_skipped_nonfinite": skipped,
           "scales_are_multiples_of_median_residual_norm_at_layer": SCALES,
           "n_ignoring": int(ign.sum()), "n_correct_baseline": int(correct0.sum()),
           "baseline_accuracy": round(float(correct0.mean()), 4),
           "argmax_layer": best[0]["layer"], "argmax_scale": best[1],
           "argmax_dom": best[0][f"dom_s{best[1]}"],
           "lane_layer": LANE_LAYER, "lane_layer_row": lane,
           "lane_layer_note": "#263 steers at 40 because the ignoring-commitment recipe "
                              "degenerates on grounded VQA-RAD (commitment clamps to the output)",
           "nonfinite_note": f"layers {skipped} hold inf in the float16 cache and were not steered",
           "per_layer": curve}
    rows = [{"case_id": c, "gt": LABELS[int(gt[i])], "baseline": LABELS[int(base[i])],
             "image_ignoring": bool(ign[i]), "baseline_correct": bool(correct0[i]),
             "steered": {f"{name}_s{s}": [LABELS[int(preds[(li, name, s)][i])] for li in usable]
                         for name in ("dom", "random") for s in SCALES}}
            for i, c in enumerate(run_ids)]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_layer"}, indent=2))


if __name__ == "__main__":
    main()
