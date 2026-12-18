#!/usr/bin/env python3
"""VQA-RAD difference-of-means steering (#248) + random-direction null (CT-01 #251 part 2).

Real forward-pass intervention (same pattern as run_slake_steering.py / OmniMedVQA #186): a hook
adds a steering vector to the last-token residual at the chosen layer, then the model is re-run.
The "look at image" direction is diff-of-means(grounded - ignoring) at the median commitment
layer among the image-ignoring cases; we measure how often it flips the ignoring cases and how
much it degrades already-correct cases, vs a magnitude-matched random unit direction.

Note the regime: VQA-RAD is grounded, so only ~20/52 cases ignore the image — this asks whether
we can push those few toward using it. The random null doubles as the CT-01 steering control.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.controls import random_unit_direction
from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import free_max_memory, messages_for
from modalens.residual_dtype import load_residual_float32
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_steering")
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
SCALES = [1.0, 2.0, 4.0]
raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV, dtype=torch.bfloat16, device_map="auto", max_memory=free_max_memory())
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
        return int(logits[answer_ids].argmax())  # 0=yes, 1=no
    finally:
        if handle is not None:
            handle.remove()


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    X = load_residual_float32(CACHE)
    n, nl = X.shape[0], X.shape[1]
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ignoring = np.array([t.image_ignoring for t in traj])
    # The ignoring-commitment recipe (SLAKE/OmniMedVQA) degenerates on grounded VQA-RAD: the
    # image-ignoring cases mostly diverge-and-stay-apart, so their commitment "layer" clamps to
    # the output (nl-1), where the diff-of-means magnitude is negligible and nothing moves. And
    # the cached float16 residuals overflow to inf at layers ~50-56. So we steer at layer 40 — the
    # deepest layer with a reliable, strong direction (dom_norm ~3480, comparable to OmniMedVQA's
    # 3800 at its layer 45, ~65% depth). recipe_layer is recorded for transparency.
    ign_part = partition_commitment([t for t in traj if t.image_ignoring])
    recipe_layer = min(round(ign_part.median) if ign_part.median is not None else nl - 1, nl - 1)
    layer = 40

    dom = difference_of_means_direction(X[:, layer, :], ignoring)
    dom_norm = float(np.linalg.norm(dom.raw))
    rnd = (random_unit_direction(X.shape[-1], seed=0).unit * dom_norm).astype(np.float32)

    # inputs per case (concordant image + question)
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    info = {p.case_id: (p.concordant_image_id, p.report) for p in pairs}
    gt = np.array([0 if str(raw[qid(c)]["answer"]).strip().lower() == "yes" else 1 for c in cids])

    model, proc, inner, norm, head = _load(str(d["model_name"]))
    aids = _answer_ids(proc)

    def run(vec):
        preds = np.empty(n, int)
        for i, c in enumerate(cids):
            img_path, q = info[c]
            preds[i] = _predict(model, proc, inner, norm, head, q, Image.open(img_path).convert("RGB"),
                                aids, layer=layer, vec=(None if vec is None else vec))
        return preds

    base = run(None)
    correct0 = base == gt
    ign_mask = ignoring
    res = {"layer": layer, "recipe_layer_degenerate": recipe_layer, "n": n,
           "n_ignoring": int(ign_mask.sum()), "n_correct_baseline": int(correct0.sum()),
           "dom_norm": round(dom_norm, 2), "baseline_accuracy": round(float(correct0.mean()), 4),
           "steering_diff_of_means": [], "null_random_direction": []}
    for label, direction in (("steering_diff_of_means", dom.raw.astype(np.float32)),
                             ("null_random_direction", rnd)):
        for s in SCALES:
            p = run((s * direction).astype(np.float32))
            flip_ign = float((p[ign_mask] != base[ign_mask]).mean()) if ign_mask.any() else None
            degr = float((p[correct0] != gt[correct0]).mean()) if correct0.any() else None
            res[label].append({"scale": s, "flip_among_ignoring": round(flip_ign, 4) if flip_ign is not None else None,
                               "degradation": round(degr, 4) if degr is not None else None})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"model": str(d["model_name"]), "revision": REV, **res}, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
