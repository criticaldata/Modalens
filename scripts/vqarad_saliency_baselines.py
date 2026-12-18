#!/usr/bin/env python3
"""VQA-RAD saliency baselines vs the internal probe (#346; mirrors MIMIC EXP-M40 #95).

Does the probe earn its complexity? Three deferral signals, same 52 cases, same correctness label,
one risk-coverage axis:

  * attention_image_mass -- attention weight from the last token to the <image_soft_token> key
    positions (id 262144), summed over image tokens, averaged over heads then over all layers.
    Eager attention + output_attentions=True. The cheapest "is it even looking at the image" proxy.
  * input_gradient -- L2 norm of d(predicted answer logit)/d(pixel_values), one backward pass per
    case. Needs grad, so that pass is deliberately NOT under inference_mode.
  * probe_p_grounded -- out-of-fold P(grounded) from the image-ignoring probe at layer 20, the
    layer MIMIC #161 pinned a priori for this same MedGemma-27B. Pinned, never argmaxed in sample
    (that was the #263 review bug).

All three are keep-confidence: higher = answer, lower = defer. Correctness is the concordant
logit-lens yes/no readout vs the raw VQA-RAD answer, so the probe and the two baselines are scored
against the identical target. AURC is tie-averaged -- equal confidences have no defined order, so
the risk at those coverages is the expectation over their permutations -- and each AURC carries a
percentile bootstrap 95% CI over cases, as does the paired probe-minus-baseline delta.

n=52 is the leakage-safe ceiling for this lane (#268: only 32 image-decisive questions exist, and
#338 puts the loosest dedup at ~66), so read the CIs, not the point estimates.

Probe CV folds are grouped on the swap group -- the two raw rows sharing one normalized question --
recomputed from build_manifest's patient_id rule. Grouping on qid instead is a no-op that leaves a
case's own partner in its training fold and inflates the probe (#263).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.eval import aurc
from modalens.pairing import build_pairs
from modalens.probe import fit_layer_probes
from modalens.render import messages_for
from modalens.residual_dtype import load_residual_float32
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_saliency_baselines")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
PROBE_LAYER = 20  # pinned from MIMIC #161, same model; not selected on this data
IMAGE_TOKEN_ID = 262144
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = all 52 cases

raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def swap_group(c):
    """build_manifest's patient_id: partners are two raw rows sharing one normalized question."""
    q = V._normalize_question(raw[qid(c)]["question"])
    return "vqarad-question-" + hashlib.sha256(q.encode()).hexdigest()[:16]


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _aurc(conf, correct):
    """Tie-averaged AURC. Within a block of equal confidence the ranking is arbitrary, so use the
    expected cumulative-correct count; risk is linear in it at fixed coverage, so this is exact."""
    order = np.argsort(-conf, kind="mergesort")
    c, s = conf[order], correct[order].astype(float)
    cum = np.empty(s.size)
    base = i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and c[j + 1] == c[i]:
            j += 1
        m = j - i + 1
        hit = s[i:j + 1].sum()
        cum[i:j + 1] = base + np.arange(1, m + 1) * hit / m
        base += hit
        i = j + 1
    value = float(np.mean(1.0 - cum / np.arange(1, s.size + 1)))
    if np.unique(c).size == c.size:
        assert abs(value - aurc(conf, correct)) < 1e-9  # no ties -> must match modalens.eval
    return value


def boot_aurc(conf, correct, other=None, seed=0):
    """Bootstrap over cases. With `other`, the paired AURC(other) - AURC(conf); >0 = conf wins."""
    def stat(sample):
        i = sample.astype(int)
        v = _aurc(conf[i], correct[i])
        return v if other is None else _aurc(other[i], correct[i]) - v
    return bootstrap_ci(np.arange(conf.size, dtype=float), statistic=stat, seed=seed)


def oof_proba(resid, y, groups, layer, k=5, seed=0):
    """Out-of-fold P(grounded) at one layer, folds grouped on the swap group."""
    uniq = np.array(sorted(set(groups.tolist())))
    np.random.default_rng(seed).shuffle(uniq)
    fold = np.array([{g: i % k for i, g in enumerate(uniq)}[g] for g in groups])
    p = np.zeros(len(y))
    for f in range(k):
        tr = fold != f
        te = np.where(fold == f)[0]
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            continue
        probes = fit_layer_probes(resid[tr], y[tr])
        p[te] = probes.probes[layer].predict_proba(resid[te, layer, :])
    return p


def _free_max_memory(headroom=0.75):
    """Per-GPU caps from ACTUAL free memory, for accelerate's max_memory.

    device_map="auto" alone sizes from each card's TOTAL memory, so on a shared box it packs the
    model onto the first GPUs and collides with whatever else is resident -- which is exactly how
    this arm OOMed at ~45GB on a card already holding another user's 33GB job. Sizing from
    mem_get_info's free figure (keeping `headroom` of it for activations and the backward graph)
    makes it spread across every visible card instead.
    """
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    # the 27B does not fit on one card here, so shard it -- but cap each shard by real free memory
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=_free_max_memory(),
        # eager ONLY in the text decoder: that is where the image-token attention mass is read.
        # Forcing it globally also puts the SigLIP tower on eager, which materializes a
        # (heads x patches x patches) softmax per layer and OOMs before the LM is even reached.
        attn_implementation={"text_config": "eager", "vision_config": "sdpa"})
    model.eval()
    model.requires_grad_(False)  # only pixel_values carries grad; keeps the backward pass cheap
    return model, proc


def _answer_ids(proc):
    ids = []
    for a in ("yes", "no"):
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


def _inputs(model, proc, question, image):
    return proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                    tokenize=True, return_dict=True, return_tensors="pt").to(model.device)


@torch.inference_mode()
def attention_mass(model, proc, question, image, answer_ids):
    """Last-token attention mass on the image tokens, averaged over heads and layers."""
    inputs = _inputs(model, proc, question, image)
    # the model's own logits, NOT head(norm(hidden_states[-1])): the last hidden state is already
    # final-normed, so re-projecting norms twice and misreads ~35% of near-tie answers (#382)
    out = model(**inputs, output_attentions=True, use_cache=False, logits_to_keep=1)
    img = inputs["input_ids"][0] == IMAGE_TOKEN_ID
    per_layer = [float(a[0, :, -1, :].float()[:, img].sum(-1).mean()) for a in out.attentions]
    mass = float(np.mean(per_layer))
    return mass, int(out.logits[0, -1][answer_ids].argmax()), int(img.sum())


def input_gradient(model, proc, question, image, answer_ids, pred):
    """L2 norm of the predicted answer logit's gradient w.r.t. the raw image pixels."""
    inputs = _inputs(model, proc, question, image)
    px = inputs["pixel_values"].detach().requires_grad_(True)
    inputs["pixel_values"] = px
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    logit = out.logits[0, -1, answer_ids[pred]]
    g, = torch.autograd.grad(logit, px)
    return float(g.float().pow(2).sum().sqrt())


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    resid = load_residual_float32(CACHE)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    if LIMIT:
        cids = cids[:LIMIT]
    n = len(cids)

    probs = softmax(con[:n, -1, :]) if as_logits else con[:n, -1, :]
    gt = np.array([str(raw[qid(c)]["answer"]).strip().lower() for c in cids])
    readout = np.array([LABELS[int(p.argmax())] for p in probs])
    correct = (readout == gt).astype(int)

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    y = (~np.array([t.image_ignoring for t in traj])).astype(int)  # 1 = grounded
    groups = np.array([swap_group(c) for c in cids])
    if LIMIT is None:
        assert len(set(groups.tolist())) == n // 2, "swap grouping collapsed; check build_manifest"
    probe_conf = oof_proba(resid[:n], y, groups, PROBE_LAYER)

    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    info = {p.case_id: (p.concordant_image_id, p.report) for p in pairs}

    model, proc = _load(MODEL)
    aids = _answer_ids(proc)

    att, grad, n_img = np.empty(n), np.empty(n), np.empty(n, int)
    fwd = []
    for i, c in enumerate(cids):
        img_path, q = info[c]
        image = Image.open(img_path).convert("RGB")
        att[i], p_fwd, n_img[i] = attention_mass(model, proc, q, image, aids)
        grad[i] = input_gradient(model, proc, q, image, aids, p_fwd)
        fwd.append(LABELS[p_fwd])

    signals = {"attention_image_mass": att, "input_gradient": grad, "probe_p_grounded": probe_conf}
    results = {}
    for name, conf in signals.items():
        ci = boot_aurc(conf, correct)
        results[name] = {"aurc": round(ci.point, 4), "ci95": [round(ci.low, 4), round(ci.high, 4)]}

    deltas = {}
    for name in ("attention_image_mass", "input_gradient"):
        ci = boot_aurc(probe_conf, correct, other=signals[name])
        deltas[name] = {"aurc_gain_over_baseline": round(ci.point, 4),
                        "ci95": [round(ci.low, 4), round(ci.high, 4)]}

    beats = all(results["probe_p_grounded"]["aurc"] < results[k]["aurc"] for k in deltas)
    beats_ci = all(v["ci95"][0] > 0 for v in deltas.values())
    verdict = "probe beats both cheap baselines" if beats else "probe does NOT beat both baselines"
    verdict += (" and the paired 95% CIs exclude zero" if beats_ci else
                f"; the paired 95% CIs include zero, so the lane cannot separate them at n={n}")

    out = {"model": MODEL, "revision": REV, "cache_revision": str(d["model_revision"]), "n": n,
           "probe_layer": PROBE_LAYER,
           "concordant_accuracy": round(float(correct.mean()), 4),
           "grounded_rate": round(float(y.mean()), 4),
           "readout_forward_agreement": round(float(np.mean(np.array(fwd) == readout)), 4),
           "mean_image_tokens": int(n_img.mean()),
           "aurc": results, "probe_vs_baseline": deltas,
           "probe_beats_baselines": bool(beats), "probe_beats_baselines_95ci": bool(beats_ci),
           "verdict": verdict,
           "note": "lower AURC is better; AURC is tie-averaged and every interval is a percentile "
                   "bootstrap over cases. Probe confidence = OOF P(grounded) at the pinned layer "
                   "(MIMIC #161's, same model), CV grouped on the swap group, never layer-selected "
                   "on this data."}

    rows = [{"case_id": cids[i], "gt": gt[i], "readout_pred": readout[i], "forward_pred": fwd[i],
             "correct": int(correct[i]), "grounded": int(y[i]), "n_image_tokens": int(n_img[i]),
             "attention_image_mass": round(float(att[i]), 6),
             "input_gradient": round(float(grad[i]), 6),
             "probe_p_grounded": round(float(probe_conf[i]), 6)} for i in range(n)]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
