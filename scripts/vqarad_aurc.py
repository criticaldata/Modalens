#!/usr/bin/env python3
"""VQA-RAD abstention / AURC (#249; mirrors OmniMedVQA #187 / MIMIC #161). Cache-based.

Correctness = the concordant logit-lens yes/no prediction vs ground truth. Two confidence
signals for grounded-abstention: the max-prob confidence baseline, and the image-ignoring
probe's out-of-fold P(grounded) at a FIXED pre-registered layer (abstain when the model likely
ignored the image). The layer is never selected on this data — the in-sample argmax was the
#263 review bug (same pattern as #235/#214/#213); like run_mimic_aurc.py we pin the layer a
priori instead. AURC = area under the risk-coverage curve; lower is better.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from modalens.datasets.vqarad import _normalize_question
from modalens.eval import aurc
from modalens.probe import fit_layer_probes
from modalens.residual_dtype import load_residual_float32
from modalens.trajectory import analyze_case, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_aurc")
LABELS = ["yes", "no"]
PROBE_LAYER = 20  # the layer MIMIC's AURC (#161) fixed a priori for the same MedGemma-27B
raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}
def qid(c): return c[len("vqarad-"):].rsplit("-", 1)[0]


def swap_group(c):
    """build_manifest's patient_id: partners are two raw rows sharing one normalized question."""
    q = _normalize_question(raw[qid(c)]["question"])
    return "vqarad-question-" + hashlib.sha256(q.encode()).hexdigest()[:16]


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def oof_proba_all(resid, y, groups, nl, k=5, seed=0):
    """Out-of-fold P(grounded) for every layer at once (fit_layer_probes once per fold)."""
    uniq = np.array(sorted(set(groups.tolist())))
    np.random.default_rng(seed).shuffle(uniq)
    fold = np.array([{g: i % k for i, g in enumerate(uniq)}[g] for g in groups])
    P = np.zeros((len(y), nl))
    for f in range(k):
        tr = fold != f
        te = np.where(fold == f)[0]
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            continue
        probes = fit_layer_probes(resid[tr], y[tr])
        for L in range(nl):
            P[te, L] = probes.probes[L].predict_proba(resid[te, L, :])
    return P


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    resid = load_residual_float32(CACHE)
    n, nl = con.shape[0], con.shape[1]
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    probs = con[:, -1, :] if not as_logits else softmax(con[:, -1, :])

    gt = np.array([str(raw[qid(c)]["answer"]).strip().lower() for c in cids])
    pred = np.array([LABELS[int(p.argmax())] for p in probs])
    correct = (pred == gt).astype(int)
    max_prob = probs.max(-1)

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    y = (~np.array([t.image_ignoring for t in traj])).astype(int)  # 1 = grounded
    groups = np.array([swap_group(c) for c in cids])
    counts = np.unique(groups, return_counts=True)[1]
    assert len(counts) == n // 2 and (counts == 2).all(), \
        "each swap group must be exactly one yes/no pair"

    # probe confidence = OOF P(grounded) at the fixed layer; the full per-layer OOF curve is
    # reported by the lane analysis (#258), never used here for selection
    P = oof_proba_all(resid, y, groups, nl)
    probe_conf = P[:, PROBE_LAYER]

    out = {
        "model": str(d["model_name"]), "revision": str(d["model_revision"]), "n": n,
        "concordant_accuracy": round(float(correct.mean()), 4),
        "aurc_max_prob_baseline": round(float(aurc(max_prob, correct)), 4),
        "aurc_probe_grounded": round(float(aurc(probe_conf, correct)), 4),
        "probe_layer": PROBE_LAYER,
        "note": "lower AURC is better; probe confidence = OOF P(grounded) at the fixed "
                "pre-registered layer (MIMIC #161's, same model), not selected on this data",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
