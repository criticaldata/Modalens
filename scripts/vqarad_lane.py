#!/usr/bin/env python3
"""VQA-RAD experiment lane, cache-based analyses over the 52-case logit-lens pilot.

One correct pass over vqarad_logit_full.npz, applying the lessons from the OmniMedVQA lane so
we don't reintroduce the #241 / leakage bugs:
  - commitment via partition_commitment (never-diverged layer-0 sentinels excluded, #241)
  - the probe uses patient-grouped CV (patient_id = swap-group id) with a matched shuffled null,
    reported as the whole out-of-fold per-layer curve (no layer picked on its own test score)

Covers: #260 per-category breakdown (body-part / question-type), #253 flip audit,
#258 probe learning curve, #257 seed/subsample stability. VQA-RAD is the *grounded* regime
(cross-case swap; ~62% of pairs flip), the opposite of OmniMedVQA, so the image-ignoring class
is the minority here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from modalens.datasets.vqarad import JSON_NAME, _normalize_question
from modalens.probe import fit_layer_probes
from modalens.residual_dtype import load_residual_float32
from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

# Defaults are the brev-box layout the committed records were produced under (#458): the bare
# invocation and the VQARAD_CACHE form both still resolve to the same paths. The extra knobs let
# slurm/68-vqarad-uncalled-drivers-458.sh run the recorded invocation on ORCD without editing paths.
RAW_ROOT = Path(os.environ.get("VQARAD_RAW_ROOT", "/data/DATASETS/VQA-RAD"))
CACHE = Path(os.environ.get("VQARAD_CACHE", str(RAW_ROOT / "vqarad_logit_full.npz")))
OUT = Path(os.environ.get("VQARAD_OUT", "/data/PROJECTS/modalens/outputs/vqarad_lane"))


def bacc(y, pr):
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None
    return round(float(((pr[y == 1] == 1).mean() + (pr[y == 0] == 0).mean()) / 2), 3)


def _pred(probes, L, idx, resid):
    return (probes.probes[L].predict_proba(resid[idx, L, :]) >= 0.5).astype(int)


def grouped_kfold_oof(resid, y, groups, nl, k=5, seed=0):
    uniq = np.array(sorted(set(groups.tolist())))
    np.random.default_rng(seed).shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    oof = np.zeros((len(y), nl), int)
    for f in range(k):
        tr = fold != f
        te_i = np.where(fold == f)[0]
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            continue
        probes = fit_layer_probes(resid[tr], y[tr])
        for L in range(nl):
            oof[te_i, L] = _pred(probes, L, te_i, resid)
    return oof


def probe_curve(resid, y, groups, nl, seed=0):
    """Out-of-fold per-layer balanced-acc curve + matched shuffled-label null (min/median/max)."""
    oof = grouped_kfold_oof(resid, y, groups, nl, seed=seed)
    real = [bacc(y, oof[:, L]) for L in range(nl)]
    yn = np.random.default_rng(seed).permutation(y)
    oofn = grouped_kfold_oof(resid, yn, groups, nl, seed=seed)
    nul = [bacc(y, oofn[:, L]) for L in range(nl)]
    rv = [x for x in real if x is not None]
    nv = [x for x in nul if x is not None]
    return {"oof_min": min(rv) if rv else None, "oof_median": round(float(np.median(rv)), 3) if rv else None,
            "oof_max": max(rv) if rv else None,
            "null_median": round(float(np.median(nv)), 3) if nv else None,
            "by_layer": real}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=CACHE,
                    help="ReadoutStore .npz to analyse (default: $VQARAD_CACHE, else the 52-case "
                         "logit-lens store beside the raw release)")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT,
                    help=f"directory holding '{JSON_NAME}' (default: $VQARAD_RAW_ROOT)")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="directory for analysis.json and flip_audit.json (default: $VQARAD_OUT)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cache, raw_json, out = args.cache, args.raw_root / JSON_NAME, args.out
    d = np.load(cache, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    resid = load_residual_float32(cache)
    n = len(cids)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)

    # categories by qid (case_id == vqarad-<qid>-<digest>)
    raw = {str(r["qid"]): r for r in json.loads(raw_json.read_text())}
    def qid_of(cid): return cid[len("vqarad-"):].rsplit("-", 1)[0]
    organ = np.array([str(raw[qid_of(c)].get("image_organ", "?")).upper() for c in cids])
    qtype = np.array([str(raw[qid_of(c)].get("question_type", "?")).upper() for c in cids])

    # CV groups = the swap-group id build_manifest hashes into patient_id. Counterfactual partners
    # come from two DIFFERENT raw rows (two qids) sharing one normalized question, so grouping by
    # qid gave 52 singleton groups == ungrouped CV, the #235/#241 leakage mechanism (#263 review).
    def swap_group(cid):
        q = _normalize_question(raw[qid_of(cid)]["question"])
        return "vqarad-question-" + hashlib.sha256(q.encode()).hexdigest()[:16]
    groups = np.array([swap_group(c) for c in cids])
    counts = np.unique(groups, return_counts=True)[1]
    assert len(counts) == len(cids) // 2 and (counts == 2).all(), \
        "each swap group must be exactly one yes/no pair"

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ign = np.array([t.image_ignoring for t in traj])
    nl = traj[0].n_layers
    flip = np.array([int(con[i, -1].argmax()) != int(dis[i, -1].argmax()) for i in range(n)])
    y = (~ign).astype(int)  # 1 = grounded (majority here)

    part = partition_commitment(traj)
    pooled = {
        "n": n, "as_logits": bool(as_logits),
        "flip_rate": round(float(flip.mean()), 4),
        "image_ignoring_rate": round(float(ign.mean()), 4),
        "n_grounded": int(y.sum()),
        "never_diverged_rate": round(part.never_diverged_rate, 4),
        "median_commitment_layer_diverged_only": part.median,
        "probe": probe_curve(resid, y, groups, nl),
    }

    # #260 per-category breakdown
    def by(labels):
        out = {}
        for g in sorted(set(labels.tolist())):
            m = labels == g
            idx = np.where(m)[0]
            p = partition_commitment([traj[i] for i in idx])
            gy = y[m]
            probe = (probe_curve(resid[m], gy, groups[m], nl)
                     if gy.sum() >= 5 and (gy == 0).sum() >= 5 else None)
            out[g] = {"n": int(m.sum()), "flip_rate": round(float(flip[m].mean()), 4),
                      "image_ignoring_rate": round(float(ign[m].mean()), 4),
                      "never_diverged_rate": round(p.never_diverged_rate, 4),
                      "median_commitment_layer_diverged_only": p.median,
                      "probe_oof_median": (probe["oof_median"] if probe else None),
                      "underpowered": int(m.sum()) < 20}
        return out

    # #258 learning curve: grouped CV, train on an increasing fraction of groups
    def learning_curve():
        uniq = np.array(sorted(set(groups.tolist())))
        np.random.default_rng(0).shuffle(uniq)
        out = {}
        for frac in (0.25, 0.5, 0.75, 1.0):
            keep = set(uniq[: max(2, round(frac * len(uniq)))])
            m = np.array([g in keep for g in groups])
            pc = probe_curve(resid[m], y[m], groups[m], nl) if y[m].sum() >= 3 else None
            out[f"{frac:.2f}"] = {"n_groups": len(keep), "n_cases": int(m.sum()),
                                  "oof_median": pc["oof_median"] if pc else None}
        return out

    # #257 stability: resample groups (80%) across seeds; commitment median + probe median
    def stability(seeds=30, frac=0.8):
        uniq = np.array(sorted(set(groups.tolist())))
        med_c, med_p = [], []
        for s in range(seeds):
            rng = np.random.default_rng(s)
            keep = set(rng.choice(uniq, size=max(2, round(frac * len(uniq))), replace=False))
            m = np.array([g in keep for g in groups])
            pc = partition_commitment([traj[i] for i in range(n) if m[i]])
            if pc.median is not None:
                med_c.append(pc.median)
            probe = probe_curve(resid[m], y[m], groups[m], nl, seed=s)
            if probe["oof_median"] is not None:
                med_p.append(probe["oof_median"])
        def band(v):
            return {"median": round(float(np.median(v)), 2), "iqr": [round(float(np.percentile(v, 25)), 2),
                    round(float(np.percentile(v, 75)), 2)]} if v else None
        return {"commitment_layer": band(med_c), "probe_oof_median": band(med_p),
                "probe_frac_above_chance": round(float(np.mean([p > 0.5 for p in med_p])), 3) if med_p else None}

    out.mkdir(parents=True, exist_ok=True)
    analysis = {
        "source_cache": str(cache), "model": str(d["model_name"]), "revision": str(d["model_revision"]),
        "readout": str(d["readout_method"]), "answer_labels": [str(x) for x in d["answer_labels"]],
        "note": "52-case logit-lens pilot; VQA-RAD cross-case swap (grounded regime). Scale-up is #254.",
        "pooled": pooled,
        "per_body_part_260": by(organ),
        "per_question_type_260": by(qtype),
        "probe_learning_curve_258": learning_curve(),
        "stability_257": stability(),
    }
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")

    # #253 flip audit, per-case
    audit = [{"case_id": cids[i], "organ": organ[i], "question_type": qtype[i],
              "question": str(raw[qid_of(cids[i])]["question"]),
              "flip": bool(flip[i]), "image_ignoring": bool(ign[i]),
              "commitment_layer": traj[i].commitment_layer, "never_diverged": bool(traj[i].never_diverged),
              "gt_answer": str(raw[qid_of(cids[i])]["answer"])} for i in range(n)]
    (out / "flip_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: analysis[k] for k in ("pooled", "per_body_part_260", "per_question_type_260",
                                               "probe_learning_curve_258", "stability_257")}, indent=2))


if __name__ == "__main__":
    main()
