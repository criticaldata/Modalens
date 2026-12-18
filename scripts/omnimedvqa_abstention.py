#!/usr/bin/env python3
"""OmniMedVQA abstention regime sweep (#299, arm 8 of 10; mirrors MIMIC #271). Cache-only, no GPU.

Selective prediction over the cached 427-pair lane: rank cases by a confidence signal, answer the
most confident fraction and defer the rest, then report the error rate among the answered
(risk-coverage / AURC, lower is better). Two signals — max-softmax over the concordant final-layer
readout, and the image-ignoring probe's out-of-fold P(grounded), i.e. abstain where the model
likely ignored the image — plus a matched shuffled-label null for the probe.

Two failure modes this arm is written around:
  * CV is grouped on the SWAP GROUP (``Case.patient_id``: normalized question + option set), never
    on ``question_id``. question_id is unique per row, so grouping on it is ungrouped CV and a
    case's counterfactual partner trains the probe that scores it — the #263 finding on VQA-RAD.
  * the probe layer is PINNED a priori to 45, the lane's commitment layer (#158/#231). Nothing
    here argmaxes a layer on this data (#214/#235).

The answer space is the 4-way MCQ letter, so chance accuracy is 0.25 and chance risk 0.75; every
rate is reported with its chance-adjusted twin. n is a hard ceiling — arm 5 (#296) showed 427
admissible pairs is the entire release and only ~33 of them are grounded — so per_case.json carries
the confidence, correctness and swap group of every case for a (group) bootstrap CI later.
"""
import json
from pathlib import Path

import numpy as np

from modalens.datasets.omnimedvqa import _item_to_case
from modalens.datasets.omnimedvqa_cache import (
    CORRECTED_READOUT_STORE as CACHE,
)
from modalens.datasets.omnimedvqa_cache import (
    LEGACY_CACHE,
    load_omnimedvqa_cache,
)
from modalens.eval import risk_coverage_curve
from modalens.probe import LogisticProbe
from modalens.trajectory import analyze_case, softmax

ROOT = Path("/data/PROJECTS/modalens")
QA_DIR = ROOT / "data/omnimedvqa/extracted/OmniMedVQA/QA_information"
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_abstention")
LETTERS = ["A", "B", "C", "D"]
CHANCE = 0.25                 # 4-way MCQ; this lane is not yes/no, do not assume 0.5
CHANCE_RISK = 1.0 - CHANCE    # error rate of a chance answerer, the reference for every risk cell
PROBE_LAYER = 45              # lane commitment layer, fixed before touching this data
K_FOLDS = 5
COVERAGES = (0.2, 0.4, 0.6, 0.8, 1.0)
RISKS = (0.1, 0.2, 0.3)


def swap_group_map():
    """question_id -> the adapter's swap-group id (Case.patient_id), the only valid CV group."""
    m = {}
    for fp in sorted(QA_DIR.glob("*/*.json")):
        with open(fp) as f:
            for item in json.load(f):
                case = _item_to_case(item)
                if case is not None:
                    m[str(item["question_id"])] = case.patient_id
    return m


def risk_coverage(conf, correct):
    """Risk-coverage curve with ties averaged.

    ``risk_coverage_curve`` orders equal confidences by argsort, which is arbitrary, so a signal
    with a plateau gets a risk that depends on case order. Inside a block of equal confidence we
    replace the cumulative-correct count by its linear interpolation between the block's endpoints,
    which is exactly its expectation over the tied permutations; unique confidences are untouched.
    """
    rc = risk_coverage_curve(conf, correct)
    k = np.arange(1, rc.risk.size + 1)
    cum = k * (1.0 - rc.risk)  # cumulative correct in the curve's own descending-confidence order
    _, start, width = np.unique(np.sort(-np.asarray(conf, dtype=float)),
                                return_index=True, return_counts=True)
    for s, w in zip(start, width):
        head = cum[s - 1] if s else 0.0
        cum[s:s + w] = head + np.arange(1, w + 1) * (cum[s + w - 1] - head) / w
    return rc.coverage, 1.0 - cum / k


def report(conf, correct):
    cov, risk = risk_coverage(conf, correct)
    n = cov.size
    at_coverage = []
    for c in COVERAGES:
        i = min(n - 1, max(0, round(c * n) - 1))
        at_coverage.append({"coverage": c, "n_answered": i + 1,
                            "risk": round(float(risk[i]), 4),
                            "risk_vs_chance": round(float(risk[i] / CHANCE_RISK), 4)})
    at_risk = []
    for r in RISKS:
        reachable = cov[risk <= r]
        at_risk.append({"risk": r,
                        "coverage": round(float(reachable.max()), 4) if reachable.size else 0.0})
    a = float(risk.mean())
    return {"aurc": round(a, 4), "aurc_vs_chance": round(a / CHANCE_RISK, 4),
            "risk_at_coverage": at_coverage, "coverage_at_risk": at_risk}


def oof_p_grounded(X, y, groups, seed=0):
    """Out-of-fold P(grounded) at the pinned layer under swap-group-grouped k-fold."""
    uniq = np.array(sorted(set(groups.tolist())))
    np.random.default_rng(seed).shuffle(uniq)
    fold_of = {g: i % K_FOLDS for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    p = np.zeros(len(y))
    skipped = 0
    for f in range(K_FOLDS):
        tr, te = fold != f, fold == f
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            skipped += 1  # a fold whose train side lost a class; left at 0, counted in the summary
            continue
        # ponytail: one LogisticProbe at PROBE_LAYER, not fit_layer_probes — the layer is pinned,
        # the other 61 are never read and fitting them would cost 62x for nothing.
        p[te] = LogisticProbe().fit(X[tr], y[tr]).predict_proba(X[te])
    return p, fold, skipped


def main():
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    n = len(cids)
    as_logits = bool(d["as_logits"])

    gmap = swap_group_map()
    unmatched = [c for c in cids if c not in gmap]
    assert not unmatched, \
        f"{len(unmatched)} cached case_ids have no swap group, e.g. {unmatched[:3]}"
    groups = np.array([gmap[c] for c in cids])
    n_groups = len(set(groups.tolist()))
    # Every cached pair was built from a same-group counterfactual partner that is itself cached, so
    # honest groups hold >= 2 cases (#296 counted 40 groups over these 427). n_groups ~= n means we
    # grouped on a per-row id, which is ungrouped CV wearing a group's clothes (#263).
    assert n_groups <= n / 2, (
        f"swap groups ({n_groups}) are not materially fewer than cases ({n}); the grouping is a "
        "no-op and the probe would be scored with its own counterfactual partner in the train fold")

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    y = np.array([not t.image_ignoring for t in traj]).astype(int)  # 1 = grounded (the minority)

    probs = np.asarray(con[:, -1, :], dtype=float)
    if as_logits:
        probs = softmax(probs, axis=-1)
    pred = np.array([LETTERS[int(p.argmax())] for p in probs])
    gt = np.array([str(g).strip().upper() for g in d["gt_con"]])
    correct = (pred == gt).astype(int)
    max_softmax = probs.max(-1)

    X = np.nan_to_num(np.asarray(d["concordant_residual"][:, PROBE_LAYER, :], dtype=np.float32))
    probe, fold, skipped = oof_p_grounded(X, y, groups)
    null_y = np.random.default_rng(0).permutation(y)
    probe_null, _, skipped_null = oof_p_grounded(X, null_y, groups)

    acc = float(correct.mean())
    out = {
        "source_cache": d.source_readouts,
        "source_metadata": d.source_metadata,
        "model": str(d["model"]),
        "readout_is_logits": as_logits,
        "n": n,
        "n_swap_groups": n_groups,
        "n_grounded": int(y.sum()),
        "answer_space": LETTERS,
        "chance": CHANCE,
        "probe_layer": PROBE_LAYER,
        "probe_cv": {"folds": K_FOLDS,
                     "grouped_on": "swap group (normalized question + option set, Case.patient_id)",
                     # groups are round-robined, not size-balanced, and OmniMedVQA's are wildly
                     # uneven (Fundus dominates) -- so the per-fold n is part of the result
                     "fold_n": [int((fold == f).sum()) for f in range(K_FOLDS)],
                     "fold_n_grounded": [int(y[fold == f].sum()) for f in range(K_FOLDS)],
                     "folds_dropped_single_class": skipped,
                     "folds_dropped_single_class_null": skipped_null},
        "concordant_accuracy": round(acc, 4),
        "accuracy_above_chance": round((acc - CHANCE) / (1.0 - CHANCE), 4),
        "image_ignoring_rate": round(float(1.0 - y.mean()), 4),
        "signals": {
            "max_softmax": report(max_softmax, correct),
            "probe_p_grounded": report(probe, correct),
            "probe_shuffled_null": report(probe_null, correct),
        },
        "note": (
            f"Correctness is the concordant final-layer readout argmax vs gt_con over {LETTERS}; "
            f"chance accuracy {CHANCE}, chance risk {CHANCE_RISK}, so risk_vs_chance and "
            "aurc_vs_chance are the numbers to read, not the raw rate. Layer 45 was pinned before "
            "this run (the lane's commitment layer), never selected here. probe_shuffled_null is "
            "the same grouped CV on permuted labels, scored against the same correctness: the "
            "probe only means something if it beats it. n is the whole release (#296) and only "
            f"{int(y.sum())} cases are grounded, so read every cell with the CI computed from "
            "per_case.json, resampling swap groups rather than cases."
        ),
    }
    rows = [{"case_id": cids[i], "modality": str(d["modality"][i]), "swap_group": str(groups[i]),
             "fold": int(fold[i]), "gt": str(gt[i]), "pred": str(pred[i]),
             "correct": int(correct[i]), "grounded": int(y[i]),
             "max_softmax": round(float(max_softmax[i]), 6),
             "probe_p_grounded": round(float(probe[i]), 6),
             "probe_p_grounded_null": round(float(probe_null[i]), 6)} for i in range(n)]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
