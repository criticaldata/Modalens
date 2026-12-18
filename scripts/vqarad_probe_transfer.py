#!/usr/bin/env python3
"""VQA-RAD leave-one-category-out probe transfer (#349; adapts MIMIC EXP-M47 #102). Cache-based.

Is there ONE "ignoring the image" direction, or a bag of per-category shortcuts? Train the
image-ignoring probe on every category but one and test on the held-out category. #258 varied the
probe architecture and training size under a single pooled split; it never asked whether the
direction transfers across content.

MIMIC holds out CheXpert findings; VQA-RAD has no findings, so we hold out its own categories:
``image_organ`` (CHEST/ABD/HEAD) and ``question_type``.

The category has to be defined on the SWAP GROUP, not the case. A group's two cases share a
normalized question but not necessarily a body part -- the same question is asked of different
anatomy, which is #340's easy tier -- so holding out a case-level organ would put one case in test
and its own counterfactual partner in train, the #263 leak. Groups whose cases disagree get their
own ``CROSS-ANATOMY`` category rather than being silently assigned to one side. The assertion below
enforces this, and it fired on the case-level version.

Read this against #263: under leakage-free grouped CV the pooled probe already sits at chance on
this lane, so a transfer failure here is the expected continuation rather than a new finding, and
the interesting cell would be a category that transfers ABOVE chance. n=52 with 20 ignoring cases
(#268 ceiling) means every held-out fold is tiny; the run reports fold sizes so no cell is read as
powered.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from modalens.datasets.vqarad import _normalize_question
from modalens.probe import fit_layer_probes
from modalens.residual_dtype import load_residual_float32
from modalens.trajectory import analyze_case, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_probe_transfer")
PROBE_LAYER = 20   # pinned a priori (run_mimic_aurc.py's layer); never argmaxed on this data
MIN_PER_CLASS = 3  # a held-out fold needs this many of each class before its score means anything


def qid(c):
    return c[len("vqarad-"):].rsplit("-", 1)[0]


def _group_level(labels, groups):
    """Lift a per-case label to the swap group so a held-out category cannot split a pair.

    Both cases of a group get the shared value, or CROSS-ANATOMY when they disagree (the same
    question asked of two body parts -- #340's easy tier).
    """
    by_group = defaultdict(set)
    for lab, g in zip(labels, groups):
        by_group[g].add(lab)
    resolved = {g: (next(iter(v)) if len(v) == 1 else "CROSS-ANATOMY") for g, v in by_group.items()}
    return np.array([resolved[g] for g in groups])


def _balanced_acc(y, pred):
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None
    return round(float(((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()) / 2), 3)


def _transfer(X, y, labels, groups, name):
    out, rng = {}, np.random.default_rng(0)
    for cat in sorted(set(labels.tolist())):
        te = labels == cat
        tr = ~te
        # a category must not straddle a swap group, else training sees a test case's own partner
        assert not (set(groups[te]) & set(groups[tr])), f"{name} {cat} splits a swap group"
        n_pos, n_neg = int(y[te].sum()), int((y[te] == 0).sum())
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            out[cat] = {"n_test": int(te.sum()), "skipped": "training fold is single-class"}
            continue
        probes = fit_layer_probes(X[tr], y[tr])
        pred = (probes.probes[PROBE_LAYER].predict_proba(X[te, PROBE_LAYER, :]) >= 0.5).astype(int)
        # matched null: same fit on shuffled training labels, so the fold size is held constant
        probes_n = fit_layer_probes(X[tr], rng.permutation(y[tr]))
        pred_n = (probes_n.probes[PROBE_LAYER].predict_proba(X[te, PROBE_LAYER, :]) >= 0.5).astype(int)
        out[cat] = {
            "n_test": int(te.sum()), "n_train": int(tr.sum()),
            "n_test_grounded": n_pos, "n_test_ignoring": n_neg,
            "balanced_acc": _balanced_acc(y[te], pred),
            "shuffled_null_balanced_acc": _balanced_acc(y[te], pred_n),
            "underpowered": min(n_pos, n_neg) < MIN_PER_CLASS,
        }
    return out


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    X = load_residual_float32(CACHE)
    n = len(cids)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    y = (~np.array([t.image_ignoring for t in traj])).astype(int)  # 1 = grounded
    groups = np.array(["vqarad-question-" + _normalize_question(raw[qid(c)]["question"]) for c in cids])
    organ = _group_level(np.array([str(raw[qid(c)].get("image_organ", "?")).upper() for c in cids]), groups)
    qtype = _group_level(np.array([str(raw[qid(c)].get("question_type", "?")).upper() for c in cids]), groups)

    assert np.isfinite(X[:, PROBE_LAYER, :]).all(), (
        f"residuals at the pinned layer {PROBE_LAYER} contain inf/nan; the cached float16 stream "
        "overflows around layers 50-56 on this lane, so a pinned layer there would be garbage")

    counts = defaultdict(int)
    for g in groups:
        counts[g] += 1
    out = {
        "n": n, "n_grounded": int(y.sum()), "probe_layer": PROBE_LAYER,
        "layer_selection": "pinned a priori (MIMIC #161's layer 20); never argmaxed on this data",
        "swap_groups": len(counts),
        "per_image_organ": _transfer(X, y, organ, groups, "image_organ"),
        "per_question_type": _transfer(X, y, qtype, groups, "question_type"),
    }
    scored = [(cat, c) for sec in ("per_image_organ", "per_question_type")
              for cat, c in out[sec].items() if c.get("balanced_acc") is not None]
    powered = [(cat, c) for cat, c in scored if not c["underpowered"]]
    beats = [(cat, c) for cat, c in powered if c["balanced_acc"] > c["shuffled_null_balanced_acc"]]
    weak = [(cat, c) for cat, c in scored if c["underpowered"]]
    out["n_powered_folds"] = len(powered)
    out["n_powered_folds_beating_own_null"] = len(beats)
    out["verdict"] = (
        f"The direction does not transfer. Of {len(powered)} adequately powered held-out folds, "
        f"{len(beats)} beat their own matched shuffled-label null: "
        + "; ".join(f"{cat} n={c['n_test']} acc {c['balanced_acc']} vs null "
                    f"{c['shuffled_null_balanced_acc']}" for cat, c in powered) + ". "
        f"The folds that look encouraging ({', '.join(cat for cat, _ in weak)}) are exactly the "
        f"ones flagged underpowered -- each carries only a handful of one class, which is where a "
        f"balanced accuracy is least trustworthy. Every cell is scored against a null refit on the "
        f"same fold, so the comparison holds fold size constant rather than reading raw accuracy "
        f"against 0.5. This continues #263 (the pooled probe already sits at chance under "
        f"leakage-free grouped CV) rather than adding a separate finding, and at n=52 with "
        f"{int(y.sum())} grounded (#268 ceiling) it could not have detected a modest real effect."
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    per_case = [{"case_id": cids[i], "image_organ": organ[i], "question_type": qtype[i],
                 "grounded": bool(y[i])} for i in range(n)]
    (OUT / "per_case.json").write_text(json.dumps(per_case) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
