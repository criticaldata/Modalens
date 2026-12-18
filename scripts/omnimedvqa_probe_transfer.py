#!/usr/bin/env python3
"""OmniMedVQA leave-one-modality-out probe transfer (#336; adapts EXP-M47 #102 / VQA-RAD #349).

Is there ONE "ignoring the image" direction, or a bag of per-modality shortcuts? Train the
image-ignoring probe on every imaging modality but one and test on the held-out modality, at
the lane's pinned commitment layer (45, fixed in #299 before touching this data; never
argmaxed here). A matched shuffled-label null holds the fold size constant.

The held-out category is defined on the SWAP GROUP, not the case (#263's leak: holding out a
case-level category can put one case in test and its own counterfactual partner in train).
Groups whose cases disagree on modality get their own CROSS-MODALITY category; the assertion
enforces group integrity. Cache-based, CPU, corrected store.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from modalens.datasets.omnimedvqa import item_to_case
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.probe import fit_layer_probes
from modalens.trajectory import analyze_case

QA_DIR = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA/QA_information")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_probe_transfer")
PROBE_LAYER = 45   # lane commitment layer, pinned in #299 before touching this data
MIN_PER_CLASS = 5


def swap_group_map():
    m = {}
    for fp in sorted(QA_DIR.glob("*/*.json")):
        for item in json.load(open(fp)):
            case = item_to_case(item)
            if case is not None:
                m[str(item["question_id"])] = case.patient_id
    return m


def _group_level(labels, groups):
    """Lift a per-case label to the swap group so a held-out category cannot split a pair."""
    by_group = defaultdict(set)
    for lab, g in zip(labels, groups):
        by_group[g].add(lab)
    resolved = {g: (next(iter(v)) if len(v) == 1 else "CROSS-MODALITY")
                for g, v in by_group.items()}
    return np.array([resolved[g] for g in groups])


def _balanced_acc(y, pred):
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None
    return round(float(((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()) / 2), 3)


def _transfer(X, y, labels, groups):
    out, rng = {}, np.random.default_rng(0)
    for cat in sorted(set(labels.tolist())):
        te = labels == cat
        tr = ~te
        assert not (set(groups[te]) & set(groups[tr])), f"{cat} splits a swap group"
        n_pos, n_neg = int(y[te].sum()), int((y[te] == 0).sum())
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            out[cat] = {"n_test": int(te.sum()), "skipped": "training fold is single-class"}
            continue
        probes = fit_layer_probes(X[tr], y[tr])
        pred = (probes.probes[PROBE_LAYER].predict_proba(X[te, PROBE_LAYER, :]) >= 0.5).astype(int)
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
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    X = np.asarray(d["concordant_residual"], dtype=np.float32)
    n = len(cids)
    as_logits = bool(d["as_logits"])

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    y = (~np.array([t.image_ignoring for t in traj])).astype(int)  # 1 = grounded
    grp_map = swap_group_map()
    # a per-case fallback would also disarm the straddle assert below, since singleton groups can
    # never straddle a split (#431 self-review)
    unmatched = [c for c in cids if c not in grp_map]
    if unmatched:
        raise ValueError(f"{len(unmatched)} cached case_ids have no swap group, "
                         f"e.g. {unmatched[:3]}; the grouped split would silently degrade "
                         "to a per-case one")
    groups = np.array([grp_map[c] for c in cids])
    modality = _group_level(np.array([str(m) for m in d["modality"]]), groups)

    assert np.isfinite(X[:, PROBE_LAYER, :]).all(), (
        f"residuals at the pinned layer {PROBE_LAYER} contain inf/nan")

    per_mod = _transfer(X, y, modality, groups)
    powered = {k: v for k, v in per_mod.items()
               if "balanced_acc" in v and not v["underpowered"]}
    above = {k: v for k, v in powered.items()
             if v["balanced_acc"] is not None and v["shuffled_null_balanced_acc"] is not None
             and v["balanced_acc"] > v["shuffled_null_balanced_acc"] + 0.05}

    out = {
        "n": n, "n_grounded": int(y.sum()), "probe_layer": PROBE_LAYER,
        "layer_selection": "pinned a priori (lane commitment layer, #299); never argmaxed here",
        "source_cache": d.source_readouts,
        "swap_groups": len(set(groups.tolist())),
        "per_modality": per_mod,
        "n_categories": len(per_mod),
        "n_powered": len(powered),
        "n_transfer_above_null": len(above),
        "verdict": (
            f"{len(powered)} of {len(per_mod)} held-out modalities are powered "
            f"(>= {MIN_PER_CLASS} per class in the held-out fold), and "
            f"{len(above)} of those transfer more than 5 points above their matched shuffled "
            f"null. With {int(y.sum())} grounded cases lane-wide, most held-out folds are "
            f"CI-width-first; a modality-general ignoring direction predicts every powered cell "
            f"above its null, a bag of per-modality shortcuts predicts none."),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
