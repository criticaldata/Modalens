#!/usr/bin/env python3
"""EXP-M21 #79: per-finding probe AUROC, the piece summarize_per_finding.py does not cover.

That script reports flip rate, accuracy, and commitment layer per finding from readout stores
alone (no residuals needed). This adds the fourth quantity #79's own DoD asks for, "best-layer
probe accuracy" per finding, which needs the cached residuals.

THE FROZEN LAYER, not a per-finding argmax. #249 already burned this project once: picking the
probe layer by best test-fold score is a selection bonus, not a measurement. Layer 20 is the
depth this project committed to elsewhere (pinned in run_mimic_aurc.py #161, reused as the
frozen recipe in #273), so it is applied here unmodified, never re-selected per finding. The
best-layer-on-TRAIN number is also reported, labelled as what it is, so the gap between the
frozen choice and an in-sample one stays visible rather than hidden.

CPU only: probes are fit on the already-cached ``all_layer_residual``, no model load.

n<20 findings are flagged as underpowered per #79's own DoD, though at n=3199 per finding here
none actually are; the flag exists for whichever future split might restrict further.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.trajectory import label_image_ignoring

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
PROBE_LAYER = 20
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")

FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices",
]


def subject_of(image_id: str) -> str | None:
    match = _SUBJECT_RE.search(image_id or "")
    return match.group(1) if match else None


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def summarize_one(finding: str, split: str, seed: int, test_fraction: float) -> dict | None:
    store_path = WORK / "stores" / f"perfinding_{finding}_{split}_n3199_27b_resid.npz"
    pairs_path = WORK / "pairs" / f"mimic_{split}_{finding}.json"
    if not store_path.is_file() or not pairs_path.is_file():
        return None

    data = np.load(store_path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis, resid = data["concordant"], data["discordant"], data["all_layer_residual"]
    by_case = {r["case_id"]: r for r in json.loads(pairs_path.read_text())}
    matched = [i for i, c in enumerate(case_ids) if c in by_case]
    n = len(matched)
    if n < 20:
        return {"n": n, "underpowered": True}

    y = np.array(
        [label_image_ignoring(con[i], dis[i]) for i in matched], dtype=int
    )
    patients = np.array(
        [subject_of(by_case[case_ids[i]]["concordant_image_id"]) for i in matched], dtype=object
    )
    X = resid[matched][:, PROBE_LAYER : PROBE_LAYER + 1, :].astype(np.float32)

    train_idx, test_idx = patient_grouped_split(patients, test_fraction=test_fraction, seed=seed)
    probe = fit_layer_probes(X[train_idx], y[train_idx]).probes[0]
    scores = probe.predict_proba(X[test_idx, 0, :])
    auroc_frozen_layer20 = _auroc(y[test_idx], scores)

    # Reported for transparency only, per the #249 guard: never used to pick the layer above.
    resid_matched = resid[matched].astype(np.float32)
    n_layers = resid_matched.shape[1]
    train_auroc_by_layer = []
    for li in range(n_layers):
        p = fit_layer_probes(
            resid_matched[train_idx, li : li + 1, :], y[train_idx]
        ).probes[0]
        s = p.predict_proba(resid_matched[test_idx, li, :])
        train_auroc_by_layer.append(_auroc(y[test_idx], s))
    best_layer_in_sample = int(np.nanargmax([a if a is not None else np.nan for a in train_auroc_by_layer]))

    return {
        "n": n,
        "underpowered": False,
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "image_ignoring_rate": float(y.mean()),
        "probe_auroc_frozen_layer20": auroc_frozen_layer20,
        "best_layer_in_sample_selection_bonus_only": {
            "layer": best_layer_in_sample,
            "auroc": train_auroc_by_layer[best_layer_in_sample],
            "note": (
                "an in-sample argmax over layers on this same test fold; the #249 selection "
                "bonus, reported to show the gap, never used as the finding's probe number"
            ),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per_finding = {}
    for finding in FINDINGS:
        res = summarize_one(finding, args.split, args.seed, args.test_fraction)
        if res is not None:
            per_finding[finding] = res
            if res.get("underpowered"):
                print(f"{finding:28s} UNDERPOWERED n={res['n']} < 20", flush=True)
            else:
                print(f"{finding:28s} n={res['n']:4d} auroc(L20)={res['probe_auroc_frozen_layer20']}",
                      flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "issue": "#79",
        "experiment": "EXP-M21 per-finding probe AUROC at the frozen layer-20 recipe",
        "probe_layer": PROBE_LAYER,
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "per_finding": per_finding,
    }, indent=2))
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
