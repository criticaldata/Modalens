#!/usr/bin/env python3
"""EXP-M26 #83: same-patient vs clinically-different swap comparison.

The DA-09 swap policy (modalens.pairing.build_pairs) prefers a same-patient image with a
different CheXpert profile and falls back to a clinically-different image from another patient
only when no same-patient candidate exists. This compares the grounding signal (flip rate,
commitment layer) between the two swap_source tiers already recorded on every pair.

Same-patient swaps are the cleaner, harder test: same anatomy, same acquisition, only the
pathology differs, so a flip cannot be attributed to gross cross-patient image differences
(different scanner, positioning, body habitus). If the effect holds on the same-patient tier,
the causal claim is much stronger; if it only appears on clinically-different swaps, that is an
important caveat.

CPU only, reads already-cached readout stores, no model load.

SAME SENTINEL GUARD as every other summarizer in this project: never_diverged reported as a
rate, median commitment layer computed over diverged cases only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import analyze_case, softmax

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    by_tier: dict[str, list[dict]] = {}
    for finding in FINDINGS:
        store_path = WORK / "stores" / f"perfinding_{finding}_{args.split}_n3199_27b.npz"
        pairs_path = WORK / "pairs" / f"mimic_{args.split}_{finding}.json"
        if not store_path.is_file() or not pairs_path.is_file():
            continue
        data = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        answer_labels = [str(a) for a in data["answer_labels"]]
        by_case = {r["case_id"]: r for r in json.loads(pairs_path.read_text())}
        n_layers = int(con.shape[1])

        pred_con = [answer_labels[int(softmax(con[i, -1]).argmax())] for i in range(len(case_ids))]
        pred_dis = [answer_labels[int(softmax(dis[i, -1]).argmax())] for i in range(len(case_ids))]

        for i, cid in enumerate(case_ids):
            row = by_case.get(cid)
            if row is None:
                continue
            tier = row.get("swap_source")
            if tier not in ("same_patient", "different_label", "random"):
                continue
            traj = analyze_case(cid, con[i], dis[i], threshold=args.threshold)
            gold_con, gold_dis = row.get("answer"), row.get("discordant_answer")
            truth_changed = gold_dis is not None and gold_con != gold_dis
            by_tier.setdefault(tier, []).append({
                "flip": pred_con[i] != pred_dis[i],
                "truth_changed": bool(truth_changed),
                "commitment_layer": traj.commitment_layer,
                "never_diverged": bool(traj.never_diverged),
                "n_layers": n_layers,
            })

    summary = {}
    for tier, rows in by_tier.items():
        never_div = np.array([r["never_diverged"] for r in rows])
        n_layers = rows[0]["n_layers"] if rows else None
        commit = np.array([
            n_layers if r["never_diverged"] else
            (r["commitment_layer"] if r["commitment_layer"] is not None else n_layers)
            for r in rows
        ])
        changed = [r for r in rows if r["truth_changed"]]
        summary[tier] = {
            "n": len(rows),
            "flip_rate": float(np.mean([r["flip"] for r in rows])),
            "n_truth_changed": len(changed),
            "flip_rate_truth_changed": (
                float(np.mean([r["flip"] for r in changed])) if changed else None
            ),
            "never_diverged_rate": float(never_div.mean()),
            "median_commitment_layer_diverged_only": (
                float(np.median(commit[~never_div])) if (~never_div).any() else None
            ),
        }

    primary = summary.get("same_patient")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "issue": "#83",
        "experiment": "EXP-M26 same-patient vs clinically-different swap comparison",
        "primary_tier": "same_patient",
        "by_tier": summary,
        "note": (
            "same_patient is the primary tier per this issue's own DoD (the cleaner, harder "
            "test); the other swap_source values are secondary"
        ),
    }, indent=2))
    print(f"wrote {out}", flush=True)
    for tier, s in summary.items():
        tag = "PRIMARY" if tier == "same_patient" else "secondary"
        print(f"[{tag:9s}] {tier:18s} n={s['n']:6d} flip={s['flip_rate']:.4f} "
              f"flip|chg={s['flip_rate_truth_changed']} "
              f"never_div={s['never_diverged_rate']:.4f} "
              f"commit*={s['median_commitment_layer_diverged_only']}", flush=True)
    if primary is None:
        print("WARNING: no same_patient tier found", flush=True)


if __name__ == "__main__":
    main()
