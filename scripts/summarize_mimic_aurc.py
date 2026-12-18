#!/usr/bin/env python3
"""Pool the #161 per-finding MIMIC AURC runs into one record.

Each finding's ``scripts/run_mimic_aurc.py`` output stands alone; this joins them on the
CheXpert finding name (from ``source_store``) and reports, per finding and pooled
(case-weighted by ``n_test``), the AURC for the probe and each baseline plus whether the
probe actually wins. The per-finding table is the point: MIMIC's ~95% image-ignoring base
rate makes some findings' abstention task nearly degenerate, and a single pooled AURC would
hide which findings the probe wins on and which it does not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METHODS = (
    "probe_1_minus_p_ignoring",
    "max_softmax",
    "neg_semantic_entropy",
    "random",
    "one_minus_confidence_deferral",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default="aurc_*_n600_seed0.json")
    args = ap.parse_args()

    runs = sorted(Path(args.in_dir).glob(args.glob))
    if not runs:
        raise SystemExit(f"no runs matched {args.glob} in {args.in_dir}")

    per_finding = {}
    for path in runs:
        d = json.loads(path.read_text())
        finding = Path(d["source_store"]).stem.replace("perfinding_", "").rsplit("_test_", 1)[0]
        per_finding[finding] = {
            "n_cases": d["n_cases"],
            "n_test": d["n_test"],
            "image_ignoring_rate": d["image_ignoring_rate"],
            "greedy_accuracy_test": d["greedy_accuracy_test"],
            "probe_layer": d["probe_layer"],
            "best_train_auroc_layer": d["best_train_auroc_layer"],
            "aurc": {m: d["results"][m]["aurc"] for m in METHODS},
            "probe_beats_baselines": d["probe_beats_baselines"],
        }

    weights = np.array([per_finding[f]["n_test"] for f in sorted(per_finding)], dtype=float)
    pooled_aurc = {}
    for m in METHODS:
        vals = np.array([per_finding[f]["aurc"][m] for f in sorted(per_finding)], dtype=float)
        pooled_aurc[m] = float(np.average(vals, weights=weights))

    n_probe_wins = sum(1 for f in per_finding if per_finding[f]["probe_beats_baselines"])
    winning_findings = sorted(f for f in per_finding if per_finding[f]["probe_beats_baselines"])

    out = {
        "issue": 161,
        "task": "MIMIC abstention / AURC pooled across all 13 CheXpert findings",
        "n_findings": len(per_finding),
        "per_finding": {f: per_finding[f] for f in sorted(per_finding)},
        "pooled_aurc_case_weighted": pooled_aurc,
        "n_findings_probe_beats_baselines": n_probe_wins,
        "findings_probe_beats_baselines": winning_findings,
        "pooled_probe_beats_baselines": pooled_aurc["probe_1_minus_p_ignoring"]
        < min(pooled_aurc["max_softmax"], pooled_aurc["neg_semantic_entropy"]),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
