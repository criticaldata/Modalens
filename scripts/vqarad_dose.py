#!/usr/bin/env python3
"""VQA-RAD swap-severity dose-response (#255; mirrors OmniMedVQA #193 / MIMIC #80).

Does a bigger visual conflict produce more flipping / later commitment? Severity = the peak
concordant/discordant trajectory divergence over layers 0..n-2 (the mid-network conflict the
model registers, taken BEFORE the final layer so it isn't just the flip restated). Bin into
low/mid/high tertiles; report flip rate + commitment (partition_commitment) per tertile.
"""
import json
from pathlib import Path

import numpy as np

from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_dose")


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    n = len(cids)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    flip = np.array([int(con[i, -1].argmax()) != int(dis[i, -1].argmax()) for i in range(n)])
    peak = np.array([float(np.max(np.asarray(t.divergence, dtype=float)[:-1])) for t in traj])

    q = np.quantile(peak, [1 / 3, 2 / 3])
    tert = np.digitize(peak, q)  # 0=low, 1=mid, 2=high
    out = {"model": str(d["model_name"]), "revision": str(d["model_revision"]), "n": n,
           "severity_metric": "peak concordant/discordant trajectory divergence over layers 0..n-2 "
                              "(mid-network visual conflict, excludes the final layer)",
           "tertiles": []}
    for t in (0, 1, 2):
        m = tert == t
        part = partition_commitment([traj[i] for i in range(n) if m[i]])
        out["tertiles"].append({
            "tertile": ["low", "mid", "high"][t], "n": int(m.sum()),
            "mean_severity": round(float(peak[m].mean()), 4),
            "flip_rate": round(float(flip[m].mean()), 4),
            "median_commitment_layer_diverged_only": part.median,
            "never_diverged_rate": round(part.never_diverged_rate, 4),
        })
    fr = [x["flip_rate"] for x in out["tertiles"]]
    out["monotone_flip_increase"] = bool(fr[0] <= fr[1] <= fr[2])
    out["verdict"] = ("dose-response: flip rate rises with visual conflict"
                      if out["monotone_flip_increase"] and fr[2] > fr[0]
                      else "flat / no clear dose-response")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
