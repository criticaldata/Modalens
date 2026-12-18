#!/usr/bin/env python3
"""VQA-RAD swap-tier comparison (#340; adapts MIMIC EXP-M26 #83). Cache-based, no model run.

MIMIC splits its counterfactual by how well-matched the swap is -- same patient (same anatomy, only
the pathology differs) against cross-patient -- so the causal claim gets tested on the harder tier
rather than only on the easy one. VQA-RAD has no patients, so the tier here is anatomical: does the
swapped-in image share a body part with the image it replaced?

HARD tier  = concordant and discordant images share ``image_organ`` (CHEST/ABD/HEAD). The anatomy
             matches and only the finding differs, so a flip is the strongest evidence of grounding.
EASY tier  = the organs differ. A flip may only mean the model noticed it is now looking at a
             different body part, which is a much weaker claim.

If the flip rate is much lower on the hard tier, the lane's headline flip rate is partly carried by
easy swaps. Every rate carries a bootstrap CI because n=52 is a hard ceiling (#268/#338).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from modalens.datasets.vqarad import _normalize_question
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
RAW = Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_swap_tier")


def qid(c):
    return c[len("vqarad-"):].rsplit("-", 1)[0]


def _ci(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return None
    c = bootstrap_ci(v, seed=0)
    return {"rate": round(float(c.point), 4), "ci95": [round(float(c.low), 4), round(float(c.high), 4)],
            "n": int(v.size)}


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    n = len(cids)
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    raw = {str(r["qid"]): r for r in json.loads(RAW.read_text())}

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    flip = np.array([int(con[i, -1].argmax()) != int(dis[i, -1].argmax()) for i in range(n)])
    ign = np.array([t.image_ignoring for t in traj])

    # the discordant image is the case's own swap-group partner (each group holds exactly one
    # yes/no pair, asserted in #263), so the partner's organ is what was swapped in
    groups = defaultdict(list)
    for i, c in enumerate(cids):
        q = _normalize_question(raw[qid(c)]["question"])
        groups[q].append(i)
    bad = {q: len(v) for q, v in groups.items() if len(v) != 2}
    assert not bad, f"every swap group must hold exactly one pair; offenders: {bad}"

    partner = {}
    for members in groups.values():
        a, b = members
        partner[a], partner[b] = b, a

    organ = np.array([str(raw[qid(c)].get("image_organ", "?")).upper() for c in cids])
    organ_dis = np.array([organ[partner[i]] for i in range(n)])
    hard = organ == organ_dis  # same body part swapped in

    tiers = {}
    for name, mask in (("hard_same_organ", hard), ("easy_different_organ", ~hard)):
        idx = np.where(mask)[0]
        part = partition_commitment([traj[i] for i in idx]) if idx.size else None
        tiers[name] = {
            "n": int(mask.sum()),
            "flip_rate": _ci(flip[mask]),
            "image_ignoring_rate": _ci(ign[mask]),
            "median_commitment_layer_diverged_only": part.median if part else None,
            "never_diverged_rate": round(part.never_diverged_rate, 4) if part else None,
            "organ_pairs": sorted({f"{organ[i]}->{organ_dis[i]}" for i in idx}),
        }

    gap = None
    if hard.any() and (~hard).any():
        c = bootstrap_ci(flip[hard].astype(float), seed=0)
        e = bootstrap_ci(flip[~hard].astype(float), seed=0)
        gap = {"hard_minus_easy": round(float(c.point - e.point), 4),
               "note": "unpaired difference of two bootstrap point estimates; the tiers are disjoint "
                       "case sets, so read it against both CIs rather than as a paired contrast"}

    out = {
        "n": n, "as_logits": bool(as_logits),
        "tier_definition": "hard = swapped-in image shares image_organ with the original; easy = differs",
        "pooled_flip_rate": _ci(flip),
        "tiers": tiers,
        "hard_minus_easy_flip": gap,
        "verdict": (
            f"Hard tier (same body part) n={int(hard.sum())}, easy tier n={int((~hard).sum())}. "
            "The hard tier is the one the causal claim has to survive: matched anatomy means a flip "
            "cannot be explained by the model merely noticing a different body part. Read both CIs "
            "before concluding anything -- at n=52 (#268 ceiling) each tier is small and the "
            "difference is not powered to be significant."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    per_case = [{"case_id": cids[i], "organ_concordant": organ[i], "organ_discordant": organ_dis[i],
                 "tier": "hard" if hard[i] else "easy", "flip": bool(flip[i]),
                 "image_ignoring": bool(ign[i])} for i in range(n)]
    (OUT / "per_case.json").write_text(json.dumps(per_case) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
