#!/usr/bin/env python3
"""OmniMedVQA swap-tier comparison (#324; adapts MIMIC EXP-M26 #83 / VQA-RAD #340). Cache-based.

MIMIC tiers its counterfactual by how well-matched the swap is. OmniMedVQA aggregates many
source datasets, so the tier here is provenance: does the swapped-in image come from the SAME
source dataset as the image it replaced?

HARD tier = concordant and discordant images share a source dataset. The acquisition pipeline,
            modality and framing match, so a flip is the strongest evidence of grounding.
EASY tier = the sources differ. A flip may only mean the model noticed a distribution shift
            (different scanner, different framing), which is a much weaker claim.

If the flip rate is much lower on the hard tier, the lane's headline flip rate is partly
carried by easy swaps. Flip/ignoring come from the corrected store; commitment medians route
through ``partition_commitment`` (#241). Cache-only, CPU, no model run.
"""
import json
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_swap_tier")


def _ci(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return None
    c = bootstrap_ci(v, seed=0)
    return {"rate": round(float(c.point), 4),
            "ci95": [round(float(c.low), 4), round(float(c.high), 4)], "n": int(v.size)}


def source_dataset(image_path: str) -> str:
    """The source-dataset component of an image path: the part right after Images/."""
    parts = Path(image_path).parts
    if "Images" in parts:
        i = parts.index("Images")
        if i + 1 < len(parts) - 1:
            return parts[i + 1]
    return Path(image_path).parent.name


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    n = len(cids)
    as_logits = bool(d["as_logits"])

    O.build_manifest(ROOT, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}
    missing = [c for c in cids if c not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} lane cases missing from rebuilt pairs")

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    flip = np.array([int(con[i][-1].argmax()) != int(dis[i][-1].argmax()) for i in range(n)])
    ign = np.array([t.image_ignoring for t in traj])

    src_con = np.array([source_dataset(by_id[c].concordant_image_id) for c in cids])
    src_dis = np.array([source_dataset(by_id[c].discordant_image_id) for c in cids])
    hard = src_con == src_dis

    tiers = {}
    for name, mask in (("hard_same_source", hard), ("easy_cross_source", ~hard)):
        idx = np.where(mask)[0]
        part = partition_commitment([traj[i] for i in idx]) if idx.size else None
        tiers[name] = {
            "n": int(mask.sum()),
            "flip_rate": _ci(flip[mask]),
            "image_ignoring_rate": _ci(ign[mask]),
            "median_commitment_layer_diverged_only": part.median if part else None,
            "never_diverged_rate": round(part.never_diverged_rate, 4) if part else None,
            "source_pairs": sorted({f"{src_con[i]}->{src_dis[i]}" for i in idx})[:40],
        }

    gap = None
    if hard.any() and (~hard).any():
        c = bootstrap_ci(flip[hard].astype(float), seed=0)
        e = bootstrap_ci(flip[~hard].astype(float), seed=0)
        gap = {"hard_minus_easy": round(float(c.point - e.point), 4),
               "note": "unpaired difference of two bootstrap point estimates; the tiers are "
                       "disjoint case sets, so read it against both CIs rather than as a paired "
                       "contrast"}

    out = {
        "n": n, "as_logits": as_logits, "source_cache": d.source_readouts,
        "tier_definition": "hard = swapped-in image shares its source dataset with the original; "
                           "easy = sources differ",
        "pooled_flip_rate": _ci(flip),
        "tiers": tiers,
        "hard_minus_easy_flip": gap,
        "verdict": (
            f"Hard tier (same source dataset) n={int(hard.sum())}, easy tier "
            f"n={int((~hard).sum())}. The hard tier is the one the causal claim has to survive: "
            "matched provenance means a flip cannot be explained by the model merely noticing a "
            "distribution shift. Read both CIs before concluding anything; the tiers are set by "
            "the release's own pairing, not by us, so their sizes are what they are."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    per_case = [{"case_id": cids[i], "source_concordant": str(src_con[i]),
                 "source_discordant": str(src_dis[i]),
                 "tier": "hard" if hard[i] else "easy", "flip": bool(flip[i]),
                 "image_ignoring": bool(ign[i])} for i in range(n)]
    (OUT / "per_case.json").write_text(json.dumps(per_case) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
