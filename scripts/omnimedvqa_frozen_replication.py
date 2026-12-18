#!/usr/bin/env python3
"""OmniMedVQA frozen-protocol replication (#301, arm 10 of 10; mirrors MIMIC #273). Cache-only.

The split fraction is PRE-REGISTERED: 0.5, seed 0, split by SWAP GROUP (``Case.patient_id`` --
the question plus its option set), not by row. It is fixed here before any outcome on either
half was inspected, and nothing downstream is allowed to retune it. Splitting by group is what
keeps a question's counterfactual partners on one side; a row split would put the same question
in both halves and the "replication" would be reading its own training data back.

Each half then gets the lane's headline statistics recomputed from scratch and independently:
readout image-ignoring rate, generation flip rate, commitment layer via ``partition_commitment``
(#241 -- never-diverged layer-0 sentinels split off, still-apart mapped to n_layers), and the
per-modality commitment medians. Every rate carries a bootstrap 95% CI and a chance-adjusted
twin: the answer space is the 4-way MCQ letter, so a uniform-random model self-agrees across the
image swap on 0.25 of cases and moves its letter on the other 0.75 -- neither null is 0.5.
Replication is scored one way only: does the development half's point estimate land inside the
replication half's CI.

Arm 5 (#296) fixed the ceiling at 427 admissible pairs for the whole release, ~8% of them
grounded. A half-split leaves roughly 16 grounded cases a side, so anything that fails to
replicate here failed at n~16 and is as likely to be power as instability. No pass/fail in this
file is written without that caveat next to it.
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
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_frozen_replication")
SPLIT_FRACTION = 0.5    # PRE-REGISTERED, before looking at either half's outcomes
SEED = 0
CHANCE_IGNORING = 0.25  # 4-way letter: a uniform-random model self-agrees across the swap this much
CHANCE_FLIP = 0.75      # ...and moves its letter the rest of the time
MIN_N = 5               # a per-modality cell under this is reported but never read as a replication


def swap_group_map():
    """case_id -> swap group, straight from the adapter so the split unit is the shipped one."""
    m = {}
    for fp in sorted((ROOT / "QA_information").glob("*/*.json")):
        with open(fp) as f:
            for item in json.load(f):
                case = _item_to_case(item)
                if case is not None:
                    m[case.case_id] = case.patient_id
    return m


def _ci(values, statistic=np.mean):
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return None
    c = bootstrap_ci(x, statistic=statistic, seed=SEED)
    return [round(c.point, 4), round(c.low, 4), round(c.high, 4)]


def _adj(r, chance):
    """Chance-corrected rate: 0 is the uniform-letter null, 1 the ceiling, -1 the floor.

    Monotone in r, so applying it to the bootstrap endpoints gives the adjusted interval exactly.
    """
    return (r - chance) / (1 - chance) if r >= chance else (r - chance) / chance


def _rate(flags, chance):
    ci = _ci(np.asarray(flags, dtype=float))
    return {"rate": ci, "chance": chance,
            "chance_adjusted": [round(_adj(v, chance), 4) for v in ci]}


def _depth(t):
    """The commitment depth this case contributes, or None for never-diverged (not a depth)."""
    if t.never_diverged:
        return None
    return t.n_layers if t.commitment_layer is None else int(t.commitment_layer)


def _half(idx, traj, ign, genflip, modality, groups):
    per_mod = {}
    for mod in sorted(set(modality[idx].tolist())):
        sub = idx[modality[idx] == mod]
        part = partition_commitment([traj[i] for i in sub])
        per_mod[mod] = {
            "n": len(sub),
            "n_grounded_readout": int((~ign[sub]).sum()),
            "median_commitment_layer_diverged_only": _ci(part.layers, np.median),
            # no depth at all (every case never-diverged) is not a failed replication, it is a
            # cell with nothing to replicate -- flag it rather than scoring it
            "underpowered": len(sub) < MIN_N or not part.layers.size,
        }
    part = partition_commitment([traj[i] for i in idx])
    return {
        "n": len(idx),
        "n_swap_groups": len(set(groups[idx].tolist())),
        "n_grounded_readout": int((~ign[idx]).sum()),
        "n_grounded_gen": int(genflip[idx].sum()),
        "image_ignoring_rate": _rate(ign[idx], CHANCE_IGNORING),
        "gen_flip_rate": _rate(genflip[idx], CHANCE_FLIP),
        "never_diverged_rate": round(part.never_diverged_rate, 4),
        "n_never_diverged": len(part.never_diverged),
        "median_commitment_layer_diverged_only": _ci(part.layers, np.median),
        "per_modality": per_mod,
    }


def _check(dev, rep):
    point = dev[0] if dev else None
    inside = bool(rep and point is not None and rep[1] <= point <= rep[2])
    return {"dev_point": point, "replication_ci": rep, "dev_inside_replication_ci": inside}


def main():
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]]
    modality = np.array([str(x) for x in d["modality"]])
    con, dis = d["concordant_readout"], d["discordant_readout"]
    genflip = np.array([str(a) != str(b) for a, b in zip(d["gen_con"], d["gen_dis"])])
    as_logits = bool(d["as_logits"])
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(len(cids))]
    ign = np.array([t.image_ignoring for t in traj])

    gmap = swap_group_map()
    groups = np.array([gmap.get(c, c) for c in cids])  # unjoined ids stand as their own group
    unjoined = sum(1 for c in cids if c not in gmap)

    uniq = np.array(sorted(set(groups.tolist())))
    order = np.random.default_rng(SEED).permutation(len(uniq))
    dev_groups = set(uniq[order[: round(SPLIT_FRACTION * len(uniq))]].tolist())
    is_dev = np.array([g in dev_groups for g in groups])
    assert not (set(groups[is_dev].tolist()) & set(groups[~is_dev].tolist()))  # no group straddles

    dev = _half(np.where(is_dev)[0], traj, ign, genflip, modality, groups)
    rep = _half(np.where(~is_dev)[0], traj, ign, genflip, modality, groups)

    checks = {
        "image_ignoring_rate": _check(dev["image_ignoring_rate"]["rate"],
                                      rep["image_ignoring_rate"]["rate"]),
        "gen_flip_rate": _check(dev["gen_flip_rate"]["rate"], rep["gen_flip_rate"]["rate"]),
        "median_commitment_layer_diverged_only": _check(
            dev["median_commitment_layer_diverged_only"],
            rep["median_commitment_layer_diverged_only"]),
    }
    per_mod_checks = {}
    for mod in sorted(set(dev["per_modality"]) & set(rep["per_modality"])):
        dm, rm = dev["per_modality"][mod], rep["per_modality"][mod]
        per_mod_checks[mod] = _check(dm["median_commitment_layer_diverged_only"],
                                     rm["median_commitment_layer_diverged_only"])
        per_mod_checks[mod].update(n_dev=dm["n"], n_replication=rm["n"],
                                   underpowered=dm["underpowered"] or rm["underpowered"])

    n_ok = sum(c["dev_inside_replication_ci"] for c in checks.values())
    powered = {m: c for m, c in per_mod_checks.items() if not c["underpowered"]}
    n_mod_ok = sum(c["dev_inside_replication_ci"] for c in powered.values())
    min_grounded = min(dev["n_grounded_readout"], rep["n_grounded_readout"])

    verdict = (
        f"{n_ok}/{len(checks)} headline statistics replicate (dev point inside the replication "
        f"half's 95% CI), and {n_mod_ok}/{len(powered)} of the per-modality commitment medians "
        f"that clear n>={MIN_N} on both sides. Read that against the power, not on its own: arm 5 "
        f"(#296) showed 427 admissible pairs is the ENTIRE release, so this split is "
        f"{dev['n']}/{rep['n']} cases and only {dev['n_grounded_readout']}/"
        f"{rep['n_grounded_readout']} of them are readout-grounded. Every grounded statistic here "
        f"rests on ~{min_grounded} cases per side, which is why the CIs are wide enough to "
        f"swallow most point estimates -- a cell that replicates is weak evidence of stability, "
        f"and a cell that does not is at least as likely to be power as instability. There is no "
        f"more data to add: the ceiling is the dataset, not the compute. Report each row with its "
        f"CI and its n, never as a bare pass/fail."
    )
    summary = {
        "source_cache": d.source_readouts,
        "source_metadata": d.source_metadata,
        "model": str(d["model"]),
        "readout_is_logits": as_logits,
        "n": len(cids),
        "n_swap_groups": len(uniq),
        "case_ids_not_joined_to_a_swap_group": unjoined,
        "preregistered_split": {
            "fraction": SPLIT_FRACTION,
            "seed": SEED,
            "unit": "swap group (Case.patient_id = question + option set)",
            "fixed_before_inspecting_outcomes": True,
        },
        "answer_space": ["A", "B", "C", "D"],
        "chance": {"image_ignoring": CHANCE_IGNORING, "gen_flip": CHANCE_FLIP},
        "commitment_convention": "partition_commitment (#241): never-diverged layer-0 sentinels "
                                 "excluded, still-apart mapped to n_layers",
        "dev": dev,
        "replication": rep,
        "replication_check": checks,
        "per_modality_replication_check": per_mod_checks,
        "power": {
            "admissible_pool_ceiling": 427,
            "grounded_per_half": [dev["n_grounded_readout"], rep["n_grounded_readout"]],
            "underpowered_modality_cells": sorted(set(per_mod_checks) - set(powered)),
        },
        "verdict": verdict,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    per_case = [{"case_id": cids[i], "split": "dev" if is_dev[i] else "replication",
                 "swap_group": groups[i], "modality": modality[i],
                 "image_ignoring": bool(ign[i]), "gen_flip": bool(genflip[i]),
                 "never_diverged": bool(traj[i].never_diverged),
                 "commitment_layer": traj[i].commitment_layer,
                 "commitment_depth": _depth(traj[i])} for i in range(len(cids))]
    (OUT / "per_case.json").write_text(json.dumps(per_case) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
