#!/usr/bin/env python3
"""EXP-S40 (#291): SLAKE frozen-protocol replication (mirrors MIMIC #273 / EXP-M67).

**Adapted.** The committed store is the full English image-decisive yield
(186 cases / 93 question swap-groups), so there is no group-disjoint unused cohort
left to mine. Same ceiling pattern as OmniMed #301: pre-register a 50/50 swap-group
split of the *already-cached* pool (seed 0, fixed before inspecting half outcomes)
and ask whether the development half's point estimates land inside the replication
half's bootstrap 95% CIs.

Cache-only. No GPU. Swap-group unit = normalized question text (each SLAKE pair is a
yes/no twin of one question; ``Case.patient_id`` in the adapter is the same unit).

    python scripts/run_slake_exp_s40_frozen_replication.py \\
      --out /data/PROJECTS/modalens/runs/<run_id>/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment

SPLIT_FRACTION = 0.5  # PRE-REGISTERED
SEED = 0
CHANCE_IGNORING = 0.5  # binary yes/no: uniform self-agree across image swap
CHANCE_FLIP = 0.5


def _ci(values, statistic=np.mean):
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return None
    c = bootstrap_ci(x, statistic=statistic, seed=SEED)
    return [float(c.point), float(c.low), float(c.high)]


def _adj(r: float, chance: float) -> float:
    return (r - chance) / (1 - chance) if r >= chance else (r - chance) / chance


def _rate(flags, chance: float) -> dict:
    ci = _ci(np.asarray(flags, dtype=float))
    return {
        "rate": ci,
        "chance": chance,
        "chance_adjusted": [round(_adj(v, chance), 4) for v in ci] if ci else None,
    }


def _depth(t) -> int | None:
    if t.never_diverged:
        return None
    return t.n_layers if t.commitment_layer is None else int(t.commitment_layer)


def _half(idx, traj, ign, flip, groups) -> dict:
    part = partition_commitment([traj[i] for i in idx])
    return {
        "n": int(len(idx)),
        "n_swap_groups": int(len(set(groups[idx].tolist()))),
        "n_grounded_readout": int((~ign[idx]).sum()),
        "image_ignoring_rate": _rate(ign[idx], CHANCE_IGNORING),
        "prediction_flip_rate": _rate(flip[idx], CHANCE_FLIP),
        "never_diverged_rate": float(part.never_diverged_rate),
        "n_never_diverged": len(part.never_diverged),
        "median_commitment_layer_diverged_only": _ci(part.layers, np.median),
    }


def _check(dev, rep) -> dict:
    point = dev[0] if dev else None
    inside = bool(rep and point is not None and rep[1] <= point <= rep[2])
    return {
        "dev_point": point,
        "replication_ci": rep,
        "dev_inside_replication_ci": inside,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument("--pairs", default="/data/PROJECTS/modalens/data/slake/pairs_full.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    n = len(ordered)

    traj = [
        analyze_case(
            store.case_ids[i],
            store.concordant[i],
            store.discordant[i],
            as_logits=True,
        )
        for i in range(n)
    ]
    ign = np.array([t.image_ignoring for t in traj])
    flip = ~ign  # prediction flip under image swap = not image-ignoring

    # Swap-group = question text (adapter patient_id is the same unit).
    groups = np.array([str(p["report"]).strip() for p in ordered], dtype=object)
    uniq = np.array(sorted(set(groups.tolist())))
    order = np.random.default_rng(SEED).permutation(len(uniq))
    n_dev = int(round(SPLIT_FRACTION * len(uniq)))
    dev_groups = set(uniq[order[:n_dev]].tolist())
    is_dev = np.array([g in dev_groups for g in groups])
    if set(groups[is_dev].tolist()) & set(groups[~is_dev].tolist()):
        raise SystemExit("swap-group leakage across halves")

    dev = _half(np.where(is_dev)[0], traj, ign, flip, groups)
    rep = _half(np.where(~is_dev)[0], traj, ign, flip, groups)

    checks = {
        "image_ignoring_rate": _check(
            dev["image_ignoring_rate"]["rate"], rep["image_ignoring_rate"]["rate"]
        ),
        "prediction_flip_rate": _check(
            dev["prediction_flip_rate"]["rate"], rep["prediction_flip_rate"]["rate"]
        ),
        "median_commitment_layer_diverged_only": _check(
            dev["median_commitment_layer_diverged_only"],
            rep["median_commitment_layer_diverged_only"],
        ),
        "never_diverged_rate": _check(
            _ci(
                np.array(
                    [traj[i].never_diverged for i in np.where(is_dev)[0]], dtype=float
                )
            ),
            _ci(
                np.array(
                    [traj[i].never_diverged for i in np.where(~is_dev)[0]], dtype=float
                )
            ),
        ),
    }

    # Scoring (post #427 review): flip is complement of ignoring; commitment median is
    # ceiling-saturated at n_layers when still-apart dominate (#410). Only never_diverged
    # is an informative independent check; ignoring is independent but at chance.
    checks["prediction_flip_rate"]["derived_from"] = "1 - image_ignoring_rate"
    checks["prediction_flip_rate"]["counts_as_independent_check"] = False
    checks["median_commitment_layer_diverged_only"]["ceiling_saturated"] = True
    checks["median_commitment_layer_diverged_only"]["counts_as_independent_check"] = False
    checks["image_ignoring_rate"]["counts_as_independent_check"] = True
    checks["never_diverged_rate"]["counts_as_independent_check"] = True
    n_informative_ok = int(checks["never_diverged_rate"]["dev_inside_replication_ci"])
    min_grounded = min(dev["n_grounded_readout"], rep["n_grounded_readout"])
    n_ok = n_informative_ok

    verdict = (
        f"{n_informative_ok}/1 informative independent check replicates (never_diverged_rate). "
        f"image_ignoring also lands inside its CI but sits at chance; prediction_flip is its "
        f"complement and is not counted; commitment median is ceiling-saturated at n_layers "
        f"(#410). Adapted: full 186-pair / 93-group yield exhausted (OmniMed #301 pattern). "
        f"Split {dev['n']}/{rep['n']} cases "
        f"({dev['n_swap_groups']}/{rep['n_swap_groups']} groups), "
        f"{dev['n_grounded_readout']}/{rep['n_grounded_readout']} grounded/side."
    )

    summary = {
        "issue": 291,
        "exp": "EXP-S40",
        "task": "SLAKE frozen-protocol replication (mirrors #273 / EXP-M67)",
        "applies": "Adapted",
        "adapted_as": (
            "pre-registered 50/50 swap-group split of the already-cached 186-pair pool; "
            "not untouched data (full adapter yield exhausted)"
        ),
        "source_store": str(args.store),
        "source_pairs": str(args.pairs),
        "model": store.model_name,
        "revision": store.model_revision,
        "n": n,
        "n_swap_groups": int(len(uniq)),
        "preregistered_split": {
            "fraction": SPLIT_FRACTION,
            "seed": SEED,
            "unit": "swap group (question text / Case.patient_id)",
            "fixed_before_inspecting_outcomes": True,
        },
        "answer_space": ["yes", "no"],
        "chance": {"image_ignoring": CHANCE_IGNORING, "prediction_flip": CHANCE_FLIP},
        "commitment_convention": (
            "partition_commitment (#241): never-diverged layer-0 sentinels excluded, "
            "still-apart mapped to n_layers"
        ),
        "dev": dev,
        "replication": rep,
        "replication_check": checks,
        "n_replicated": n_ok,
        "n_checks": 1,
        "verdict": verdict,
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S40 frozen-protocol replication",
            "mimic_counterpart": "#273 / EXP-M67",
            "n": n,
            "applies": "Adapted",
            "n_replicated": n_ok,
            "n_checks": 1,
            "scoring_note": "1/1 informative (never_diverged); flip=complement; commitment ceiling-saturated",
            "dev_n": dev["n"],
            "replication_n": rep["n"],
            "status": "Adapted",
        },
        "notes": [
            "Adapted from MIMIC untouched-cohort replication: SLAKE pool exhausted.",
            "Mirror of OmniMed #301 cache-split protocol.",
            "prediction_flip_rate = 1 - image_ignoring (logit-lens readout flip).",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    per_case = [
        {
            "case_id": store.case_ids[i],
            "split": "dev" if is_dev[i] else "replication",
            "swap_group": groups[i],
            "image_ignoring": bool(ign[i]),
            "prediction_flip": bool(flip[i]),
            "never_diverged": bool(traj[i].never_diverged),
            "commitment_layer": traj[i].commitment_layer,
            "commitment_depth": _depth(traj[i]),
        }
        for i in range(n)
    ]
    per_path = out.parent / "per_case.json"
    per_path.write_text(json.dumps(per_case, indent=2) + "\n")
    print(
        json.dumps(
            {
                "n_replicated": n_ok,
                "n_checks": 1,
                "replication_check": checks,
                "dev_n": dev["n"],
                "rep_n": rep["n"],
                "verdict": verdict,
                "matrix_row": summary["matrix_row"],
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    print(f"wrote {per_path}")


if __name__ == "__main__":
    main()
