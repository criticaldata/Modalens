#!/usr/bin/env python3
"""Merge the four per-cell #265 outputs into the 2x2 matrix and compute the asymmetry.

The SLURM array runs one cell per task so the four decodes backfill across free GPUs. That means
no single task can check the matrix invariants or compute the asymmetry: both need two cells at
once. This combiner is where those checks actually happen for a real array run.

THE INVARIANTS, restated because they are the reason the matrix is interpretable at all:

* Within a row the image must be byte-identical across the two report conditions. If it is not,
  a difference attributed to the report swap could be an image difference.
* Within a column the report must be identical across the two image conditions, for the mirrored
  reason.

Both are checked on the hashed provenance keys the driver writes, in cohort order. A violation
raises rather than annotating, because a matrix that fails them supports no conclusion and a
warning in a log is not a thing anyone reads before quoting the number.

The seed check is not a formality. The donor assignment is a function of the seed, so two cells
run under different seeds would carry different donor reports and the within-column invariant
would be meaningless even if the accuracies looked plausible.

CPU only, no GPU, no model load. No report text, dicom id or study id passes through here.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from modalens.schema import Pair

CELLS = ("own_own", "own_swapped", "swapped_own", "swapped_swapped")

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def patient_of(image_id: str, fallback: str) -> str:
    match = _SUBJECT_RE.search(image_id or "")
    return match.group(1) if match else fallback


def cluster_ci(
    hits: dict[str, list[float]], n_boot: int, seed: int
) -> tuple[float | None, list[float]]:
    """Patient-clustered bootstrap: resample the 293 SUBJECTS, not the 3199 cases.

    Cases from one patient share a report, an anatomy and often a label, so a case-level bootstrap
    treats correlated draws as independent and reports an interval narrower than the data supports.
    """
    groups = sorted(hits)
    if not groups:
        return None, [float("nan"), float("nan")]
    pooled = np.concatenate([np.asarray(hits[g], dtype=float) for g in groups])
    point = float(pooled.mean()) if pooled.size else None
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        drawn = [hits[g] for g in rng.choice(groups, size=len(groups), replace=True)]
        pool = np.concatenate([np.asarray(d, dtype=float) for d in drawn]) if drawn else np.array([])
        if pool.size:
            stats.append(pool.mean())
    if not stats:
        return point, [float("nan"), float("nan")]
    return point, [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def paired_gap_ci(
    a_hits: dict[str, list[float]],
    b_hits: dict[str, list[float]],
    n_boot: int,
    seed: int,
) -> dict:
    """CI on (a - b) with the SAME patients resampled for both cells on every replicate.

    The cells score one identical cohort, so the gap is paired. Bootstrapping the two arms
    independently would inflate the interval and could hide a real difference behind a spuriously
    wide band.
    """
    groups = sorted(set(a_hits) & set(b_hits))
    a_point = np.concatenate([np.asarray(a_hits[g], dtype=float) for g in groups]).mean()
    b_point = np.concatenate([np.asarray(b_hits[g], dtype=float) for g in groups]).mean()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        picked = rng.choice(groups, size=len(groups), replace=True)
        a_pool = np.concatenate([np.asarray(a_hits[g], dtype=float) for g in picked])
        b_pool = np.concatenate([np.asarray(b_hits[g], dtype=float) for g in picked])
        if a_pool.size and b_pool.size:
            diffs.append(a_pool.mean() - b_pool.mean())
    lo, hi = (
        (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
        if diffs else (float("nan"), float("nan"))
    )
    return {
        "gap": float(a_point - b_point),
        "gap_ci95": [lo, hi],
        "excludes_zero": bool(diffs) and (lo > 0 or hi < 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", required=True, help="per-cell run json files")
    ap.add_argument("--pairs", type=Path, required=True, help="pairs.json for patient grouping")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    order = [p.case_id for p in pairs]
    truth = {p.case_id: p.answer for p in pairs}
    patients = {p.case_id: patient_of(p.concordant_image_id, p.case_id) for p in pairs}

    per_cell: dict[str, dict] = {}
    meta: dict = {}
    for path in args.inputs:
        run = json.loads(Path(path).read_text())
        for cell, block in run["per_cell"].items():
            if cell in per_cell:
                raise ValueError(
                    f"cell {cell!r} appears in more than one input file. Each cell must be scored "
                    f"once, or the matrix silently averages two different decodes."
                )
            per_cell[cell] = block
        for key in ("model", "revision", "pairs_sha256", "seed"):
            if key in meta and meta[key] != run.get(key):
                raise ValueError(
                    f"inputs disagree on {key}: {meta[key]!r} vs {run.get(key)!r}. The cells must "
                    f"share one cohort, one pinned revision and one donor seed to form a matrix."
                )
            meta[key] = run.get(key)

    missing = [c for c in CELLS if c not in per_cell]
    if missing:
        raise SystemExit(
            f"incomplete matrix, missing {missing}. The asymmetry is the point of #265 and it "
            f"needs both off-diagonal cells; a partial matrix is not reportable."
        )

    # Every cell must have scored the identical cohort in the identical order, otherwise the
    # positionally-indexed provenance keys below compare different cases to each other.
    for cell, block in per_cell.items():
        preds = block["predictions"]
        if set(preds) != set(order):
            raise SystemExit(
                f"cell {cell} scored a different case set than {args.pairs} "
                f"({len(preds)} vs {len(order)} cases)"
            )
        if block["n_cases"] != len(order):
            raise SystemExit(f"cell {cell} reports n_cases={block['n_cases']}, expected {len(order)}")

    # THE MATRIX INVARIANTS. Raise, never annotate.
    invariants = []
    for a, b, keyname, what in (
        ("own_own", "own_swapped", "image_key", "image identical within the own-image row"),
        ("swapped_own", "swapped_swapped", "image_key",
         "image identical within the swapped-image row"),
        ("own_own", "swapped_own", "report_key", "report identical within the own-report column"),
        ("own_swapped", "swapped_swapped", "report_key",
         "report identical within the swapped-report column"),
    ):
        same = per_cell[a][keyname] == per_cell[b][keyname]
        invariants.append({"cells": [a, b], "invariant": what, "holds": bool(same)})
        if not same:
            n_diff = sum(
                1 for x, y in zip(per_cell[a][keyname], per_cell[b][keyname]) if x != y
            )
            raise SystemExit(
                f"INVARIANT VIOLATED: {what} ({a} vs {b}), {n_diff} cases differ. A difference "
                f"between these cells could not be attributed to the intended manipulation, so "
                f"the matrix is not interpretable. Refusing to write a result."
            )
        print(f"invariant OK: {what}", flush=True)

    # The two rows must differ in image and the two columns in report, or no manipulation was
    # applied at all. An all-invariants-pass matrix where nothing changed would look perfect.
    if per_cell["own_own"]["image_key"] == per_cell["swapped_own"]["image_key"]:
        raise SystemExit(
            "the own-image and swapped-image rows carry identical images, so no image swap was "
            "applied. Every row contrast would be a null by construction."
        )
    if per_cell["own_own"]["report_key"] == per_cell["own_swapped"]["report_key"]:
        raise SystemExit(
            "the own-report and swapped-report columns carry identical reports, so no report swap "
            "was applied. Every column contrast would be a null by construction."
        )

    scorable = [c for c in order if truth.get(c) is not None]
    cell_stats = {}
    hits_by_cell: dict[str, dict[str, list[float]]] = {}
    for cell in CELLS:
        preds = per_cell[cell]["predictions"]
        hits: dict[str, list[float]] = {}
        for case in scorable:
            hits.setdefault(patients[case], []).append(
                1.0 if preds[case] == truth[case] else 0.0
            )
        hits_by_cell[cell] = hits
        point, ci = cluster_ci(hits, args.n_boot, args.seed)
        cell_stats[cell] = {
            "cell": cell,
            "image_source": per_cell[cell]["image_source"],
            "report_source": per_cell[cell]["report_source"],
            "n_cases": len(order),
            "n_scorable": len(scorable),
            "n_patients": len(hits),
            "accuracy": point,
            "accuracy_ci95": ci,
        }
        print(f"{cell:18s} acc={point:.4f} CI=[{ci[0]:.4f}, {ci[1]:.4f}] "
              f"n={len(scorable)} patients={len(hits)}", flush=True)

    # Paired gaps for all six cell pairs, so no reading of the matrix is left uncovered.
    gaps = {}
    for i, a in enumerate(CELLS):
        for b in CELLS[i + 1:]:
            gaps[f"{a}_minus_{b}"] = paired_gap_ci(
                hits_by_cell[a], hits_by_cell[b], args.n_boot, args.seed
            )

    # THE ASYMMETRY: the quantity the text-dominance claim actually rests on. Cost of losing the
    # report vs cost of losing the image, both measured against the same own_own anchor.
    report_cost = paired_gap_ci(
        hits_by_cell["own_own"], hits_by_cell["own_swapped"], args.n_boot, args.seed
    )
    image_cost = paired_gap_ci(
        hits_by_cell["own_own"], hits_by_cell["swapped_own"], args.n_boot, args.seed
    )
    # Difference of the two costs, resampling the same patients for all four cells per replicate,
    # so the asymmetry itself gets an interval rather than being eyeballed from two others.
    groups = sorted(hits_by_cell["own_own"])
    rng = np.random.default_rng(args.seed)
    asym = []
    for _ in range(args.n_boot):
        picked = rng.choice(groups, size=len(groups), replace=True)

        def m(cell: str, picked=picked) -> float:
            return float(np.concatenate(
                [np.asarray(hits_by_cell[cell][g], dtype=float) for g in picked]
            ).mean())

        anchor = m("own_own")
        asym.append((anchor - m("own_swapped")) - (anchor - m("swapped_own")))
    a_lo, a_hi = float(np.percentile(asym, 2.5)), float(np.percentile(asym, 97.5))
    asymmetry = {
        "report_swap_cost": report_cost,
        "image_swap_cost": image_cost,
        "report_cost_minus_image_cost": report_cost["gap"] - image_cost["gap"],
        "asymmetry_ci95": [a_lo, a_hi],
        "excludes_zero": a_lo > 0 or a_hi < 0,
        "interpretation": (
            "positive means losing the report costs more than losing the image, which is "
            "text dominance as a measured fact rather than an inference from a missing image "
            "effect. An interval covering zero means neither evidence source dominates and the "
            "question prior is carrying the cohort, which would weaken the headline claim rather "
            "than support it"
        ),
    }
    print(
        f"ASYMMETRY: report-swap cost {report_cost['gap']:+.4f} vs image-swap cost "
        f"{image_cost['gap']:+.4f}, difference {asymmetry['report_cost_minus_image_cost']:+.4f} "
        f"CI=[{a_lo:.4f}, {a_hi:.4f}] excludes_zero={asymmetry['excludes_zero']}",
        flush=True,
    )

    # The floor. If swapped_swapped is already near own_own, the cohort is answerable from the
    # question alone and no evidence contrast in this matrix means much.
    floor = cell_stats["swapped_swapped"]["accuracy"]
    anchor_acc = cell_stats["own_own"]["accuracy"]
    headroom = {
        "own_own": anchor_acc,
        "swapped_swapped": floor,
        "headroom": anchor_acc - floor,
        "note": (
            "swapped_swapped keeps only the question and the prior. Small headroom means the "
            "cohort is largely answerable without either evidence source, which bounds how much "
            "any cell contrast in this matrix can be worth"
        ),
    }
    print(f"FLOOR: own_own {anchor_acc:.4f} vs swapped_swapped {floor:.4f}, "
          f"headroom {headroom['headroom']:+.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#265",
        "experiment": "EXP-M59 report-swap symmetry 2x2 matrix, combined",
        "inputs": [str(p) for p in args.inputs],
        "pairs_file": str(args.pairs),
        "model": meta.get("model"),
        "revision": meta.get("revision"),
        "pairs_sha256": meta.get("pairs_sha256"),
        "donor_seed": meta.get("seed"),
        "n_boot": args.n_boot,
        "bootstrap": "patient-clustered, resampling subjects not cases",
        "per_cell": cell_stats,
        "invariants": invariants,
        "pairwise_gaps": gaps,
        "asymmetry": asymmetry,
        "headroom": headroom,
        "phi_note": "no report text, dicom id or study id in this file",
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
