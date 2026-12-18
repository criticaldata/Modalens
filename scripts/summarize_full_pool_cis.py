#!/usr/bin/env python3
"""#167: bootstrap CIs on the full per-finding train-pool cache (n=12000/1875/3199).

Issue #167 asked to scale the canonical cache from 976/880/976 to the full ~7,740-pair MIMIC
train pool and attach ``modalens.stats.bootstrap_ci`` to the headline flip rate / image-
ignoring rate / commitment layer, which was "merged and unused on the headline" at the time.

By the time this driver was written, EXP-M52 (#162, PR #169) and the #167-supporting PR #168
(``--no-residuals``) had already produced a LARGER readout-only cache: 14 CheXpert findings x
every case in a split, asking each case a FIXED question rather than only its own primary
finding. On train that is 14 x 12000 = 168000 (case, finding) pairs over the same 12000 real
cases, once per finding (see ``scripts/summarize_per_finding.py``, PR #216's
``results/mimic-cxr/train-pool/{27b,4b}_summary.json``) -- already bigger than the 7,740-pair
target #167 asked for, and 12.3x the 976 canonical n it complains about. No new caching is
needed; this script is the missing CI layer on data that already exists.

Resamples PATIENTS, not cases (same convention as ``scripts/run_modality_ablation.py``'s
``bootstrap_ci``/``patient_of``): MIMIC cases cluster tightly by subject, so a case-level
bootstrap understates the interval. The patient id is not in the store (only in the pairs
file), so this script re-derives it from ``concordant_image_id`` via ``patient_of``, per
finding, and pools patients (not case rows) for the resample -- a patient with many cached
(case, finding) rows contributes all of them together in a given bootstrap draw, exactly as a
real re-run over that patient's cases would.

CPU only, no GPU, no model load; reads existing .npz stores and pairs JSON only.

Usage::

    python scripts/summarize_full_pool_cis.py --split train --model-slug 27b \
        --out results/mimic-cxr/train-pool/27b_full_pool_cis.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from modalens.datasets.mimic_cxr import CHEXPERT_LABELS
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, softmax

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def _slug(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def _predictions(logits: np.ndarray, answer_labels: list[str]) -> list[str]:
    idx = softmax(logits[:, -1, :], axis=-1).argmax(-1)
    return [answer_labels[i] for i in idx]


def _patient_of(image_id: str, case_id: str) -> str:
    """Same convention as ``scripts/run_modality_ablation.py:patient_of``: the MIMIC subject
    directory in the image path, falling back to the case id (a singleton group) when no
    such directory is found rather than silently merging unrelated cases."""
    m = _SUBJECT_RE.search(image_id or "")
    return m.group(1) if m else case_id


def _patient_bootstrap_ci(
    values: np.ndarray,
    patients: np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
    statistic=np.mean,
) -> dict:
    """Percentile CI resampling PATIENTS (not rows). Thin wrapper around the same resampling
    logic as ``run_modality_ablation.bootstrap_ci``, returning the shape ``stats.CI`` uses so
    downstream readers see one consistent CI schema. ``statistic`` defaults to the mean (flip
    rate / image-ignoring rate); pass ``np.median`` for the commitment-layer CI."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(patients)
    if uniq.size < 2:
        return {"point": float(statistic(values)), "low": float("nan"), "high": float("nan"),
                "alpha": alpha, "n_patients": int(uniq.size)}
    by_patient = {p: values[patients == p] for p in uniq}
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        boots[b] = statistic(np.concatenate([by_patient[p] for p in pick]))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "point": float(statistic(values)),
        "low": float(lo),
        "high": float(hi),
        "alpha": alpha,
        "n_patients": int(uniq.size),
    }


def load_one(store_path: Path, pairs_path: Path, threshold: float) -> dict | None:
    if not store_path.is_file() or not pairs_path.is_file():
        return None

    d = np.load(store_path, allow_pickle=True)
    concordant, discordant = d["concordant"], d["discordant"]
    case_ids = [str(c) for c in d["case_ids"]]
    answer_labels = [str(a) for a in d["answer_labels"]]

    truth = {p["case_id"]: p for p in json.load(pairs_path.open())}
    matched = [i for i, c in enumerate(case_ids) if c in truth]
    if not matched:
        return None

    pred_con = _predictions(concordant, answer_labels)
    pred_dis = _predictions(discordant, answer_labels)

    rows = []
    for i in matched:
        cid = case_ids[i]
        rec = truth[cid]
        flip = pred_con[i] != pred_dis[i]
        traj = analyze_case(cid, concordant[i], discordant[i], threshold=threshold)
        patient = _patient_of(rec.get("concordant_image_id", ""), cid)
        rows.append(
            {
                "case_id": cid,
                "patient": patient,
                "flip": flip,
                "image_ignoring": traj.image_ignoring,
                "never_diverged": traj.never_diverged,
                "commitment_layer": traj.commitment_layer,
                "n_layers": traj.n_layers,
            }
        )
    return {"rows": rows, "n_unmatched_dropped": len(case_ids) - len(matched)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None,
                     help="n in the store tag; defaults to the standard full-pool size per split")
    ap.add_argument("--model-slug", default="27b")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    default_n = {"train": 12000, "val": 1875, "test": 3199}
    limit = args.limit or default_n[args.split]

    all_rows: list[dict] = []
    n_unmatched = 0
    per_finding_n: dict[str, int] = {}
    for finding in CHEXPERT_LABELS:
        slug = _slug(finding)
        tag = f"perfinding_{slug}_{args.split}_n{limit}_{args.model_slug}"
        res = load_one(
            WORK / "stores" / f"{tag}.npz",
            WORK / "pairs" / f"mimic_{args.split}_{slug}.json",
            args.threshold,
        )
        if res is None:
            print(f"WARNING: no store/pairs for finding={finding!r} tag={tag!r}, skipping")
            continue
        all_rows.extend(res["rows"])
        n_unmatched += res["n_unmatched_dropped"]
        per_finding_n[finding] = len(res["rows"])

    if not all_rows:
        raise SystemExit(
            f"no rows collected for split={args.split} limit={limit} "
            f"model={args.model_slug}; check {WORK/'stores'}"
        )

    n = len(all_rows)
    flip = np.array([r["flip"] for r in all_rows], dtype=float)
    image_ignoring = np.array([r["image_ignoring"] for r in all_rows], dtype=float)
    never_diverged = np.array([r["never_diverged"] for r in all_rows], dtype=bool)
    patients = np.array([r["patient"] for r in all_rows])
    n_layers = all_rows[0]["n_layers"]
    commit = np.array(
        [r["commitment_layer"] if r["commitment_layer"] is not None else n_layers for r in all_rows],
        dtype=float,
    )
    diverged = ~never_diverged
    commit_div = commit[diverged]
    patients_div = patients[diverged]

    # Patient-clustered CI (the correct interval: resamples patients, not rows) alongside the
    # naive case-level ``modalens.stats.bootstrap_ci`` the issue names directly, so the width
    # difference between the two is visible rather than asserted.
    flip_ci = _patient_bootstrap_ci(flip, patients, args.n_boot, args.seed)
    flip_ci_naive = bootstrap_ci(flip, n_boot=args.n_boot, seed=args.seed)
    ignoring_ci = _patient_bootstrap_ci(image_ignoring, patients, args.n_boot, args.seed)
    ignoring_ci_naive = bootstrap_ci(image_ignoring, n_boot=args.n_boot, seed=args.seed)
    commit_ci = (
        _patient_bootstrap_ci(
            commit_div, patients_div, args.n_boot, args.seed, statistic=np.median
        )
        if commit_div.size
        else None
    )

    out = {
        "split": args.split,
        "limit": limit,
        "model_slug": args.model_slug,
        "n_findings": len(per_finding_n),
        "n_total_rows": n,
        "n_unique_patients": int(np.unique(patients).size),
        "n_unmatched_dropped": int(n_unmatched),
        "per_finding_n": per_finding_n,
        "flip_rate": flip_ci,
        "flip_rate_naive_case_level_ci": {
            "point": flip_ci_naive.point, "low": flip_ci_naive.low,
            "high": flip_ci_naive.high, "alpha": flip_ci_naive.alpha,
        },
        "image_ignoring_rate": ignoring_ci,
        "image_ignoring_rate_naive_case_level_ci": {
            "point": ignoring_ci_naive.point, "low": ignoring_ci_naive.low,
            "high": ignoring_ci_naive.high, "alpha": ignoring_ci_naive.alpha,
        },
        "median_commitment_layer_diverged_only": (
            {**commit_ci, "n_diverged_rows": int(commit_div.size)}
            if commit_ci is not None
            else None
        ),
        "never_diverged_rate": float(never_diverged.mean()),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    print(f"split={args.split} model={args.model_slug} n_rows={n} "
          f"n_patients={out['n_unique_patients']} n_findings={out['n_findings']}")
    print(f"flip_rate      = {flip_ci['point']:.4f}  95% CI [{flip_ci['low']:.4f}, {flip_ci['high']:.4f}]  "
          f"(n_patients={flip_ci['n_patients']})")
    print(f"image_ignoring = {ignoring_ci['point']:.4f}  95% CI [{ignoring_ci['low']:.4f}, "
          f"{ignoring_ci['high']:.4f}]  (n_patients={ignoring_ci['n_patients']})")
    if commit_ci is not None:
        print(f"median commit (diverged only) = {commit_ci['point']:.1f}  95% CI "
              f"[{commit_ci['low']:.1f}, {commit_ci['high']:.1f}]  (n={commit_div.size})")
    else:
        print("median commit (diverged only) = n/a, no diverged rows")
    print(f"never_diverged_rate = {out['never_diverged_rate']:.4f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
