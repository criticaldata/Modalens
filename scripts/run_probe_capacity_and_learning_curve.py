#!/usr/bin/env python3
"""MIMIC #93: probe architecture (capacity) sweep + training-size learning curve.

Two sweeps on the per-layer image-ignoring probe, BOTH pinned to the frozen layer 20 (the
same layer ``run_frozen_protocol_stats.py`` / ``run_abstention_regime_sweep.py`` use), so
capacity or training-set size is never confounded with a layer choice that also changed. This
issue is about CAPACITY and DATA EFFICIENCY, not layer selection; #249 already showed that
picking the best layer on the same data it is scored on is a selection bonus, not a
measurement, so the layer stays fixed across every cell of both sweeps here.

(a) ARCHITECTURE SWEEP, at layer 20, pooled across every finding with a cached residual store
    (13 of 14; ``no_finding`` has no ``_resid`` store). Fits and scores, on one shared
    patient-grouped test split: linear logistic at two L2 strengths, and a one-hidden-layer MLP
    at two widths. AUROC (tie-averaged, reusing
    ``scripts.run_frozen_protocol_stats._auroc`` rather than reimplementing it -- a raw argsort
    AUROC silently breaks ties by array position, the #214 defect class) with a patient-clustered
    bootstrap CI, resampled by PATIENT never by case (same pattern as
    ``run_frozen_protocol_stats.patient_cluster_bootstrap`` /
    ``run_abstention_regime_sweep.cluster_bootstrap``; ``modalens.stats.bootstrap_ci`` resamples
    its input array uniformly, i.e. by case, so it is not used directly here).

(b) LEARNING CURVE, at layer 20, linear probe only. Subsamples the TRAIN split (patient-grouped,
    never touching test) at a geometric sequence of sizes, repeats each size at a few seeds, and
    reports test AUROC vs n with a percentile band across seeds. Tells us whether the probe's
    accuracy is data-starved, i.e. would keep climbing with more cached MIMIC cases.

WHY THIS MATTERS FOR STEERING. Every steering result elsewhere in this project
(``run_mimic_steering.py``, ``run_steering_positive_control.py``) uses a DIFFERENCE-OF-MEANS
direction, which is a LINEAR construct: it can only move the model along a direction the
grounding signal is linearly separable on. If the MLP beats linear by a nontrivial margin, the
image-ignoring signal is present but not linearly decodable, and a difference-of-means steering
vector is structurally the wrong tool for it, however well the (nonlinear) probe reads it out.
This script states that gap explicitly, with the CI (see #93's DoD).

CPU only. Reads cached ``all_layer_residual`` stores; no model load, no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_frozen_protocol_stats import _auroc, _resolve_patients  # noqa: E402

from modalens.probe import fit_layer_probes, patient_grouped_split  # noqa: E402
from modalens.trajectory import label_image_ignoring  # noqa: E402

PROBE_LAYER = 20  # frozen convention (run_frozen_protocol_stats.py, run_abstention_regime_sweep.py)

ALL_FINDINGS = (
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax", "support_devices",
)  # no_finding has no _resid store, excluded (13 of 14)


def _finding_of_resid_store(path: Path, findings: tuple[str, ...]) -> str:
    name = path.stem
    matches = [f for f in findings if f in name]
    if not matches:
        raise SystemExit(f"cannot determine finding for residual store {path}")
    # longest match wins (e.g. "pleural_effusion" over a hypothetical "pleural" substring)
    return max(matches, key=len)


def load_pool(
    store_paths: list[Path], pairs_dir: Path, findings: tuple[str, ...], layer: int,
    limit_per_finding: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool one layer's residual, the image-ignoring label, and patient id across findings.

    Returns ``(X, y, patients)`` with ``X`` shape ``(n, dim)`` (layer already sliced out).
    ``limit_per_finding`` truncates each store's cases (fast local smoke test only; the real run
    uses every case).
    """
    Xs, ys, pids = [], [], []
    for store_path in store_paths:
        finding = _finding_of_resid_store(store_path, findings)
        pairs_path = pairs_dir / f"mimic_test_{finding}.json"
        if not pairs_path.is_file():
            raise SystemExit(f"missing pairs file {pairs_path} for {store_path}")
        records = json.loads(pairs_path.read_text())

        data = np.load(store_path, allow_pickle=True)
        if "all_layer_residual" not in data.files:
            raise SystemExit(f"{store_path} has no all_layer_residual; use a _resid store")
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        resid = data["all_layer_residual"]
        if limit_per_finding is not None:
            n_take = min(limit_per_finding, len(case_ids))
            case_ids = case_ids[:n_take]
            con, dis, resid = con[:n_take], dis[:n_take], resid[:n_take]

        patients = _resolve_patients(case_ids, records)
        y = np.array(
            [label_image_ignoring(con[i], dis[i]) for i in range(len(case_ids))], dtype=int
        )
        Xs.append(resid[:, layer, :].astype(np.float32))
        ys.append(y)
        pids.append(patients)

    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(pids)


def patient_clustered_auroc_ci(
    y: np.ndarray, scores: np.ndarray, patients: np.ndarray, n_boot: int, seed: int,
) -> dict:
    """AUROC with a patient-clustered bootstrap CI, resampling patients not cases.

    ``bootstrap_ci`` resamples the array it is given uniformly at random with replacement, which
    would resample CASES; to cluster by patient instead, this resamples the patient GROUPS itself
    and builds the resampled (y, scores) pair before scoring, matching every other driver's
    patient-clustered bootstrap in this project (e.g. ``run_frozen_protocol_stats
    .patient_cluster_bootstrap``).
    """
    point = _auroc(y, scores)
    groups = np.array(sorted({str(p) for p in patients.tolist()}), dtype=object)
    index = {g: np.flatnonzero(patients == g) for g in groups}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        picked = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([index[g] for g in picked])
        val = _auroc(y[idx], scores[idx])
        if val is not None and np.isfinite(val):
            boots.append(val)
    if not boots:
        return {"point": point, "ci95": [float("nan"), float("nan")], "n_boot_valid": 0}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": point, "ci95": [float(lo), float(hi)], "n_boot_valid": len(boots)}


def fit_and_score(
    architecture: str, l2: float, hidden: int,
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
    patients_te: np.ndarray, n_boot: int, seed: int, epochs: int,
) -> dict:
    probes = fit_layer_probes(
        X_tr[:, None, :], y_tr, l2=l2, epochs=epochs, architecture=architecture, hidden=hidden,
    )
    probe = probes.probes[0]
    scores = probe.predict_proba(X_te)
    stat = patient_clustered_auroc_ci(y_te, scores, patients_te, n_boot, seed)
    return {
        "architecture": architecture,
        "l2": l2,
        "hidden": hidden if architecture == "mlp" else None,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "auroc": stat["point"],
        "auroc_ci95": stat["ci95"],
    }


def architecture_sweep(
    X: np.ndarray, y: np.ndarray, patients: np.ndarray, tr: np.ndarray, te: np.ndarray,
    n_boot: int, seed: int, epochs: int,
) -> dict:
    configs = [
        {"name": "linear_l2_1e-4", "architecture": "linear", "l2": 1e-4, "hidden": 64},
        {"name": "linear_l2_1e-2", "architecture": "linear", "l2": 1e-2, "hidden": 64},
        {"name": "mlp_h32_l2_1e-3", "architecture": "mlp", "l2": 1e-3, "hidden": 32},
        {"name": "mlp_h128_l2_1e-3", "architecture": "mlp", "l2": 1e-3, "hidden": 128},
    ]
    results = {}
    for cfg in configs:
        print(f"  architecture cell: {cfg['name']}...", flush=True)
        results[cfg["name"]] = fit_and_score(
            cfg["architecture"], cfg["l2"], cfg["hidden"],
            X[tr], y[tr], X[te], y[te], patients[te], n_boot, seed, epochs,
        )
        r = results[cfg["name"]]
        print(f"    AUROC={r['auroc']:.4f} {r['auroc_ci95']}", flush=True)
    return results


def learning_curve(
    X: np.ndarray, y: np.ndarray, patients: np.ndarray, tr: np.ndarray, te: np.ndarray,
    sizes: list[int], n_seeds: int, n_boot: int, seed: int, epochs: int, l2: float,
) -> list[dict]:
    train_patients = np.array(sorted({str(p) for p in patients[tr]}), dtype=object)
    curve = []
    for n_target in sizes:
        aurocs = []
        n_actual = []
        for s in range(n_seeds):
            rng = np.random.default_rng(seed + 10_000 + s)
            # Subsample whole patients from the train pool until at least n_target cases are
            # covered, patient-grouped so no patient straddles train/test (patient_grouped_split
            # already guarantees that at the outer level; this only subsamples WITHIN train).
            perm = rng.permutation(len(train_patients))
            chosen_patients = set()
            covered = 0
            for pi in perm:
                p = str(train_patients[pi])
                chosen_patients.add(p)
                covered += int(np.sum(patients[tr] == p))
                if covered >= n_target:
                    break
            tr_sub = tr[np.isin(patients[tr], np.array(sorted(chosen_patients), dtype=object))]
            if y[tr_sub].sum() == 0 or (y[tr_sub] == 0).sum() == 0:
                continue  # a degenerate all-one-class draw at tiny n; skip rather than fit garbage
            probes = fit_layer_probes(
                X[tr_sub][:, None, :], y[tr_sub], l2=l2, epochs=epochs, architecture="linear",
            )
            scores = probes.probes[0].predict_proba(X[te])
            auroc = _auroc(y[te], scores)
            if auroc is not None:
                aurocs.append(auroc)
                n_actual.append(int(len(tr_sub)))
        aurocs = np.array(aurocs, dtype=float)
        cell = {
            "n_train_target": int(n_target),
            "n_train_actual_median": float(np.median(n_actual)) if n_actual else None,
            "n_seeds_valid": int(len(aurocs)),
            "auroc_median": float(np.median(aurocs)) if aurocs.size else None,
            "auroc_low": float(np.quantile(aurocs, 0.05)) if aurocs.size else None,
            "auroc_high": float(np.quantile(aurocs, 0.95)) if aurocs.size else None,
        }
        curve.append(cell)
        print(
            f"  n~{n_target}: AUROC {cell['auroc_median']} "
            f"[{cell['auroc_low']}, {cell['auroc_high']}] over {cell['n_seeds_valid']} seeds",
            flush=True,
        )
    return curve


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/stores"))
    ap.add_argument("--pairs-dir", type=Path,
                     default=Path("/orcd/pool/005/sebasmos/modalens-runs/pairs"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--findings", nargs="+", default=list(ALL_FINDINGS))
    ap.add_argument("--layer", type=int, default=PROBE_LAYER)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--curve-seeds", type=int, default=5)
    ap.add_argument("--curve-sizes", type=int, nargs="+",
                     default=[300, 600, 1200, 2500, 5000, 10000, 20000])
    ap.add_argument("--limit-per-finding", type=int, default=None,
                     help="truncate each store's cases; smoke-test only, never for the real run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    store_paths = [
        args.stores_dir / f"perfinding_{f}_{args.split}_n3199_{args.variant}_resid.npz"
        for f in args.findings
    ]
    missing = [p for p in store_paths if not p.is_file()]
    if missing:
        raise SystemExit(f"missing residual store(s): {missing}")

    print(f"loading pooled layer-{args.layer} residuals from {len(store_paths)} findings...",
          flush=True)
    X, y, patients = load_pool(
        store_paths, args.pairs_dir, tuple(args.findings), args.layer,
        limit_per_finding=args.limit_per_finding,
    )
    n_patients = len(set(patients.tolist()))
    print(f"pooled N={len(y)} cases, {n_patients} patients, "
          f"image_ignoring_rate={y.mean():.4f}", flush=True)

    tr, te = patient_grouped_split(patients, test_fraction=args.test_fraction, seed=args.seed)
    print(f"split: train={len(tr)} cases / test={len(te)} cases "
          f"(test ignoring={y[te].mean():.4f})", flush=True)

    print("\n=== (a) architecture sweep @ layer", args.layer, "===", flush=True)
    arch_results = architecture_sweep(X, y, patients, tr, te, args.n_boot, args.seed, args.epochs)

    linear_cells = [k for k in arch_results if arch_results[k]["architecture"] == "linear"]
    mlp_cells = [k for k in arch_results if arch_results[k]["architecture"] == "mlp"]
    linear_best_name = max(linear_cells, key=lambda k: arch_results[k]["auroc"])
    mlp_best_name = max(mlp_cells, key=lambda k: arch_results[k]["auroc"])
    linear_best = arch_results[linear_best_name]
    mlp_best = arch_results[mlp_best_name]
    gap = float(mlp_best["auroc"] - linear_best["auroc"])
    # CI-aware gap call: does the MLP's CI lower bound clear the linear point estimate (and vice
    # versa), not just the two point estimates.
    mlp_clears_linear_ci = mlp_best["auroc_ci95"][0] > linear_best["auroc"]
    linear_clears_mlp_ci = linear_best["auroc_ci95"][0] > mlp_best["auroc"]
    gap_meaningful = bool(mlp_clears_linear_ci) and gap > 0.02

    print(f"\nlinear best: {linear_best_name} AUROC={linear_best['auroc']:.4f} "
          f"{linear_best['auroc_ci95']}", flush=True)
    print(f"mlp best:    {mlp_best_name} AUROC={mlp_best['auroc']:.4f} "
          f"{mlp_best['auroc_ci95']}", flush=True)
    print(f"gap (mlp - linear) = {gap:+.4f}, meaningful_by_ci={gap_meaningful}", flush=True)

    if gap_meaningful:
        steering_implication = (
            "The MLP's AUROC CI lower bound clears the linear point estimate: the image-ignoring "
            "signal at layer 20 is present but not fully linearly decodable. Every steering result "
            "in this project uses a difference-of-means direction, a LINEAR construct; it can only "
            "move the model along a linearly-separable axis. This gap means a linear steering "
            "vector is structurally unable to fully exploit what the (nonlinear) probe reads out, "
            "and the DOM-steering effect sizes elsewhere in this project should be read as a lower "
            "bound on what the represented signal could support, not evidence the signal is small."
        )
    else:
        steering_implication = (
            "The MLP does not clear the linear probe's CI by a meaningful margin: the "
            "image-ignoring signal at layer 20 is essentially linearly decodable. This supports "
            "using a difference-of-means (linear) steering vector as a reasonable lever for this "
            "signal; the existing DOM-steering results are not being held back by probe capacity."
        )
    print(steering_implication, flush=True)

    print("\n=== (b) learning curve @ layer", args.layer, "(linear probe) ===", flush=True)
    curve = learning_curve(
        X, y, patients, tr, te, args.curve_sizes, args.curve_seeds, args.n_boot, args.seed,
        args.epochs, l2=1e-3,
    )
    valid_curve = [c for c in curve if c["auroc_median"] is not None]
    if len(valid_curve) >= 2:
        last, mid = valid_curve[-1], valid_curve[len(valid_curve) // 2]
        gain_last_vs_mid = float(last["auroc_median"] - mid["auroc_median"])
        plateaued = gain_last_vs_mid < 0.01
    else:
        gain_last_vs_mid = None
        plateaued = None
    print(f"gain (last vs mid point) = {gain_last_vs_mid}, plateaued={plateaued}", flush=True)

    summary = {
        "issue": 93,
        "task": "probe architecture (capacity) sweep + training-size learning curve, MIMIC",
        "frozen_layer": args.layer,
        "layer_note": "held fixed across both sweeps (frozen convention); never argmax-selected "
                       "on this run's own data, the #249 guard",
        "findings_pooled": args.findings,
        "n_cases_pooled": int(len(y)),
        "n_patients_pooled": int(n_patients),
        "image_ignoring_rate": float(y.mean()),
        "split": {
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "test_fraction": args.test_fraction, "seed": args.seed,
        },
        "architecture_sweep": arch_results,
        "linear_vs_mlp": {
            "linear_best": linear_best_name,
            "mlp_best": mlp_best_name,
            "gap_mlp_minus_linear": gap,
            "mlp_ci_clears_linear_point_estimate": bool(mlp_clears_linear_ci),
            "linear_ci_clears_mlp_point_estimate": bool(linear_clears_mlp_ci),
            "gap_meaningful": gap_meaningful,
            "steering_implication": steering_implication,
        },
        "learning_curve": {
            "architecture": "linear_l2_1e-3",
            "layer": args.layer,
            "n_curve_seeds": args.curve_seeds,
            "points": curve,
            "gain_last_vs_mid_auroc": gain_last_vs_mid,
            "plateaued": plateaued,
        },
        "n_boot": args.n_boot,
        "bootstrap": "patient-clustered percentile bootstrap (resampled by patient, not case)",
        "phi_note": "aggregate statistics only; no report text, dicom id or study id in this file",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
