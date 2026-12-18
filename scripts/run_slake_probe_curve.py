#!/usr/bin/env python3
"""SLAKE probe architecture + training-size learning curve (#183 / MIMIC #93).

Two sweeps on the per-layer image-ignoring probe over real SLAKE residuals:

  (a) Architecture: linear logistic at several L2 strengths vs a small MLP.
      If the MLP substantially beats linear, the grounding signal is not linearly
      decodable and a difference-of-means steering vector is unlikely to recover it.
  (b) Learning curve: best-layer AUROC vs training-set size (study-subsampled),
      with seed variance bands on a fixed held-out study test set.

CPU-only. Uses ``modalens.probe.fit_layer_probes`` (+ MLP variant).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.probe import LogisticProbe, MLPProbe, fit_layer_probes, patient_grouped_split
from modalens.trajectory import analyze_case


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    recalls = []
    for c in (0, 1):
        mask = y == c
        if mask.sum() > 0:
            recalls.append(float((p[mask] == c).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def _eval_layers(probes, X_te, y_te):
    aurocs, bals = [], []
    for li, probe in enumerate(probes.probes):
        sc = probe.predict_proba(X_te[:, li, :])
        pred = (sc >= 0.5).astype(int)
        aurocs.append(_auroc(y_te, sc))
        bals.append(_balanced_accuracy(y_te, pred))
    aurocs = np.array(aurocs)
    bals = np.array(bals)
    best = int(aurocs.argmax())
    return {
        "best_layer": best,
        "best_auroc": float(aurocs[best]),
        "best_balanced_acc": float(bals[best]),
        "auroc_curve": [round(float(a), 4) for a in aurocs],
        "balanced_acc_curve": [round(float(a), 4) for a in bals],
    }


def _fit_one_layer(architecture: str, X_tr, y_tr, X_te, y_te, layer: int, l2: float, hidden: int, epochs: int):
    if architecture == "linear":
        probe = LogisticProbe().fit(X_tr[:, layer, :], y_tr, l2=l2, epochs=epochs)
    else:
        probe = MLPProbe(hidden=hidden).fit(X_tr[:, layer, :], y_tr, l2=l2, epochs=epochs)
    sc = probe.predict_proba(X_te[:, layer, :])
    pred = (sc >= 0.5).astype(int)
    return {
        "auroc": _auroc(y_te, sc),
        "balanced_acc": _balanced_accuracy(y_te, pred),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument(
        "--pairs",
        default="/data/PROJECTS/modalens/data/slake/pairs_full.json",
    )
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--curve-seeds", type=int, default=10)
    ap.add_argument(
        "--train-fractions",
        default="0.15,0.25,0.4,0.6,0.8,1.0",
        help="Fractions of the train-study pool for the learning curve",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("need all_layer_residual")
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]

    X = np.nan_to_num(np.asarray(store.all_layer_residual, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n, n_layers, dim = X.shape
    y = np.array(
        [
            int(
                analyze_case(
                    str(store.case_ids[i]),
                    store.concordant[i],
                    store.discordant[i],
                    threshold=args.threshold,
                ).image_ignoring
            )
            for i in range(n)
        ],
        dtype=int,
    )
    study_ids = np.array(
        [Path(p["concordant_image_id"]).parent.name for p in ordered], dtype=object
    )

    tr, te = patient_grouped_split(
        study_ids, test_fraction=args.test_fraction, seed=args.seed
    )
    print(
        f"N={n} train={len(tr)} test={len(te)} ignoring={y.mean():.3f} "
        f"(test ignoring={y[te].mean():.3f})"
    )

    # --- (a) architecture sweep on full train ---
    arch_configs = [
        {"name": "linear_l2_1e-4", "architecture": "linear", "l2": 1e-4, "hidden": None},
        {"name": "linear_l2_1e-3", "architecture": "linear", "l2": 1e-3, "hidden": None},
        {"name": "linear_l2_1e-2", "architecture": "linear", "l2": 1e-2, "hidden": None},
        {"name": "linear_l2_1e-1", "architecture": "linear", "l2": 1e-1, "hidden": None},
        {"name": "mlp_h64_l2_1e-3", "architecture": "mlp", "l2": 1e-3, "hidden": 64},
        {"name": "mlp_h128_l2_1e-3", "architecture": "mlp", "l2": 1e-3, "hidden": 128},
    ]
    architecture_results = {}
    for cfg in arch_configs:
        print(f"architecture {cfg['name']}...")
        probes = fit_layer_probes(
            X[tr],
            y[tr],
            l2=cfg["l2"],
            epochs=args.epochs,
            architecture=cfg["architecture"],
            hidden=cfg["hidden"] or 64,
        )
        architecture_results[cfg["name"]] = {
            **cfg,
            **_eval_layers(probes, X[te], y[te]),
        }

    linear_best = architecture_results["linear_l2_1e-3"]["best_auroc"]
    mlp_best = max(
        architecture_results["mlp_h64_l2_1e-3"]["best_auroc"],
        architecture_results["mlp_h128_l2_1e-3"]["best_auroc"],
    )
    mlp_minus_linear = float(mlp_best - linear_best)
    # Prefer default linear's best layer for the learning-curve slice.
    best_layer = architecture_results["linear_l2_1e-3"]["best_layer"]

    # --- (b) learning curve at best layer (default linear) ---
    fractions = [float(x) for x in args.train_fractions.split(",")]
    train_studies = np.array(sorted({str(s) for s in study_ids[tr]}), dtype=object)
    curve = []
    for frac in fractions:
        aurocs = []
        bals = []
        n_trains = []
        for s in range(args.curve_seeds):
            rng = np.random.default_rng(args.seed + 1000 + s)
            n_take = max(2, round(frac * len(train_studies)))
            n_take = min(n_take, len(train_studies))
            chosen = set(rng.choice(train_studies, size=n_take, replace=False).tolist())
            tr_sub = np.array([i for i in tr if str(study_ids[i]) in chosen], dtype=int)
            if y[tr_sub].sum() == 0 or (y[tr_sub] == 0).sum() == 0:
                continue
            metrics = _fit_one_layer(
                "linear",
                X[tr_sub],
                y[tr_sub],
                X[te],
                y[te],
                layer=best_layer,
                l2=1e-3,
                hidden=64,
                epochs=args.epochs,
            )
            aurocs.append(metrics["auroc"])
            bals.append(metrics["balanced_acc"])
            n_trains.append(len(tr_sub))
        aurocs = np.array(aurocs, dtype=float)
        bals = np.array(bals, dtype=float)
        cell = {
            "train_fraction": frac,
            "n_train_studies_target": round(frac * len(train_studies)),
            "n_train_cases_median": float(np.median(n_trains)) if len(n_trains) else None,
            "n_seeds": len(aurocs),
            "auroc_median": float(np.median(aurocs)) if len(aurocs) else None,
            "auroc_low": float(np.quantile(aurocs, 0.05)) if len(aurocs) else None,
            "auroc_high": float(np.quantile(aurocs, 0.95)) if len(aurocs) else None,
            "balanced_acc_median": float(np.median(bals)) if len(bals) else None,
            "balanced_acc_low": float(np.quantile(bals, 0.05)) if len(bals) else None,
            "balanced_acc_high": float(np.quantile(bals, 0.95)) if len(bals) else None,
        }
        curve.append(cell)
        print(
            f"  frac={frac:.2f}: AUROC {cell['auroc_median']:.3f} "
            f"[{cell['auroc_low']:.3f}, {cell['auroc_high']:.3f}]"
        )

    # Plateau check: last vs mid fraction
    if len(curve) >= 2 and curve[0]["auroc_median"] is not None:
        gain_last_vs_half = float(curve[-1]["auroc_median"] - curve[len(curve) // 2]["auroc_median"])
    else:
        gain_last_vs_half = None

    summary = {
        "issue": 183,
        "task": "SLAKE probe architecture + training-size learning curve",
        "source_store": str(args.store),
        "n_cases": int(n),
        "n_layers": int(n_layers),
        "dim": int(dim),
        "image_ignoring_rate": float(y.mean()),
        "split": {
            "n_train": len(tr),
            "n_test": len(te),
            "n_train_studies": len(train_studies),
            "test_fraction": args.test_fraction,
            "seed": args.seed,
            "group_key": "concordant_study_id",
        },
        "architecture_sweep": architecture_results,
        "linear_vs_mlp": {
            "linear_default_best_auroc": float(linear_best),
            "mlp_best_auroc": float(mlp_best),
            "mlp_minus_linear": mlp_minus_linear,
            "mlp_substantially_beats_linear": bool(mlp_minus_linear > 0.03),
            "steering_implication": (
                "MLP substantially beats linear: image-ignoring signal may not be "
                "linearly decodable; difference-of-means steering is a weak lever."
                if mlp_minus_linear > 0.03
                else
                "Linear matches MLP within 0.03 AUROC: signal is largely linearly "
                "decodable; difference-of-means steering is a plausible intervention."
            ),
        },
        "learning_curve": {
            "architecture": "linear_l2_1e-3",
            "layer": int(best_layer),
            "n_curve_seeds": args.curve_seeds,
            "points": curve,
            "gain_full_minus_mid_auroc": gain_last_vs_half,
            "appears_data_starved": bool(
                gain_last_vs_half is not None and gain_last_vs_half > 0.03
            ),
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SLAKE probe curve (#183) ===")
    print(f"  linear best AUROC={linear_best:.3f} @L{best_layer}")
    print(f"  mlp best AUROC={mlp_best:.3f}  (mlp-linear={mlp_minus_linear:+.3f})")
    print(f"  {summary['linear_vs_mlp']['steering_implication']}")
    print(f"  data_starved={summary['learning_curve']['appears_data_starved']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
