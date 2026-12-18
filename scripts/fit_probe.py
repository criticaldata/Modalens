#!/usr/bin/env python3
"""Per-layer image-ignoring probe on cached residuals (PR-01/02/03, #93) with the null
control (#164) built in from the start.

Given one or more per-finding residual stores (``NO_RESIDUALS=0`` runs, which carry
``all_layer_residual`` = the concordant decoder stream at every layer), this:

  1. builds the causal image-ignoring label per case from the readout trajectory,
  2. splits patient-grouped (``patient_grouped_split``, #87) so no subject bridges the
     split and the probe cannot key on patient anatomy,
  3. fits one L2 logistic probe per layer on train, evaluates on the held-out patients,
  4. reports AUROC and balanced accuracy, NOT raw accuracy, and the majority-class
     baseline, because the label is ~94% image-ignoring: a probe that predicts the
     majority everywhere scores ~0.94 raw accuracy while learning nothing (this is the
     exact trap #164 flags and the JAMBA collapse audit hit),
  5. runs a label-permutation null: refit on shuffled train labels; a real probe must beat
     it, a collapsed or leakage-driven one will not,
  6. flags collapse explicitly (probe predicting a single class on test).

Pools the given findings by default: each (case, finding) question is a separate forward
pass with its own residual and its own image-ignoring label, so pooling gives the minority
(grounded) class enough examples to fit. Patient grouping is enforced across the pool.

Run on a compute node, not the login node: it loads several GB of residuals and fits 62
logistic regressions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from modalens.probe import commitment_layer_dominance, fit_layer_probes, patient_grouped_split
from modalens.residual_dtype import load_residual_float32
from modalens.trajectory import analyze_case

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via the rank (Mann-Whitney U) identity; robust to class imbalance.

    Returns 0.5 for a degenerate single-class truth (undefined but non-informative).
    """
    y = np.asarray(y_true).astype(int)
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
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


def _slug(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def load_pool(findings: list[str], split: str, limit: int, model_slug: str, threshold: float):
    """Return (X, y, patient_ids) pooled over findings. X: (N, n_layers, dim)."""
    Xs, ys, pids = [], [], []
    for finding in findings:
        slug = _slug(finding)
        store = WORK / "stores" / f"perfinding_{slug}_{split}_n{limit}_{model_slug}_resid.npz"
        manifest = WORK / "manifests" / f"mimic_{split}_{slug}.csv"
        if not store.is_file():
            print(f"  skip {finding}: no residual store at {store.name}")
            continue
        d = np.load(store, allow_pickle=True)
        if "all_layer_residual" not in d.files:
            print(f"  skip {finding}: store has no all_layer_residual (readout-only run)")
            continue
        resid = load_residual_float32(store)  # (n, n_layers, dim), concordant
        con, dis = d["concordant"], d["discordant"]
        ids = [str(c) for c in d["case_ids"]]
        pmap = {r["case_id"]: r["patient_id"] for r in csv.DictReader(manifest.open())}
        y = np.array(
            [analyze_case(ids[i], con[i], dis[i], threshold=threshold).image_ignoring
             for i in range(len(ids))],
            dtype=int,
        )
        Xs.append(resid)
        ys.append(y)
        pids.extend(pmap.get(i, f"UNK_{i}") for i in ids)
        print(f"  {finding}: {len(ids)} cases, {y.mean():.3f} image-ignoring")
    if not Xs:
        raise SystemExit("no residual stores loaded; check --findings/--model-slug/--split")
    return np.concatenate(Xs), np.concatenate(ys), np.array(pids, dtype=object)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--findings", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=None,
        help="fit only these layer indices instead of all 62 (see the cost note below)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    print("loading residual pool...")
    X, y, pids = load_pool(args.findings, args.split, args.limit, args.model_slug, args.threshold)
    n, n_layers, dim = X.shape

    # One layer's fit is memory-bandwidth-bound, not compute-bound: LogisticProbe standardizes
    # into float64, so 500 epochs over an (18800, 5376) train matrix streams ~800 GB, measured
    # at ~4 GB/s and ~190s per layer on these nodes. All 62 layers x 3 fits (real, naive null,
    # balanced null) is therefore ~10 hours per run, and more threads do not help. When the
    # question is about specific layers (the paper quotes 20, 30, and the best layer), fitting
    # only those is the difference between a 30-minute run and an overnight one. `layer_index`
    # in the output records which original layer each curve entry refers to, so a subset run is
    # never silently read as a full sweep.
    layer_index = list(range(n_layers))
    if args.layers is not None:
        bad = [layer for layer in args.layers if not 0 <= layer < n_layers]
        if bad:
            raise SystemExit(f"--layers {bad} out of range for a {n_layers}-layer store")
        layer_index = sorted(set(args.layers))
        X = X[:, layer_index, :]
        n_layers = X.shape[1]
        print(f"fitting a SUBSET of layers: {layer_index}")
    print(f"pool: N={n} layers={n_layers} dim={dim} image-ignoring={y.mean():.3f} "
          f"(minority 'grounded' class n={int((y==0).sum())})")

    tr, te = patient_grouped_split(pids, test_fraction=args.test_fraction, seed=args.seed)
    print(f"patient-grouped split: train={len(tr)} test={len(te)} "
          f"(train grounded={int((y[tr]==0).sum())}, test grounded={int((y[te]==0).sum())})")

    maj = 1 if y[tr].mean() >= 0.5 else 0
    maj_acc = float((y[te] == maj).mean())

    def evaluate(y_train):
        probes = fit_layer_probes(X[tr], y_train)
        aurocs, bals, pred_pos = [], [], []
        for li in range(n_layers):
            sc = probes.probes[li].predict_proba(X[te, li, :])
            pred = (sc >= 0.5).astype(int)
            aurocs.append(_auroc(y[te], sc))
            bals.append(_balanced_accuracy(y[te], pred))
            pred_pos.append(float(pred.mean()))
        return np.array(aurocs), np.array(bals), np.array(pred_pos), probes

    print("fitting per-layer probes (real labels)...")
    auroc, bal, pred_pos, _ = evaluate(y[tr])

    print("fitting per-layer probes (permuted-label null, #164)...")
    rng = np.random.default_rng(args.seed + 1)
    y_perm = y[tr].copy()
    rng.shuffle(y_perm)
    null_auroc, _, _, _ = evaluate(y_perm)

    # A permutation null that stays elevated (well above 0.5) at some layers does not mean
    # the probe is broken: it means the image-ignoring label is partly written into the
    # residual GEOMETRY at those layers, so even a probe trained on shuffled labels ranks
    # test cases through the feature structure. To separate that from a mere class-imbalance
    # artifact (labels are ~94% one class), refit the null on a balanced 50/50 train
    # subsample. If the balanced null drops to ~0.5, imbalance drove the elevation; if it
    # stays high, the residual geometry itself encodes the label.
    print("fitting per-layer probes (balanced-subsample permuted null)...")
    tr_pos = tr[y[tr] == 1]
    tr_neg = tr[y[tr] == 0]
    k = min(len(tr_pos), len(tr_neg))
    bal_idx = np.concatenate([rng.choice(tr_pos, k, replace=False),
                              rng.choice(tr_neg, k, replace=False)])
    y_bal_perm = y[bal_idx].copy()
    rng.shuffle(y_bal_perm)

    def evaluate_on(train_idx, y_train):
        probes = fit_layer_probes(X[train_idx], y_train)
        au = np.array([_auroc(y[te], probes.probes[li].predict_proba(X[te, li, :]))
                       for li in range(n_layers)])
        return au

    bal_null_auroc = evaluate_on(bal_idx, y_bal_perm)

    best = int(auroc.argmax())
    # collapse: probe predicts essentially one class on test at its best layer
    collapsed = bool(pred_pos[best] > 0.99 or pred_pos[best] < 0.01)
    # honest signal: real minus the permutation null AT THE SAME LAYER, not max-vs-max
    real_minus_null_same_layer = float(auroc[best] - null_auroc[best])
    # The margin that actually decides whether the control passed. The naive null inherits the
    # 94% positive marginal and so sits well above chance for free; the balanced null is the
    # correction, so the margin over IT is the one to quote and the one to band across seeds.
    # Kept as a separate field rather than replacing the naive margin, because the gap between
    # the two is itself the evidence that rebalancing was necessary.
    #
    # AUROC is folded about 0.5 first. A permuted-label probe that scores 0.287 has NOT failed to
    # discriminate: flipping its sign gives 0.713, so it separates the classes as well as a 0.713
    # null does, and a permutation cannot have a meaningful direction anyway. Subtracting 0.287
    # raw would score an anti-correlated null as BETTER evidence than a chance null and reported
    # a +0.618 margin on the first real run, where the honest figure is +0.192. Folding is the
    # conservative reading and the only one that makes the metric monotone in "how much can a
    # label-free probe do".
    balanced_null_folded = np.maximum(bal_null_auroc, 1.0 - bal_null_auroc)
    real_minus_balanced_null_same_layer = float(auroc[best] - balanced_null_folded[best])

    summary = {
        "findings": args.findings,
        "n_findings": len(args.findings),
        "split": args.split,
        "model_slug": args.model_slug,
        # Recorded because the seed fixes BOTH the patient-grouped split and the balanced
        # subsample, so two runs that differ only in seed are genuinely different readings of
        # the null and must be distinguishable in the output (#164 band run).
        "seed": args.seed,
        "threshold": args.threshold,
        "test_fraction": args.test_fraction,
        "n_total": int(n),
        "n_train": len(tr),
        "n_test": len(te),
        "image_ignoring_rate": float(y.mean()),
        "n_grounded_total": int((y == 0).sum()),
        "majority_class_accuracy": maj_acc,
        # Which original decoder layer each curve position refers to. Equal to range(62) on a
        # full run; on a --layers subset it is the only thing that makes the curves readable,
        # and `best_layer` below is mapped through it so it is always a real layer number.
        "layer_index": layer_index,
        "layers_are_subset": args.layers is not None,
        "best_layer": layer_index[best],
        "best_layer_auroc": float(auroc[best]),
        "best_layer_balanced_accuracy": float(bal[best]),
        "best_layer_pred_positive_rate": float(pred_pos[best]),
        "null_auroc_at_best_layer": float(null_auroc[best]),
        "null_best_auroc_any_layer": float(null_auroc.max()),
        "balanced_null_auroc_at_best_layer": float(bal_null_auroc[best]),
        "balanced_null_best_auroc_any_layer": float(bal_null_auroc.max()),
        # Folded about 0.5, which is what the margin above is computed against. Reported
        # alongside the raw value so a below-chance null is visible rather than silently folded.
        "balanced_null_folded_at_best_layer": float(balanced_null_folded[best]),
        "balanced_null_folded_best_any_layer": float(balanced_null_folded.max()),
        "real_minus_null_same_layer": real_minus_null_same_layer,
        "real_minus_balanced_null_same_layer": real_minus_balanced_null_same_layer,
        "beats_null": bool(real_minus_null_same_layer > 0.05),
        # The pass/fail #164's DoD asks for, stated against the balanced null.
        "beats_balanced_null": bool(real_minus_balanced_null_same_layer > 0.05),
        "collapsed_prediction": collapsed,
        "auroc_curve": [round(float(a), 4) for a in auroc],
        "balanced_accuracy_curve": [round(float(b), 4) for b in bal],
        "null_auroc_curve": [round(float(a), 4) for a in null_auroc],
        "balanced_null_auroc_curve": [round(float(a), 4) for a in bal_null_auroc],
        "balanced_null_folded_curve": [round(float(a), 4) for a in balanced_null_folded],
    }
    # `best` is an index into the (possibly subset) curve, which is what this helper needs; its
    # own returned layer numbers are curve positions too, so they are remapped to real decoder
    # layers here rather than left to be misread as layer numbers on a subset run.
    dom = commitment_layer_dominance(auroc, best)  # placeholder; real commitment layer below
    dom["commitment_layer"] = layer_index[dom["commitment_layer"]]
    dom["best_layer"] = layer_index[dom["best_layer"]]
    summary["auroc_dominance"] = dom

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    print("\n=== per-layer image-ignoring probe (#93) ===")
    print(f"  image-ignoring rate:        {y.mean():.3f}  (majority-class test acc {maj_acc:.3f})")
    print(f"  best layer:                 {layer_index[best]} "
          f"(of {len(layer_index)} fitted, {'subset' if args.layers else 'all layers'})")
    print(f"  best-layer AUROC:           {auroc[best]:.3f}")
    print(f"  best-layer balanced acc:    {bal[best]:.3f}")
    print(f"  best-layer predicts pos:    {pred_pos[best]:.3f}  (collapsed={collapsed})")
    print(f"  permuted null @ same layer: {null_auroc[best]:.3f}   (#164 control)")
    print(f"  real minus null @ layer:    {real_minus_null_same_layer:+.3f}  "
          f"(beats_null={summary['beats_null']})")
    print(f"  balanced permuted null:     {bal_null_auroc[best]:.3f} @L{layer_index[best]}, "
          f"max {bal_null_auroc.max():.3f}  (if ~0.5, imbalance drove the elevated null)")
    print(f"  balanced null, folded:      {balanced_null_folded[best]:.3f} @L{layer_index[best]}, "
          f"max {balanced_null_folded.max():.3f}  (below-chance nulls folded up, see the note)")
    print(f"  real minus BALANCED null:   {real_minus_balanced_null_same_layer:+.3f}  "
          f"(beats_balanced_null={summary['beats_balanced_null']}, this is the #164 verdict)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
