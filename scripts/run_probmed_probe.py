#!/usr/bin/env python3
"""ProbMed abstention probe + AURC (PM analog of PR-01 #93 / scripts/fit_probe.py).

Question: can a linear probe on MedGemma's decoder residual stream predict, from the internal
state, when the model will be WRONG on a ProbMed yes/no question -- so its confidence can drive
selective prediction (abstain on the likely-wrong)? For the adversarial polarity "wrong" is
exactly false-premise acceptance (a hallucination), so this is the hallucination-detection probe.

Mirrors fit_probe.py's controls, which are mandatory here for the same reasons and would sink
the result if omitted:
  * IMAGE-grouped split (patient_grouped_split on ProbMed patient_id, which the adapter sets to
    the image group): no image bridges train/test, so the probe cannot key on image identity;
  * permutation-null and BALANCED permutation-null (#164): the wrong-label is imbalanced (per
    family 1.5%..57%), so a probe can score on the class marginal or the residual geometry
    alone. The real probe must beat the BALANCED null by >0.05 to count as signal.

Target is unified as y = "model was wrong" (1 = wrong):
  --polarity adversarial : wrong == said "yes" to a fake attribute (false-premise accepted)
  --polarity gt          : wrong == said "no" to a real attribute (a grounding miss)

Residual source:
  --from-store STORE : reuse all_layer_residual from a commitment run. That store keeps the
                       GT-case residuals only, so it pairs with --polarity gt and needs NO GPU.
  --cache            : render the requested cases here (GPU) and save a probe store; needed for
                       --polarity adversarial, whose residuals no commitment run kept.

AURC (area under the risk-coverage curve, lower is better) is reported alongside AUROC: AUROC is
discrimination, AURC is the selective-prediction number. The base error rate is the AURC of a
random ordering, so probe_AURC < base_error means the probe's confidence actually helps.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed, parse_label
from modalens.probe import fit_layer_probes, patient_grouped_split


def _normalize_polarity(polarity: str, model_answer: str) -> dict:
    """Polarity-normalized reading of a yes/no answer (inlined copy of probmed.normalize_polarity
    #107, so the probe runs against box installs that predate that helper). "yes" affirms a real
    attribute on a gt question (correct) but a fake one on an adversarial question (a hallucination)."""
    affirmed = str(model_answer).strip().lower().rstrip(".").startswith("y")
    return {
        "affirmed": affirmed,
        "correct": affirmed if polarity == "gt" else (not affirmed),
        "false_premise_accepted": polarity == "adversarial" and affirmed,
    }

# ---- metrics copied from scripts/fit_probe.py (kept identical so numbers are comparable) ----

def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC via the rank (Mann-Whitney U) identity; 0.5 for a degenerate single-class truth."""
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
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
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y, p = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    recalls = [float((p[y == c] == c).mean()) for c in (0, 1) if (y == c).sum() > 0]
    return float(np.mean(recalls)) if recalls else 0.0


def _aurc(y_error: np.ndarray, confidence: np.ndarray) -> float:
    """Area under the risk-coverage curve: cover most-confident first, average the running risk.

    confidence is trust (high = keep). Lower AURC is better. A random ordering yields the base
    error rate, so probe AURC below that is the selective-prediction win.
    """
    e = np.asarray(y_error).astype(float)[np.argsort(-np.asarray(confidence))]
    running_risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    return float(running_risk.mean())


# ------------------------------- residual sourcing -------------------------------

def _targets(manifest: str, polarity: str):
    """(case_ids, patient_ids, families) for the requested polarity, in pair order."""
    cases = load_cases(manifest)
    by_id = {c.case_id: c for c in cases}
    pairs, report = build_pairs_for_probmed(cases)
    pick = "gt_case_id" if polarity == "gt" else "adversarial_case_id"
    cids = [getattr(p, pick) for p in pairs]
    pids = [by_id[c].patient_id for c in cids]
    fams = [parse_label(by_id[c].label)["family"] for c in cids]
    return cids, np.array(pids, dtype=object), np.array(fams, dtype=object), by_id, report


def _y_wrong(polarity: str, model_answer: str) -> int:
    """1 if the model was wrong on this case (adversarial: accepted false premise; gt: missed)."""
    r = _normalize_polarity(polarity, model_answer)
    return int(not r["correct"])


def load_from_store(store_path: str, cids, by_id, polarity):
    """gt path: reuse all_layer_residual + concordant final answer from a commitment store."""
    if polarity != "gt":
        raise SystemExit("--from-store carries GT-case residuals only; use --cache for adversarial")
    d = np.load(store_path, allow_pickle=True)
    if "all_layer_residual" not in d.files:
        raise SystemExit(f"{store_path} has no all_layer_residual (readout-only run)")
    labels = [str(a) for a in d["answer_labels"]]
    idx = {str(c): i for i, c in enumerate(d["case_ids"])}
    resid, con = d["all_layer_residual"], d["concordant"]
    # #433: 18 call sites read all_layer_residual raw, which is correct only while stores happen
    # to be float16. Under #413's bfloat16-as-uint16 storage the raw array is a BIT PATTERN, and
    # casting it to float32 gives integers in the thousands where residuals belong. Decode on the
    # dtype rather than relying on which store the caller happens to pass.
    if resid.dtype == np.uint16:
        from modalens.residual_dtype import decode_bf16
        resid = decode_bf16(resid)
    X, y = [], []
    miss = 0
    for c in cids:
        if c not in idx:
            miss += 1
            continue
        i = idx[c]
        X.append(resid[i])
        y.append(_y_wrong(polarity, labels[int(con[i, -1, :].argmax())]))
    if miss:
        print(f"  WARNING: {miss} cases absent from store (kept {len(X)})")
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int)


def cache_residuals(cids, by_id, polarity, model, revision, probe_store, keep_layers=None):
    """adversarial path: render each case CONCORDANT here (GPU), save + return (X, y)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_probmed_commitment import _self_pair  # identical Pair construction to the cache run

    from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, MedGemmaLogitLens
    from modalens.schema import Condition

    rev = revision or (DEFAULT_REVISION if model == DEFAULT_MODEL else "main")
    renderer = MedGemmaLogitLens.load(["yes", "no"], model_name=model, revision=rev)
    # Under the #403/#413 fix the renderer hands back the bfloat16 bit pattern as uint16, which
    # must be decoded rather than reinterpreted as integers. Pre-fix renderers hand back float16
    # (and with it the layer 52-60 inf corruption of #400), so accept both and record which.
    try:
        from modalens.residual_dtype import decode_bf16
    except ImportError:
        decode_bf16 = None
    X, y = [], []
    for k, c in enumerate(cids):
        logits, resid = renderer(_self_pair(by_id[c]), Condition.CONCORDANT)
        arr = np.asarray(resid)
        if arr.dtype == np.uint16:
            if decode_bf16 is None:
                raise SystemExit("renderer returned bfloat16-as-uint16 but modalens.residual_dtype "
                                 "is missing; cannot decode residuals")
            arr = decode_bf16(arr)
        if keep_layers is not None:
            arr = arr[keep_layers, :]   # subset before accumulating: full f32 is ~8 GB/polarity
        X.append(arr.astype(np.float32))
        y.append(_y_wrong(polarity, ["yes", "no"][int(np.asarray(logits)[-1].argmax())]))
        if (k + 1) % 200 == 0:
            print(f"  cached {k + 1}/{len(cids)}", flush=True)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    if probe_store:
        np.savez_compressed(probe_store, X=X.astype("float32"), y=y, case_ids=np.array(cids, dtype=object),
                            cached_layers=np.array(keep_layers if keep_layers is not None else [], dtype=int),
                            model_name=renderer.model_name, model_revision=renderer.model_revision)
        print(f"  saved probe store -> {probe_store}")
    return X, y


# ------------------------------- probe + nulls -------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--polarity", choices=["gt", "adversarial"], required=True)
    ap.add_argument("--from-store", default=None, help="reuse residuals from a commitment store (gt)")
    ap.add_argument("--cache", action="store_true", help="render residuals here (GPU; adversarial)")
    ap.add_argument("--probe-store", default=None, help="save/load the cached probe store (.npz)")
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--layers", nargs="+", type=int, default=None,
                    help="fit only these layers (default: a coarse sweep + the commit region)")
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cached_layer_subset = None
    cids, pids, fams, by_id, report = _targets(args.manifest, args.polarity)
    print(f"polarity={args.polarity} n_target={len(cids)} pairing={report}")

    if args.probe_store and Path(args.probe_store).is_file() and not args.cache:
        d = np.load(args.probe_store, allow_pickle=True)
        X, y = d["X"].astype(np.float32), d["y"].astype(int)
        if "cached_layers" in d.files and len(d["cached_layers"]):
            cached_layer_subset = [int(v) for v in d["cached_layers"]]
        print(f"loaded probe store {args.probe_store}: X={X.shape} layers={cached_layer_subset}")
    elif args.cache:
        X, y = cache_residuals(cids, by_id, args.polarity, args.model, args.revision,
                               args.probe_store, keep_layers=args.layers)
        cached_layer_subset = args.layers
    elif args.from_store:
        X, y = load_from_store(args.from_store, cids, by_id, args.polarity)
        # keep pids/fams aligned to the cases actually found in the store
        if len(y) != len(cids):
            keep = [i for i, c in enumerate(cids)
                    if str(c) in {str(k) for k in np.load(args.from_store, allow_pickle=True)["case_ids"]}]
            pids, fams = pids[keep], fams[keep]
    else:
        raise SystemExit("need one of --from-store / --cache / an existing --probe-store")

    n, n_layers, dim = X.shape
    # Axis 1 is either all decoder layers, or -- when --cache subset them to bound memory -- just
    # the requested ones. `real_layers` maps each column back to its true decoder layer number so a
    # subset run can never be misread as a full sweep, and so `best_layer` is always a real layer.
    if cached_layer_subset is not None:
        real_layers = list(cached_layer_subset)
        if len(real_layers) != n_layers:
            raise SystemExit(f"cached {n_layers} layers but --layers named {len(real_layers)}")
    else:
        real_layers = list(range(n_layers))

    # Pre-#413 renderers cast residuals to float16, and late-layer magnitudes overflow its 65504
    # ceiling to inf (#400/#403). Fitting on inf standardizes to nan and returns a silent AUROC
    # 0.5 that reads as "no signal here". Detect and exclude rather than fit; with the #413
    # bfloat16 storage in place nothing should be excluded, and that is itself the check.
    finite_col = np.array([bool(np.isfinite(X[:, c, :]).all()) for c in range(n_layers)])
    nonfinite_layers = [real_layers[c] for c in range(n_layers) if not finite_col[c]]
    if nonfinite_layers:
        print(f"  NOTE: layers {nonfinite_layers} carry non-finite residuals (float16 overflow, "
              f"#400/#403) -> excluded from the probe")
    else:
        print("  all cached layers finite (bfloat16 storage, #413) -> no layer excluded")

    if cached_layer_subset is not None:
        keep_cols = [c for c in range(n_layers) if finite_col[c]]
    else:
        candidate = set(args.layers) if args.layers is not None else {8, 12, 16, 20, 24, 28, 32,
                                                                      36, 40, 44, 48}
        keep_cols = [c for c in range(n_layers) if c in candidate and finite_col[c]]
        dropped = sorted(layer for layer in candidate if layer not in keep_cols)
        if dropped:
            print(f"  dropped requested layers {dropped} (out of range or non-finite)")
    if not keep_cols:
        raise SystemExit("no finite layers to probe; the residual store is corrupted everywhere requested")
    layer_index = [real_layers[c] for c in keep_cols]
    X = X[:, keep_cols, :]
    n_layers = X.shape[1]

    err_rate = float(y.mean())
    print(f"N={n} dim={dim} layers_fit={layer_index} wrong_rate={err_rate:.3f} "
          f"(n_wrong={int(y.sum())}, n_right={int((y==0).sum())})")
    if y.sum() == 0 or (y == 0).sum() == 0:
        raise SystemExit("degenerate label (all-right or all-wrong); probe is undefined")

    tr, te = patient_grouped_split(pids, test_fraction=args.test_fraction, seed=args.seed)
    print(f"image-grouped split: train={len(tr)} test={len(te)} "
          f"(test wrong={int(y[te].sum())}/{len(te)})")

    maj = 1 if y[tr].mean() >= 0.5 else 0
    maj_acc = float((y[te] == maj).mean())
    base_aurc_test = float(y[te].mean())  # AURC of a random ordering on the test set

    def evaluate(train_idx, y_train):
        probes = fit_layer_probes(X[train_idx], y_train)
        au, bal, aurc, pos = [], [], [], []
        for li in range(n_layers):
            p_wrong = probes.probes[li].predict_proba(X[te, li, :])
            pred = (p_wrong >= 0.5).astype(int)
            au.append(_auroc(y[te], p_wrong))
            bal.append(_balanced_accuracy(y[te], pred))
            aurc.append(_aurc(y[te], 1.0 - p_wrong))  # confidence = 1 - P(wrong)
            pos.append(float(pred.mean()))
        return map(np.array, (au, bal, aurc, pos))

    print("fitting real-label probes ...")
    auroc, bal, aurc, pred_pos = evaluate(tr, y[tr])

    print("fitting permuted-null probes (#164) ...")
    rng = np.random.default_rng(args.seed + 1)
    yp = y[tr].copy()
    rng.shuffle(yp)
    null_auroc, _, _, _ = evaluate(tr, yp)

    print("fitting balanced-subsample permuted-null probes (#164) ...")
    tr_pos, tr_neg = tr[y[tr] == 1], tr[y[tr] == 0]
    k = min(len(tr_pos), len(tr_neg))
    bal_idx = np.concatenate([rng.choice(tr_pos, k, replace=False), rng.choice(tr_neg, k, replace=False)])
    ybp = y[bal_idx].copy()
    rng.shuffle(ybp)
    bal_null_auroc, _, _, _ = evaluate(bal_idx, ybp)

    folded = np.maximum(bal_null_auroc, 1.0 - bal_null_auroc)
    # Select the layer by SIGNAL OVER NULL (auroc - folded balanced null), not raw auroc: the deep
    # layers reach the highest auroc but the null is highest there too (geometry), so raw-argmax
    # overstates. fit_probe's rule is "real minus null at the same layer" -- so the honest best
    # layer is the one that maximizes that margin. Raw-auroc best is kept for reference.
    margin = auroc - folded
    best = int(margin.argmax())          # honest best: largest signal over the null
    best_auroc = int(auroc.argmax())     # raw-auroc best (may be a geometry layer)
    summary = {
        "polarity": args.polarity,
        "target": "false_premise_accepted" if args.polarity == "adversarial" else "grounding_miss",
        "model": args.model,
        "n_total": int(n), "n_train": len(tr), "n_test": len(te),
        "wrong_rate": err_rate, "majority_class_accuracy": maj_acc,
        "layer_index": layer_index, "layers_are_subset": True,
        "excluded_nonfinite_layers": nonfinite_layers,
        "residual_dtype_caveat": (
            "Shared renderer stores residuals as float16; late layers overflow to inf and are "
            "excluded. Probe covers the finite mid-network layers only." if nonfinite_layers else None),
        "selection": "best layer chosen by AUROC-minus-balanced-null margin (not raw AUROC)",
        "best_layer": layer_index[best],
        "best_layer_auroc": float(auroc[best]),
        "best_layer_balanced_accuracy": float(bal[best]),
        "best_layer_pred_positive_rate": float(pred_pos[best]),
        "best_layer_aurc": float(aurc[best]),
        "best_layer_margin_over_null": float(margin[best]),
        "raw_best_auroc_layer": layer_index[best_auroc],
        "raw_best_auroc": float(auroc[best_auroc]),
        "raw_best_auroc_margin_over_null": float(margin[best_auroc]),
        "margin_curve": [round(float(m), 4) for m in margin],
        "base_error_aurc": base_aurc_test,
        "aurc_improvement_over_base": float(base_aurc_test - aurc[best]),
        "null_auroc_at_best_layer": float(null_auroc[best]),
        "balanced_null_folded_at_best_layer": float(folded[best]),
        "real_minus_balanced_null_same_layer": float(auroc[best] - folded[best]),
        "beats_balanced_null": bool(auroc[best] - folded[best] > 0.05),
        "collapsed_prediction": bool(pred_pos[best] > 0.99 or pred_pos[best] < 0.01),
        "auroc_curve": [round(float(a), 4) for a in auroc],
        "aurc_curve": [round(float(a), 4) for a in aurc],
        "balanced_null_folded_curve": [round(float(a), 4) for a in folded],
    }
    # No auroc_dominance block. commitment_layer_dominance() answers "does the probe at the
    # COMMITMENT layer dominate the curve", and this script never computes a commitment layer --
    # that comes from the trajectory analysis (median 62 on this run), not from the probe. An
    # earlier version passed the probe's own best layer, which made the top-k test unfalsifiable
    # and wrote commitment_layer=28 into the output. Reinstate only with the real commitment layer.

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n=== ProbMed {args.polarity} probe ===")
    print(f"  wrong rate:              {err_rate:.3f}  (majority-class test acc {maj_acc:.3f})")
    print(f"  best layer (by margin):  {layer_index[best]} of {layer_index}")
    print(f"  best-layer AUROC:        {auroc[best]:.3f}  (balanced null {folded[best]:.3f})")
    print(f"  margin over null:        {margin[best]:+.3f}  "
          f"(beats_balanced_null={summary['beats_balanced_null']})")
    print(f"  best-layer AURC:         {aurc[best]:.3f}  (base {base_aurc_test:.3f}, "
          f"improvement {base_aurc_test - aurc[best]:+.3f})")
    print(f"  [ref] raw best-AUROC L{layer_index[best_auroc]}={auroc[best_auroc]:.3f} "
          f"but margin there only {margin[best_auroc]:+.3f} (deep-layer geometry)")
    print(f"  collapsed={summary['collapsed_prediction']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
