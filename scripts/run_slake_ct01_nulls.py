#!/usr/bin/env python3
"""CT-01 null controls on real SLAKE residuals (#176 / MIMIC parallel #164).

Two credibility checks that must FAIL for probe/steering claims to be trustworthy:

1. **Shuffled-label probe.** Fit per-layer image-ignoring probes on real residuals with
   train labels permuted (``modalens.controls.shuffled_labels``). AUROC / balanced
   accuracy must sit near chance; the real-label probe must clear the null.
2. **Random-direction steering.** At a fixed layer, sweep scales for the
   difference-of-means "look at the image" direction vs ``random_unit_direction``.
   Random must not produce a comparable answer-change / flip rate.

Decode for the steering null is a CPU linear probe (residual -> final yes/no answer)
fitted on the train split only, shared by both directions, so a random-direction
failure would be about direction, not about an asymmetric decoder. Full model-side
``decode_fn`` (tuned lens) remains the #173 GPU steering claim.

Run on a compute node with the SLAKE residual store mounted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.controls import (
    control_gap,
    passes_null_control,
    random_unit_direction,
    shuffled_labels,
)
from modalens.probe import LogisticProbe, fit_layer_probes, patient_grouped_split
from modalens.steer import difference_of_means_direction, scale_sweep
from modalens.trajectory import analyze_case, final_answer, partition_commitment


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


def _study_id_from_image_path(path: str) -> str:
    """Group by concordant study folder (xmlabNNN) to avoid residual leakage."""
    return Path(path).parent.name


def _load_pairs(pairs_path: Path) -> list[dict]:
    return json.loads(pairs_path.read_text())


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
    ap.add_argument("--probe-epochs", type=int, default=200)
    ap.add_argument("--steer-layer", type=int, default=None,
                    help="Layer for steering null (default: median commitment among ignoring)")
    ap.add_argument(
        "--scales",
        default=None,
        help=(
            "Comma-separated steering scales in residual units (added as scale * unit). "
            "Default: residual-RMS-relative sweep so unit-direction steps are on-scale "
            "for MedGemma d_model residuals."
        ),
    )
    ap.add_argument("--out", required=True, help="Output summary JSON path")
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("store has no all_layer_residual; cannot run CT-01 nulls")
    pairs = _load_pairs(Path(args.pairs))
    if len(pairs) != len(store.case_ids):
        raise SystemExit(
            f"pairs/store length mismatch: {len(pairs)} vs {len(store.case_ids)}"
        )

    # Align pairs to store order by case_id.
    by_id = {p["case_id"]: p for p in pairs}
    ordered = [by_id[cid] for cid in store.case_ids]

    X = np.asarray(store.all_layer_residual, dtype=np.float32)
    n, n_layers, dim = X.shape
    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    lab_to_i = {lab: i for i, lab in enumerate(labels)}

    traj = [
        analyze_case(
            str(store.case_ids[i]),
            store.concordant[i],
            store.discordant[i],
            threshold=args.threshold,
            as_logits=True,
        )
        for i in range(n)
    ]
    y = np.array([int(t.image_ignoring) for t in traj], dtype=int)
    final_ans = np.array(
        [final_answer(store.concordant[i], as_logits=True) for i in range(n)],
        dtype=int,
    )
    gold = np.array([lab_to_i[str(p["label"]).lower()] for p in ordered], dtype=int)
    study_ids = np.array(
        [_study_id_from_image_path(p["concordant_image_id"]) for p in ordered],
        dtype=object,
    )

    print(
        f"SLAKE pool N={n} layers={n_layers} dim={dim} "
        f"image_ignoring={y.mean():.3f} grounded={int((y == 0).sum())}"
    )

    tr, te = patient_grouped_split(
        study_ids, test_fraction=args.test_fraction, seed=args.seed
    )
    print(
        f"study-grouped split: train={len(tr)} test={len(te)} "
        f"(train ignoring={int(y[tr].sum())}, test ignoring={int(y[te].sum())})"
    )

    def eval_probes(y_train: np.ndarray):
        probes = fit_layer_probes(X[tr], y_train, epochs=args.probe_epochs)
        aurocs, bals, pred_pos = [], [], []
        for li in range(n_layers):
            sc = probes.probes[li].predict_proba(X[te, li, :])
            pred = (sc >= 0.5).astype(int)
            aurocs.append(_auroc(y[te], sc))
            bals.append(_balanced_accuracy(y[te], pred))
            pred_pos.append(float(pred.mean()))
        return np.array(aurocs), np.array(bals), np.array(pred_pos)

    print("fitting real-label probes...")
    auroc, bal, pred_pos = eval_probes(y[tr])
    print("fitting shuffled-label null probes...")
    y_perm = shuffled_labels(y[tr], seed=args.seed + 1)
    null_auroc, null_bal, _ = eval_probes(y_perm)

    # A permutation has no preferred direction, so fold AUROC about 0.5
    # (same fix as MIMIC #164 / #234). Raw 0.46 is really 0.54 folded.
    null_auroc_folded = np.maximum(null_auroc, 1.0 - null_auroc)
    best = int(auroc.argmax())
    real_minus_null = float(auroc[best] - null_auroc_folded[best])
    probe_pass = bool(
        null_auroc_folded[best] < 0.60
        and passes_null_control(auroc[best], null_auroc_folded[best], margin=0.05)
    )

    # --- Steering null (CPU linear decode) ---
    # Same layer statistic as run_slake_steering.py / #241: partition_commitment over
    # image-ignoring (never-diverged excluded; still-apart enter at n_layers).
    ign_part = partition_commitment([t for t in traj if t.image_ignoring])
    if args.steer_layer is not None:
        steer_layer = int(args.steer_layer)
        steer_layer_source = "cli_pin"
    elif ign_part.median is not None:
        steer_layer = min(int(round(ign_part.median)), n_layers - 1)
        steer_layer_source = "partition_commitment.median_clamped"
    else:
        steer_layer = best
        steer_layer_source = "probe_best_layer_fallback"
    print(
        f"steering layer L={steer_layer} ({steer_layer_source}; "
        f"raw_median={ign_part.median}; n_depth={ign_part.layers.size}; "
        f"never={len(ign_part.never_diverged)} still_apart={len(ign_part.still_apart)} "
        f"reconverged={len(ign_part.reconverged)})"
    )

    R = X[:, steer_layer, :]
    # Train-only answer decoder shared by DOM and random.
    ans_probe = LogisticProbe().fit(R[tr], final_ans[tr], epochs=args.probe_epochs)

    def decode_fn(residuals: np.ndarray) -> np.ndarray:
        return (ans_probe.predict_proba(residuals) >= 0.5).astype(int)

    # Target for flip_rate: gold label; subset: image-ignoring cases that are currently wrong.
    ignoring = y.astype(bool)
    resid_rms = float(np.sqrt(np.mean(R.astype(np.float64) ** 2)))
    if args.scales:
        scales = np.array([float(x) for x in args.scales.split(",")], dtype=float)
    else:
        # Unit-direction add; MedGemma residual RMS is O(10^1–10^2), so bare
        # scales of 1–80 are invisible. Sweep fractions/multiples of RMS.
        scales = resid_rms * np.array(
            [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=float
        )
    print(f"residual RMS at L{steer_layer}={resid_rms:.3f}; scales={scales.tolist()}")

    dom = difference_of_means_direction(R, ignoring)
    rnd = random_unit_direction(dim, seed=args.seed + 2)

    print("scale-sweep DOM direction...")
    dom_sweep = scale_sweep(R, dom, scales, decode_fn, gold, subset=ignoring)
    print("scale-sweep random direction...")
    rnd_sweep = scale_sweep(R, rnd, scales, decode_fn, gold, subset=ignoring)

    # Also report raw answer-change rate on the full pool (direction vs magnitude).
    before = decode_fn(R)

    def change_rate(direction, scale: float) -> float:
        after = decode_fn(R + scale * direction.unit)
        return float((after != before).mean())

    dom_change = [change_rate(dom, float(s)) for s in scales]
    rnd_change = [change_rate(rnd, float(s)) for s in scales]

    dom_best_scale, dom_best_flip = dom_sweep.best()
    rnd_best_scale, rnd_best_flip = rnd_sweep.best()
    steer_gap = control_gap(dom_best_flip, rnd_best_flip)
    # Pass when random's best flip stays low relative to DOM (null must fail to match DOM).
    # Require DOM to actually move something so a vacuous double-zero is not a pass.
    proxy_pass = bool(
        rnd_best_flip < 0.15
        and dom_best_flip >= 0.15
        and passes_null_control(dom_best_flip, rnd_best_flip, margin=0.10)
    )

    summary = {
        "issue": 176,
        "task": "SLAKE CT-01 null controls (shuffled-label probe + random-direction steering)",
        "source_store": str(args.store),
        "n_cases": int(n),
        "n_layers": int(n_layers),
        "dim": int(dim),
        "image_ignoring_rate": float(y.mean()),
        "n_image_ignoring": int(y.sum()),
        "n_grounded": int((y == 0).sum()),
        "split": {
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "test_fraction_patients": args.test_fraction,
            "seed": args.seed,
            "group_key": "concordant_study_id",
        },
        "probe_null": {
            "best_layer": best,
            "real_auroc_at_best": float(auroc[best]),
            "real_balanced_acc_at_best": float(bal[best]),
            "null_auroc_at_best_raw": float(null_auroc[best]),
            "null_auroc_at_best": float(null_auroc_folded[best]),
            "null_balanced_acc_at_best": float(null_bal[best]),
            "null_best_auroc_any_layer_raw": float(null_auroc.max()),
            "null_best_auroc_any_layer": float(null_auroc_folded.max()),
            "real_minus_null_same_layer": real_minus_null,
            "pred_positive_rate_at_best": float(pred_pos[best]),
            "auroc_curve": [round(float(a), 4) for a in auroc],
            "null_auroc_curve": [round(float(a), 4) for a in null_auroc],
            "null_auroc_curve_folded": [round(float(a), 4) for a in null_auroc_folded],
            "balanced_acc_curve": [round(float(a), 4) for a in bal],
            "null_balanced_acc_curve": [round(float(a), 4) for a in null_bal],
            "late_decoder_plateau": {
                "layers": list(range(50, 61)),
                "real_auroc_constant": float(auroc[50]) if n_layers > 60 else None,
                "null_auroc_constant": float(null_auroc[50]) if n_layers > 60 else None,
                "note": (
                    "L50–L60 real and null AUROC match to 4 decimals (0.5128); "
                    "near-tie / degenerate residual band, not a measurement. "
                    "Best layer is 14, so the headline is unaffected."
                ),
            },
            "passes": probe_pass,
            "criterion": (
                "folded null AUROC (max(x,1-x)) at real best layer < 0.60 "
                "and real-null gap > 0.05"
            ),
        },
        "steering_null": {
            "steer_layer": steer_layer,
            "steer_layer_selection": {
                "method": steer_layer_source,
                "median_commitment_layer_raw": ign_part.median,
                "n_ignoring": int(y.sum()),
                "n_never_diverged": int(len(ign_part.never_diverged)),
                "n_still_apart": int(len(ign_part.still_apart)),
                "n_reconverged": int(len(ign_part.reconverged)),
                "n_with_commitment_depth": int(ign_part.layers.size),
                "never_diverged_rate": float(ign_part.never_diverged_rate),
            },
            "n_ignoring_with_commitment": int(ign_part.layers.size),
            "decode": "train_only_logistic_residual_to_final_answer",
            "decode_scope": "cpu_linear_decode_proxy_not_model_forward",
            "on_model_reference": (
                "none citable: the #213 record "
                "20260803T095200Z-slake-steering-L61-relative-hi was invalidated "
                "(double-norm readout, #388) and its corrected-readout rerun is pending"
            ),
            "residual_rms": resid_rms,
            "dom_raw_norm": float(np.linalg.norm(dom.raw)),
            "scales": [float(s) for s in scales],
            "dom_flip_rates": [round(float(x), 4) for x in dom_sweep.flip_rates],
            "random_flip_rates": [round(float(x), 4) for x in rnd_sweep.flip_rates],
            "dom_answer_change_rates": [round(float(x), 4) for x in dom_change],
            "random_answer_change_rates": [round(float(x), 4) for x in rnd_change],
            "dom_best_scale": float(dom_best_scale),
            "dom_best_flip": float(dom_best_flip),
            "random_best_scale": float(rnd_best_scale),
            "random_best_flip": float(rnd_best_flip),
            "dom_minus_random_best_flip": float(steer_gap),
            "proxy_pass": proxy_pass,
            "passes": proxy_pass,
            "criterion": (
                "DOM best flip >= 0.15, random best flip < 0.15, and DOM-random gap > 0.10 "
                "(CPU linear decode on residual-RMS-scaled unit directions; "
                "this is a null-control proxy, not evidence for on-model steering; "
                "GPU/model-forward steering is #173/#213)"
            ),
        },
        "overall_pass": bool(probe_pass and proxy_pass),
        "overall_pass_scope": "probe_null_and_cpu_linear_decode_proxy_only",
        "on_model_control": {
            "status": "not_tested_in_this_run",
            "reference": (
                "none citable: the #213 record "
                "20260803T095200Z-slake-steering-L61-relative-hi was invalidated "
                "(double-norm readout, #388) and its corrected-readout rerun is pending"
            ),
            "note": (
                "The CPU steering null shares a train-only decoder between DOM and random "
                "directions. It cannot establish that the model's own forward pass responds "
                "to the intervention."
            ),
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== SLAKE CT-01 nulls (#176) ===")
    print(
        f"  probe: real AUROC={auroc[best]:.3f} null={null_auroc[best]:.3f} "
        f"gap={real_minus_null:+.3f}  PASS={probe_pass}"
    )
    print(
        f"  steer: DOM best flip={dom_best_flip:.3f}@s={dom_best_scale:g}  "
        f"random best flip={rnd_best_flip:.3f}@s={rnd_best_scale:g}  PASS={proxy_pass}"
    )
    print(f"  proxy_pass={proxy_pass}")
    print(f"  overall_pass={summary['overall_pass']} (scope={summary['overall_pass_scope']})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
