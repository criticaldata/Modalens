#!/usr/bin/env python3
"""SLAKE commitment-layer + probe seed/subsample stability (#182 / MIMIC #85).

Re-estimates SLAKE headlines over bootstrap subsamples and probe-training seeds via
``modalens.stats.resample_stability``. Flags any signed headline whose sign flips
with the seed (the JAMBA lesson).

Headlines:
  * final-answer flip rate
  * median commitment layer (image-ignoring cases with a defined layer)
  * signed gap: median_ignoring - median_grounded (negative => ignoring commit earlier)
  * EV-01 Mann-Whitney z (ignoring vs grounded commitment layers)
  * best-layer image-ignoring probe AUROC (study-grouped split, reseeded)

CPU-only on a cached ReadoutStore with residuals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.eval import earlier_commitment_test
from modalens.probe import fit_layer_probes, patient_grouped_split
from modalens.stats import resample_stability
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


def _band(b) -> dict:
    return {
        "point": b.point,
        "low": b.low,
        "high": b.high,
        "sign_stable": b.sign_stable,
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
    ap.add_argument("--n-resamples", type=int, default=200)
    ap.add_argument("--n-probe-resamples", type=int, default=50,
                    help="Fewer probe resamples (each refits 62 layers)")
    ap.add_argument("--probe-epochs", type=int, default=100)
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if store.all_layer_residual is None:
        raise SystemExit("need all_layer_residual for probe stability")
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]

    n = len(store.case_ids)
    X = np.asarray(store.all_layer_residual, dtype=np.float32)
    traj = [
        analyze_case(
            str(store.case_ids[i]),
            store.concordant[i],
            store.discordant[i],
            threshold=args.threshold,
        )
        for i in range(n)
    ]
    ignoring = np.array([t.image_ignoring for t in traj], dtype=bool)
    # Commitment convention (#241): still-apart cases enter at the n_layers sentinel,
    # never-diverged cases (commitment_layer == 0 but the image never mattered) are
    # excluded from every commitment statistic -- their zeros drag medians and the
    # EV-01 test toward "earlier" by however many a group holds.
    n_layers = traj[0].n_layers
    commit = np.array(
        [t.commitment_layer if t.commitment_layer is not None else n_layers for t in traj],
        dtype=float,
    )
    commit_defined = np.array([not t.never_diverged for t in traj], dtype=bool)
    flip = ~ignoring  # grounded == final answer flipped
    study_ids = np.array(
        [Path(p["concordant_image_id"]).parent.name for p in ordered], dtype=object
    )
    y = ignoring.astype(int)

    print(f"N={n} ignoring={ignoring.mean():.3f} flip={flip.mean():.3f}")

    def flip_rate(rng):
        idx = rng.integers(0, n, size=n)
        return float(flip[idx].mean())

    def median_commit_ignoring(rng):
        idx = rng.integers(0, n, size=n)
        mask = ignoring[idx] & commit_defined[idx]
        vals = commit[idx][mask]
        if vals.size == 0:
            return float(n_layers)
        return float(np.median(vals))

    def median_gap_ignoring_minus_grounded(rng):
        """Signed headline: negative => ignoring commit earlier (EV-01 direction)."""
        idx = rng.integers(0, n, size=n)
        ign = commit[idx][ignoring[idx] & commit_defined[idx]]
        # still-apart grounded cases enter at the n_layers sentinel; never-diverged drop
        grd = commit[idx][~ignoring[idx] & commit_defined[idx]]
        if ign.size == 0 or grd.size == 0:
            return 0.0
        return float(np.median(ign) - np.median(grd))

    def ev01_z(rng):
        idx = rng.integers(0, n, size=n)
        ign = commit[idx][ignoring[idx] & commit_defined[idx]]
        grd = commit[idx][~ignoring[idx] & commit_defined[idx]]
        if ign.size < 2 or grd.size < 2:
            return 0.0
        return float(earlier_commitment_test(ign, grd).z)

    print(f"resampling commitment headlines ({args.n_resamples})...")
    bands = {
        "flip_rate": _band(
            resample_stability(flip_rate, n_resamples=args.n_resamples, seed=args.seed)
        ),
        "median_commitment_layer_ignoring": _band(
            resample_stability(
                median_commit_ignoring, n_resamples=args.n_resamples, seed=args.seed + 1
            )
        ),
        "median_gap_ignoring_minus_grounded": _band(
            resample_stability(
                median_gap_ignoring_minus_grounded,
                n_resamples=args.n_resamples,
                seed=args.seed + 2,
            )
        ),
        "ev01_mannwhitney_z": _band(
            resample_stability(ev01_z, n_resamples=args.n_resamples, seed=args.seed + 3)
        ),
    }

    print(f"resampling probe best-layer AUROC ({args.n_probe_resamples})...")

    def best_layer_auroc(rng):
        # Bootstrap cases, then a fresh study-grouped split + fit.
        boot = rng.integers(0, n, size=n)
        Xb, yb, sid = X[boot], y[boot], study_ids[boot]
        # Need >=2 studies on each side; retry a few times with child rng.
        for _ in range(20):
            seed_i = int(rng.integers(0, 2**31 - 1))
            try:
                tr, te = patient_grouped_split(
                    sid, test_fraction=args.test_fraction, seed=seed_i
                )
            except ValueError:
                continue
            if yb[tr].sum() == 0 or (yb[tr] == 0).sum() == 0:
                continue
            if yb[te].sum() == 0 or (yb[te] == 0).sum() == 0:
                # AUROC undefined on single-class test -> return 0.5 (non-informative)
                return 0.5
            probes = fit_layer_probes(Xb[tr], yb[tr], epochs=args.probe_epochs)
            aurocs = [
                _auroc(yb[te], probes.probes[li].predict_proba(Xb[te, li, :]))
                for li in range(Xb.shape[1])
            ]
            return float(max(aurocs))
        return 0.5

    bands["best_layer_probe_auroc"] = _band(
        resample_stability(
            best_layer_auroc, n_resamples=args.n_probe_resamples, seed=args.seed + 4
        )
    )

    # Point estimates on the full pool (not resampled) for the README.
    ign_c = commit[ignoring & commit_defined]
    grd_c = commit[~ignoring & commit_defined]
    mw = earlier_commitment_test(ign_c, grd_c)
    full = {
        "flip_rate": float(flip.mean()),
        "median_commitment_layer_ignoring": float(np.median(ign_c)) if ign_c.size else None,
        "median_commitment_layer_grounded_sentinel": float(np.median(grd_c)) if grd_c.size else None,
        "median_gap_ignoring_minus_grounded": (
            float(np.median(ign_c) - np.median(grd_c)) if ign_c.size and grd_c.size else None
        ),
        "ev01_mannwhitney_z": float(mw.z),
        "ev01_p_less": float(mw.p_less),
        "n_ignoring_with_commitment": int((ignoring & commit_defined).sum()),
        "n_grounded": int((~ignoring).sum()),
        "n_grounded_with_commitment": int((~ignoring & commit_defined).sum()),
        "n_never_diverged": int((~commit_defined).sum()),
        "never_diverged_rate": float((~commit_defined).mean()),
    }

    sign_unstable = [k for k, v in bands.items() if not v["sign_stable"]]
    summary = {
        "issue": 182,
        "task": "SLAKE commitment-layer + probe seed/subsample stability",
        "source_store": str(args.store),
        "n_cases": n,
        "n_resamples": args.n_resamples,
        "n_probe_resamples": args.n_probe_resamples,
        "threshold": args.threshold,
        "seed": args.seed,
        "full_pool_point_estimates": full,
        "stability_bands": bands,
        "sign_unstable_headlines": sign_unstable,
        "any_sign_unstable": bool(sign_unstable),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== SLAKE stability (#182) ===")
    for k, v in bands.items():
        flag = "" if v["sign_stable"] else "  ** SIGN UNSTABLE **"
        print(
            f"  {k}: median={v['point']:.4f}  "
            f"[{v['low']:.4f}, {v['high']:.4f}]  "
            f"sign_stable={v['sign_stable']}{flag}"
        )
    print(f"any_sign_unstable={summary['any_sign_unstable']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
