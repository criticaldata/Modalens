#!/usr/bin/env python3
"""Pool the #229 per-finding commitment-stability runs into one record.

Two distinct axes get reported and they answer different questions:

  - **Within-run band** (from ``resample_stability``): how much the number moves when the
    *cases* are resampled. This is the sampling-noise band.
  - **Across-seed spread**: how much the point estimate itself moves when only the bootstrap
    RNG seed changes. This should be near zero for a well-conditioned estimator; anything
    large means the band itself is not reproducible, which is the JAMBA failure mode.

A headline is only safe to quote when both are tight. Reported separately rather than
merged so a wide band cannot be hidden by averaging.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = (
    "median_commitment_layer_diverged_only",
    "never_diverged_rate",
    "image_ignoring_rate",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default="commitstab_*.json")
    args = ap.parse_args()

    runs = sorted(Path(args.in_dir).glob(args.glob))
    if not runs:
        raise SystemExit(f"no runs matched {args.glob} in {args.in_dir}")

    # by_finding[finding][metric] -> list of one point estimate per seed
    by_finding: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    bands: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    meta: dict[str, dict] = {}

    for path in runs:
        d = json.loads(path.read_text())
        finding = path.name.split("_")[1] if "_" in path.name else path.stem
        # Recover the finding from the store name, which is unambiguous; the filename slug
        # splits multi-word findings like enlarged_cardiomediastinum.
        stem = Path(d["store"]).stem
        finding = stem.replace("perfinding_", "").rsplit("_test_", 1)[0]
        meta.setdefault(finding, {"n_cases": d["n_cases"], "n_layers": d["n_layers"],
                                  "n_diverged": d["n_diverged"], "threshold": d["threshold"],
                                  "metric": d["metric"]})
        for m in METRICS:
            by_finding[finding][m].append(d["observed"][m])
            bands[finding][m].append((d["bands"][m]["ci_low"], d["bands"][m]["ci_high"],
                                      d["bands"][m]["point"]))

    per_finding = {}
    for finding in sorted(by_finding):
        entry = dict(meta[finding])
        entry["n_seeds"] = len(by_finding[finding][METRICS[0]])
        for m in METRICS:
            obs = np.array([v for v in by_finding[finding][m] if v is not None], dtype=float)
            lo = np.array([b[0] for b in bands[finding][m]], dtype=float)
            hi = np.array([b[1] for b in bands[finding][m]], dtype=float)
            pts = np.array([b[2] for b in bands[finding][m]], dtype=float)
            entry[m] = {
                # observed is seed-independent (it is computed on the full sample), so this
                # spread being nonzero would indicate a genuine bug, not noise.
                "observed": float(obs[0]) if obs.size else None,
                "observed_spread_across_seeds": float(obs.max() - obs.min()) if obs.size else None,
                "band_low_mean": float(lo.mean()),
                "band_high_mean": float(hi.mean()),
                "band_width_mean": float((hi - lo).mean()),
                "band_point_spread_across_seeds": float(pts.max() - pts.min()),
            }
        per_finding[finding] = entry

    # Pooled across findings, case-weighted. The commitment layer is only pooled over
    # findings that actually have diverged cases.
    weights = np.array([per_finding[f]["n_cases"] for f in per_finding], dtype=float)
    pooled = {}
    for m in METRICS:
        vals = np.array([
            per_finding[f][m]["observed"] if per_finding[f][m]["observed"] is not None else np.nan
            for f in per_finding
        ], dtype=float)
        widths = np.array([per_finding[f][m]["band_width_mean"] for f in per_finding], dtype=float)
        seed_spreads = np.array(
            [per_finding[f][m]["band_point_spread_across_seeds"] for f in per_finding], dtype=float
        )
        ok = ~np.isnan(vals)
        pooled[m] = {
            "case_weighted_mean": float((vals[ok] * weights[ok]).sum() / weights[ok].sum()),
            "min_over_findings": float(vals[ok].min()),
            "max_over_findings": float(vals[ok].max()),
            "n_findings": int(ok.sum()),
            "worst_band_width": float(widths.max()),
            "worst_seed_spread": float(seed_spreads.max()),
        }

    # The verdict the paper needs. Not "is the across-seed spread zero": at n_resamples=200
    # the band endpoints carry Monte Carlo noise of order 1/sqrt(200), so an exact-zero test
    # would flag every well-behaved estimator. The question is whether reseeding moves the
    # estimate by an amount that matters *relative to the sampling band already reported*.
    # A ratio below 1 means the seed contributes less than the case sample does, i.e. the
    # band dominates and quoting it is honest.
    seed_ratios = {}
    for m in METRICS:
        width = pooled[m]["worst_band_width"]
        spread = pooled[m]["worst_seed_spread"]
        # A zero-width band with zero spread is fully determined, not a 0/0 failure.
        seed_ratios[m] = 0.0 if width <= 0 else spread / width
    worst_ratio = max(seed_ratios.values())

    # Separately: the full-sample observed value cannot depend on the seed at all, since no
    # resampling enters it. A nonzero spread here is a bug, not noise, so it is checked hard.
    observed_drift = max(
        per_finding[f][m]["observed_spread_across_seeds"] or 0.0
        for f in per_finding for m in METRICS
    )

    payload = {
        "issue": 229,
        "task": "MIMIC commitment-layer seed + subsample stability, pooled",
        "n_runs": len(runs),
        "n_findings": len(per_finding),
        "pooled": pooled,
        "per_finding": per_finding,
        "seed_spread_over_band_width": seed_ratios,
        "worst_seed_spread_over_band_width": worst_ratio,
        # Reseeding moves the estimate less than case resampling does, so the reported band
        # is the dominant uncertainty and is safe to quote.
        "seed_noise_dominated_by_sampling": bool(worst_ratio < 1.0),
        "observed_drift_across_seeds": observed_drift,
        # Must be exactly 0: the full-sample statistic has no RNG in it.
        "observed_seed_independent": bool(observed_drift == 0.0),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    print(f"{len(runs)} runs, {len(per_finding)} findings")
    for m in METRICS:
        p = pooled[m]
        print(f"\n{m}")
        print(f"  case-weighted {p['case_weighted_mean']:.3f}  "
              f"range over findings [{p['min_over_findings']:.3f}, {p['max_over_findings']:.3f}]")
        print(f"  worst subsample band width {p['worst_band_width']:.3f}  "
              f"worst across-seed spread {p['worst_seed_spread']:.3g}")
    print(f"\nworst across-seed spread / band width = {worst_ratio:.3f}")
    print(f"seed_noise_dominated_by_sampling = {payload['seed_noise_dominated_by_sampling']}")
    print(f"observed_seed_independent        = {payload['observed_seed_independent']}")
    print(f"DONE, wrote {out}")


if __name__ == "__main__":
    main()
