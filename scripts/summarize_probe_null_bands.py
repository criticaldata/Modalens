#!/usr/bin/env python3
"""Pool the #164 shuffled-label null runs into seed bands, per finding set.

The question this answers is narrow and it is the one the paper leaves open. The paper reports
that the balanced permutation null "peaks at 0.56 on 27B test, 0.69 on 27B validation, and 0.77
on the 4B model", so the supervised margin over it "ranges from +0.34 down to +0.12". Those
three readings differ in TWO ways at once (split and model), and each is a single seed, so the
spread cannot be attributed. Here the seed is the only thing that varies within a finding set,
so the across-seed spread is a clean band, and comparing the `paper` (4 findings) and `wide`
(12 findings) sets isolates the effect of widening.

A control has passed when the margin over the balanced null clears the threshold **at every
seed**, not on average. A control that passes at the mean and fails at one seed has not passed,
which is the whole point of banding it.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# The margin threshold `fit_probe.py` uses for its own pass/fail.
MARGIN_THRESHOLD = 0.05


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default="nullbands_*.json")
    args = ap.parse_args()

    runs = sorted(Path(args.in_dir).glob(args.glob))
    if not runs:
        raise SystemExit(f"no runs matched {args.glob} in {args.in_dir}")

    by_set: dict[str, list[dict]] = defaultdict(list)
    for path in runs:
        d = json.loads(path.read_text())
        # Group by finding set AND fitted-layer set. Filenames are
        # nullbands_<set>_<model>_<split>_<layertag>_seed<n>.json; pooling two different layer
        # subsets into one band would compare best-layer AUROCs picked from different candidate
        # sets, which is not a seed effect at all.
        parts = path.stem.split("_")
        set_name = f"{parts[1]}/{parts[4]}" if len(parts) >= 6 else parts[1]
        by_set[set_name].append(d)

    sets = {}
    for set_name, ds in sorted(by_set.items()):
        ds = sorted(ds, key=lambda d: d["seed"])
        seeds = [d["seed"] for d in ds]
        if len(set(seeds)) != len(seeds):
            raise SystemExit(f"duplicate seeds in set {set_name}: {seeds}")

        def col(key, ds=ds):
            return np.array([d[key] for d in ds], dtype=float)

        real = col("best_layer_auroc")
        naive_null = col("null_auroc_at_best_layer")
        bal_null = col("balanced_null_auroc_at_best_layer")
        bal_null_max = col("balanced_null_best_auroc_any_layer")
        # Folded about 0.5, recomputed here from the raw value rather than read from the run.
        # A permuted-label probe scoring 0.29 has not failed to discriminate: sign-flipped it is
        # 0.71, and a permutation has no meaningful direction, so the folded value is the honest
        # ceiling on what a label-free probe achieved. Recomputing (instead of requiring the
        # field) also means runs made before fit_probe.py started emitting it still summarize
        # correctly, since the raw value is all the fold needs.
        bal_null_folded = np.maximum(bal_null, 1.0 - bal_null)
        # Recomputed from real minus folded null for the same reason: runs made before the fold
        # landed carry an unfolded margin, and mixing the two definitions inside one band would
        # be the worst of both. This is the single definition of the #164 margin.
        margin = real - bal_null_folded
        best_layers = [int(d["best_layer"]) for d in ds]

        sets[set_name] = {
            "n_findings": ds[0]["n_findings"],
            "findings": ds[0]["findings"],
            "n_seeds": len(ds),
            "seeds": seeds,
            "n_total": ds[0]["n_total"],
            "image_ignoring_rate": ds[0]["image_ignoring_rate"],
            # Which decoder layers were actually fitted. On a subset run the best layer is
            # picked among these only, so the set has to travel with the band.
            "layer_index": ds[0].get("layer_index"),
            "layers_are_subset": ds[0].get("layers_are_subset", False),
            # The best layer is picked per seed, so it moving is itself informative: a stable
            # best layer means the probe is finding the same structure each time.
            "best_layers": best_layers,
            "best_layer_stable": len(set(best_layers)) == 1,
            "real_auroc": _band(real),
            "naive_null_auroc": _band(naive_null),
            "balanced_null_auroc_at_best_layer": _band(bal_null),
            "balanced_null_auroc_max_any_layer": _band(bal_null_max),
            # The folded value is what the margin is measured against, so it is the one to band;
            # the raw one is kept so a below-chance null stays visible.
            "balanced_null_folded_at_best_layer": _band(bal_null_folded),
            "any_seed_null_below_chance": bool((bal_null < 0.5).any()),
            "margin_over_balanced_null": _band(margin),
            # The verdict, stated the strict way: every seed must clear it.
            "passes_at_every_seed": bool((margin > MARGIN_THRESHOLD).all()),
            "n_seeds_passing": int((margin > MARGIN_THRESHOLD).sum()),
            "worst_seed_margin": float(margin.min()),
            "collapsed_any_seed": bool(any(d["collapsed_prediction"] for d in ds)),
        }

    payload = {
        "issue": 164,
        "task": "MIMIC shuffled-label probe null (control 1), seed bands per finding set",
        "margin_threshold": MARGIN_THRESHOLD,
        "n_runs": len(runs),
        "sets": sets,
    }

    # Cross-set comparison, only when both are present: does widening 4 -> 12 findings move
    # the null, and does it move it more than reseeding does?
    paper_key = next((k for k in sets if k.startswith("paper")), None)
    wide_key = next((k for k in sets if k.startswith("wide")), None)
    if paper_key and wide_key and sets[paper_key]["layer_index"] == sets[wide_key]["layer_index"]:
        p = sets[paper_key]["balanced_null_folded_at_best_layer"]
        w = sets[wide_key]["balanced_null_folded_at_best_layer"]
        widening = abs(w["median"] - p["median"])
        reseeding = max(p["spread"], w["spread"])
        payload["widening_vs_reseeding"] = {
            "balanced_null_shift_from_widening": widening,
            "worst_across_seed_spread": reseeding,
            # If widening moves the null less than reseeding does, the paper's 0.56/0.69/0.77
            # spread is seed and split noise, not a finding-count effect.
            "widening_dominated_by_seed_noise": bool(widening < reseeding),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    for set_name, s in sets.items():
        print(f"\n=== {set_name} ({s['n_findings']} findings, {s['n_seeds']} seeds, "
              f"N={s['n_total']}) ===")
        for key in ("real_auroc", "naive_null_auroc",
                    "balanced_null_auroc_at_best_layer",
                    "balanced_null_folded_at_best_layer", "margin_over_balanced_null"):
            b = s[key]
            print(f"  {key:<38} {b['median']:+.3f}  [{b['min']:+.3f}, {b['max']:+.3f}]  "
                  f"spread {b['spread']:.3f}")
        print(f"  best layers per seed: {s['best_layers']} (stable={s['best_layer_stable']})")
        print(f"  passes at every seed: {s['passes_at_every_seed']} "
              f"({s['n_seeds_passing']}/{s['n_seeds']}), worst margin {s['worst_seed_margin']:+.3f}")

    if "widening_vs_reseeding" in payload:
        w = payload["widening_vs_reseeding"]
        print(f"\nbalanced-null shift from widening 4 -> 12 findings: "
              f"{w['balanced_null_shift_from_widening']:.3f}")
        print(f"worst across-seed spread:                          "
              f"{w['worst_across_seed_spread']:.3f}")
        print(f"widening_dominated_by_seed_noise = {w['widening_dominated_by_seed_noise']}")

    print(f"\nDONE, wrote {out}")


def _band(v: np.ndarray) -> dict:
    return {
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "spread": float(v.max() - v.min()),
        "values": [round(float(x), 4) for x in v],
    }


if __name__ == "__main__":
    main()
