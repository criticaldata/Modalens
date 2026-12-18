#!/usr/bin/env python3
"""MIMIC-CXR #229: seed + subsample stability bands on the commitment-layer headline.

Mirrors SLAKE #182 / OmniMedVQA #195 / ProbMed #223 so all four datasets report the same
check. MIMIC is the primary spine and was the one dataset without it.

The quantity banded here is exactly the one the paper quotes ("the median commitment layer
is 62 of 62 for the 27B model ... the median is over the diverged cases only, and must be
read together with that fraction"), using the same three-way partition as
``scripts/summarize_per_finding.py``:

  - **never diverged**: peak divergence never exceeds the threshold, so the image never
    mattered at any depth. ``trajectory.commitment_layer`` returns 0 for these, which means
    "nothing to commit to", not "committed at layer 0". Excluded from the median, reported
    as its own fraction.
  - **diverged and reconverged**: a real commitment layer.
  - **diverged and still apart at the output**: ``commitment_layer`` returns ``None``;
    mapped to ``n_layers`` (never committed within the decoder), same as the summarizer.

Getting that partition wrong is not cosmetic: on atelectasis 62% of cases never diverge, so
pooling them in drags the median from 62 to 0 and inverts the paper's headline.

Three numbers get bands via ``stats.resample_stability`` over bootstrap resamples of the
cases (the JAMBA lesson: report a band and flag sign flips, never a bare point estimate):

1. Median commitment layer over diverged cases, the layer the localization claim names.
2. Never-diverged fraction, which the paper says must be read alongside it.
3. Image-ignoring rate, the probe's positive-class base rate.

Runs on the readout-only per-finding stores (concordant/discordant per-layer answer
distributions), which is all the commitment layer needs, so this is CPU-only: no residuals,
no GPU, no model load.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.stats import resample_stability
from modalens.trajectory import commitment_layer, divergence, label_image_ignoring


def per_case(store: ReadoutStore, threshold: float, metric: str):
    """Per-case commitment layer, diverged mask, and image-ignoring flag.

    Returns ``(commit, diverged, ignoring)``, each length N. ``commit`` uses the summarizer's
    encoding: ``n_layers`` for a case that diverged and never reconverged, otherwise the
    commitment layer. Entries where ``diverged`` is False are meaningless and callers must
    mask them out.
    """
    n_layers = int(store.concordant.shape[1])
    commit, diverged, ignoring = [], [], []
    for i in range(len(store.case_ids)):
        d = divergence(store.concordant[i], store.discordant[i], metric=metric)
        layer = commitment_layer(d, threshold=threshold)
        commit.append(n_layers if layer is None else layer)
        diverged.append(bool(d.max() > threshold))
        ignoring.append(label_image_ignoring(store.concordant[i], store.discordant[i]))
    return (
        np.array(commit, dtype=float),
        np.array(diverged, dtype=bool),
        np.array(ignoring, dtype=bool),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True, help="readout store .npz for one finding")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.05, help="TR-04 convergence threshold")
    ap.add_argument("--metric", default="tv", help="divergence metric (tv/kl/js/cosine)")
    ap.add_argument("--n-resamples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    if args.limit is not None:
        # ReadoutStore has no slicing helper; index the three arrays this driver reads.
        store.case_ids = store.case_ids[: args.limit]
        store.concordant = store.concordant[: args.limit]
        store.discordant = store.discordant[: args.limit]

    commit, diverged, ignoring = per_case(store, args.threshold, args.metric)
    n = commit.size
    n_layers = int(store.concordant.shape[1])
    observed_median = float(np.median(commit[diverged])) if diverged.any() else None

    def boot(rng):
        return rng.integers(0, n, size=n)

    def median_commitment(rng):
        idx = boot(rng)
        vals = commit[idx][diverged[idx]]
        # A resample can contain no diverged case at all on findings that almost never
        # diverge. Fall back to the observed median so the estimator stays finite;
        # resample_stability rejects non-finite values outright.
        if vals.size == 0:
            return observed_median if observed_median is not None else float(n_layers)
        return float(np.median(vals))

    def never_diverged_rate(rng):
        idx = boot(rng)
        return float((~diverged[idx]).mean())

    def ignoring_rate(rng):
        idx = boot(rng)
        return float(ignoring[idx].mean())

    bands = {}
    for name, fn in (
        ("median_commitment_layer_diverged_only", median_commitment),
        ("never_diverged_rate", never_diverged_rate),
        ("image_ignoring_rate", ignoring_rate),
    ):
        b = resample_stability(fn, n_resamples=args.n_resamples, seed=args.seed)
        bands[name] = {
            "point": b.point,
            "ci_low": b.low,
            "ci_high": b.high,
            "sign_stable": b.sign_stable,
            "ci_width": b.high - b.low,
        }
        print(f"{name:<38} {b.point:8.3f}  [{b.low:.3f}, {b.high:.3f}]  width {b.high - b.low:.3f}")

    payload = {
        "issue": 229,
        "task": "MIMIC commitment-layer seed + subsample stability",
        "store": args.store,
        "model": store.model_name,
        "revision": store.model_revision,
        "readout_method": store.readout_method,
        "n_cases": n,
        "n_layers": n_layers,
        "n_diverged": int(diverged.sum()),
        "threshold": args.threshold,
        "metric": args.metric,
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "observed": {
            "median_commitment_layer_diverged_only": observed_median,
            "never_diverged_rate": float((~diverged).mean()),
            "image_ignoring_rate": float(ignoring.mean()),
        },
        "bands": bands,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"DONE, wrote {out}")


if __name__ == "__main__":
    main()
