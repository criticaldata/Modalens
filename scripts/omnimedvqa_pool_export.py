#!/usr/bin/env python3
"""Reproduce the 427-case OmniMedVQA counterfactual pool as a pairs file (#391).

The lane's shared store, ``outputs/omnimedvqa_cache/cache.npz``, has no builder in this repo:
nothing writes ``concordant_readout``, ``git log --all -S`` finds no commit that ever did, and
its schema is not ``ReadoutStore``'s, so ``modalens cache`` did not make it. Its own lane run
record says the drivers "ran ad-hoc on the H100 box and were not committed". That leaves every
OmniMedVQA number resting on a 223MB artifact nobody can regenerate or audit -- and #391 has
evidence it was built with the pre-#388 double-normed readout, so it needs replacing rather
than trusting.

This is the missing first half. The pool turns out to be fully reproducible: the adapter's
``build_manifest`` plus ``build_pairs(seed=0)`` regenerate all 427 cached case_ids exactly
(verified: 427 overlap, 0 cached-only). So the pool was never the unreproducible part -- only
the caching step was. Caching it correctly, however, is not simply a matter of pointing
``modalens cache`` at the result; see the warning below.

Emits the pairs in the CACHE'S OWN ORDER, so a store built from this file is row-aligned with
the legacy one and the two can be diffed case-for-case.

    python scripts/omnimedvqa_pool_export.py --out outputs/omnimedvqa_full/pairs_427.json

DO NOT then feed this straight to ``modalens cache`` expecting a drop-in replacement for the
legacy store. Measured: a store built that way disagrees with the legacy cache on 269/427
concordant predictions (63%) and moves the image-ignoring rate 0.9227 -> 0.7494. That is not
the readout, it is the PROMPT. The lane's own drivers render a system message and put TEXT
BEFORE THE IMAGE; ``modalens.render.messages_for`` has no system message and puts the image
first. #347 measured modality order alone moving that statistic by 0.29 on VQA-RAD.

So this script gives you the pool, not a licence to change the rendering. A replacement store
has to hold the lane's rendering fixed -- either by teaching ``modalens.render`` the
OmniMedVQA convention or by caching through the drivers' own ``render()`` -- or it is a
different experiment wearing the same name (#391).
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.pairing import build_pairs

ROOT = Path("/data/PROJECTS/modalens")
RAW = ROOT / "data/omnimedvqa/extracted/OmniMedVQA"
LEGACY_CACHE = ROOT / "outputs/omnimedvqa_cache/cache.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--legacy-cache", default=str(LEGACY_CACHE),
                    help="the store whose case_ids define the pool to reproduce")
    ap.add_argument("--manifest", default="outputs/omnimedvqa_full/manifest.csv")
    ap.add_argument("--out", default="outputs/omnimedvqa_full/pairs_427.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    want = [str(c) for c in np.load(args.legacy_cache, allow_pickle=True)["case_ids"]]

    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    O.build_manifest(args.raw, args.manifest)
    pairs, report = build_pairs(load_cases(args.manifest), seed=args.seed)
    by_case = {p.case_id: p for p in pairs}

    missing = [c for c in want if c not in by_case]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(want)} cached cases are NOT reproducible from the adapter, "
            f"so the pool cannot be rebuilt from source and the legacy store is the only record "
            f"of them. First few: {missing[:5]}")

    selected = [by_case[c] for c in want]           # cache order, so stores stay row-aligned
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps([asdict(p) for p in selected], indent=2) + "\n")

    print(json.dumps({
        "cached_pool": len(want),
        "reproduced": len(selected),
        "candidate_pairs_in_release": len(pairs),
        "pairing_report": report.summary(),
        "order": "cache order preserved, so a new store is row-aligned with the legacy one",
        "out": args.out,
    }, indent=2))


if __name__ == "__main__":
    main()
