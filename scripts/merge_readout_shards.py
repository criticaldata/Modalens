#!/usr/bin/env python3
"""Merge sharded readout stores back into one (EXP-M57 #411).

The base-Gemma cache is split across GPUs by ``shard_pairs.py``; this rejoins the resulting
stores so downstream analysis sees a single cohort.

Two things are checked rather than assumed, because both would silently produce a wrong
comparison rather than an error:

* **No duplicate case_ids across shards.** A duplicate means the shards overlapped, and the
  merged cohort would double-count those cases in every rate.
* **Identical model provenance across shards.** Shards that ran against different revisions
  are not one experiment, and merging them would average two models under one name. This is
  the same class of silent substitution #391 documented for rendering conventions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore

# fields that must agree across shards for the merge to describe a single experiment
_PROVENANCE = ("model_name", "model_revision", "prompt_version", "readout_method", "read_layer")


def merge_stores(paths: list[str]) -> ReadoutStore:
    stores = [ReadoutStore.load(p) for p in paths]
    if not stores:
        raise ValueError("no shards to merge")

    reference = stores[0]
    for path, store in zip(paths[1:], stores[1:], strict=True):
        for field in _PROVENANCE:
            want, got = getattr(reference, field), getattr(store, field)
            if want != got:
                raise ValueError(
                    f"shard provenance differs on {field!r}: {paths[0]} has {want!r}, "
                    f"{path} has {got!r}. These shards are not one experiment."
                )

    all_ids: list[str] = []
    for store in stores:
        all_ids.extend(store.case_ids)
    duplicates = {cid for cid in all_ids if all_ids.count(cid) > 1}
    if duplicates:
        raise ValueError(
            f"{len(duplicates)} case_id(s) appear in more than one shard "
            f"(e.g. {sorted(duplicates)[:3]}); the merged cohort would double-count them"
        )

    return ReadoutStore(
        case_ids=all_ids,
        concordant=np.concatenate([s.concordant for s in stores], axis=0),
        discordant=np.concatenate([s.discordant for s in stores], axis=0),
        all_layer_residual=None,  # shards are cached --no-residuals for #411
        read_layer=reference.read_layer,
        answer_labels=reference.answer_labels,
        readout_method=reference.readout_method,
        model_name=reference.model_name,
        model_revision=reference.model_revision,
        prompt_version=reference.prompt_version,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", nargs="+", help="shard .npz stores, in index order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-cases", type=int, default=None,
                    help="fail unless the merge yields exactly this many cases")
    args = ap.parse_args()

    merged = merge_stores(args.shards)
    n = len(merged.case_ids)
    if args.expect_cases is not None and n != args.expect_cases:
        raise SystemExit(f"merged {n} cases, expected {args.expect_cases}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.save(out)
    print(f"merged {len(args.shards)} shards -> {n} cases -> {out}")
    print(f"  model={merged.model_name} revision={merged.model_revision} "
          f"read_layer={merged.read_layer}")


if __name__ == "__main__":
    main()
