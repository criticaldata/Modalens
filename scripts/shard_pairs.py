#!/usr/bin/env python3
"""Split a pairs JSON into N contiguous shards (EXP-M57 #411).

``modalens cache`` takes ``--limit`` but has no offset, so a long cache cannot be split
across GPUs without splitting its input. This writes N shard files that partition the pairs
exactly: every pair appears in exactly one shard, and concatenating the shards in index
order reproduces the original file.

Why contiguous rather than interleaved or shuffled: the pairs file is already in its
canonical built order, and preserving that means a shard boundary cannot be mistaken for a
cohort difference. The merge step re-joins on case_id anyway, so order is not load-bearing
downstream, but a reviewer can verify the partition by inspection.

Usage:
    python3 scripts/shard_pairs.py PAIRS.json --shards 2 --out-prefix /path/pairs_shard
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def shard_pairs(pairs: list, n_shards: int) -> list[list]:
    """Partition ``pairs`` into ``n_shards`` contiguous, near-equal blocks."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    if n_shards > len(pairs):
        raise ValueError(f"cannot split {len(pairs)} pairs into {n_shards} shards")
    # ceil division, so the last shard is the short one rather than an extra tiny shard
    size = -(-len(pairs) // n_shards)
    return [pairs[i * size:(i + 1) * size] for i in range(n_shards)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    pairs = json.loads(Path(args.pairs).read_text())
    shards = shard_pairs(pairs, args.shards)

    total = sum(len(s) for s in shards)
    if total != len(pairs):
        raise SystemExit(f"partition lost pairs: {total} != {len(pairs)}")

    for index, shard in enumerate(shards):
        out = Path(f"{args.out_prefix}{index}of{args.shards}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(shard))
        print(f"shard {index}: {len(shard)} pairs -> {out}")
    print(f"total {total} pairs across {args.shards} shards (input had {len(pairs)})")


if __name__ == "__main__":
    main()
