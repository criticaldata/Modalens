#!/usr/bin/env python3
"""Did ``--seed`` actually change the trained lens? (#422 proof)

#404 answered the negative the expensive way: five full training runs, then sha256 over the
checkpoints to discover they were bit-identical. This scores the positive the same way, on
four short arms, because a checkpoint hash is the only evidence that cannot be argued with.

  seeded-s0 vs seeded-s1   MUST differ    the fix works
  legacy-s0 vs legacy-s1   MUST match     the escape hatch still ignores the seed, as declared
  seeded-s0 vs legacy-s0   MUST differ    the two modes are genuinely different orders

The third pair is what stops a false pass: if the shuffle silently no-opped, seeded and legacy
at the same seed would agree, and the first check alone could still pass on optimizer noise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arm_fingerprint(arm_dir: Path) -> dict:
    """Hash what a training run produced, plus how it says it ordered its corpus."""
    ckpts = sorted((arm_dir / "checkpoints").rglob("*"))
    ckpt_files = [p for p in ckpts if p.is_file()]
    corpus = arm_dir / "train_texts.jsonl"
    run = json.loads((arm_dir / "run.json").read_text()) if (arm_dir / "run.json").is_file() else {}
    return {
        "arm": arm_dir.name,
        "n_checkpoint_files": len(ckpt_files),
        "checkpoint_sha256": hashlib.sha256(
            "".join(sha256_file(p) for p in ckpt_files).encode()).hexdigest(),
        "corpus_order_sha256": sha256_file(corpus) if corpus.is_file() else None,
        "ordering": (run.get("dataset") or {}).get("ordering"),
        "final_val_kl": (run.get("metrics") or {}).get("best_val_kl"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    arms = {name: arm_fingerprint(args.base / name)
            for name in ("seeded-s0", "seeded-s1", "legacy-s0", "legacy-s1")
            if (args.base / name).is_dir()}
    missing = {"seeded-s0", "seeded-s1", "legacy-s0", "legacy-s1"} - set(arms)
    if missing:
        raise SystemExit(f"missing arms, cannot score: {sorted(missing)}")

    def same(a, b, field):
        return arms[a][field] == arms[b][field]

    checks = {
        "seed_changes_the_corpus_order": not same("seeded-s0", "seeded-s1", "corpus_order_sha256"),
        "seed_changes_the_checkpoint": not same("seeded-s0", "seeded-s1", "checkpoint_sha256"),
        "legacy_still_ignores_the_seed": same("legacy-s0", "legacy-s1", "checkpoint_sha256"),
        "the_two_modes_really_differ": not same("seeded-s0", "legacy-s0", "corpus_order_sha256"),
    }
    passed = all(checks.values())

    if passed:
        verdict = (
            "FIXED, on hardware. Two seeds now produce different corpus orders AND different "
            "checkpoints, so a seed sweep on this trainer is no longer vacuous. --legacy-order "
            "still produces the same checkpoint at any seed, which is the declared behaviour "
            "and is what keeps every already-reported lens regenerable. The two modes differ "
            "from each other, so the shuffle is not silently a no-op. #404's negative stands "
            "for the code as it was; this is the positive for the code as it is.")
    else:
        failed = [k for k, v in checks.items() if not v]
        verdict = (
            f"NOT FIXED: {failed}. Do not close #422 on this run. If "
            "seed_changes_the_checkpoint failed while seed_changes_the_corpus_order passed, "
            "the order is being permuted but the training is insensitive to it, which is a "
            "different and more interesting bug than the one #422 reported.")

    summary = {
        "task": "#422 proof: does --seed change the trained lens?",
        "prior": ("#404 found five seeds produced bit-identical checkpoints under the "
                  "pre-fix code, which is why this check exists"),
        "arms": arms,
        "checks": checks,
        "all_passed": passed,
        "verdict": verdict,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + verdict)
    print(f"wrote {args.out}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
