#!/usr/bin/env python3
"""Rebuild the MIMIC-CXR test pair file under other substitute seeds (reviews 1 and 4).

The paper's discordant condition uses ONE substitute image per case, drawn by
``modalens.pairing.build_pairs`` with seed 0 (slurm/10-mimic-manifest-and-pairs.sh). Reviews 1
and 4 call a single draw a limitation. This script repeats the draw with other fixed seeds
from the SAME manifest and the same swap policy (``build_pairs_for_mimic_cxr``: same-patient
swaps excluding same-study siblings, a different CheXpert profile preferred, no random
fallback), then keeps the same ``cacheable_pairs`` filter, so every rebuilt file has the same
3,199 source cases in the same order, the same reports, questions, answers and concordant
images, and only the substitute image (with its ``swap_source`` and ``discordant_answer``)
changes.

Before writing anything it rebuilds seed 0 and requires it to be BYTE-IDENTICAL to the
reference pair file: if the manifest or the pairing code has drifted since the reference was
built, the new seeds would not be a resampling of the same design and the script stops.

Writes ``<out-dir>/mimic_test_seed<seed>.json`` per requested seed, in the same serialization
as the reference (``json.dump`` of ``Pair.__dict__`` records, no indent), plus a small report
``<out-dir>/mimic_test_seeds_report.json`` with, per seed, the file sha256, how many
substitutes differ from seed 0 and from every other seed, the swap-source and
discordant-answer counts, and the identity checks. The report holds no report text.

    python scripts/make_pair_file_seed.py --seeds 1 2
    python scripts/make_pair_file_seed.py --seeds 1 2 --check-only     # rebuild, compare, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from modalens.data import load_cases
from modalens.datasets.mimic_cxr import build_pairs_for_mimic_cxr, cacheable_pairs

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FIXED_KEYS = ("case_id", "report", "concordant_image_id", "label", "question", "answer")
SUBSTITUTE_KEYS = ("discordant_image_id", "swap_source", "discordant_answer")


def serialize(records: list[dict]) -> bytes:
    """Exactly what slurm/10 wrote: ``json.dump(list_of_dicts, fh)`` with default separators."""
    return json.dumps(records).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rebuild(cases, seed: int) -> tuple[list[dict], object]:
    pairs, report = build_pairs_for_mimic_cxr(cases, seed=seed, allow_random_fallback=False)
    return [p.__dict__ for p in cacheable_pairs(pairs)], report


def compare(records: list[dict], reference: list[dict]) -> dict:
    """Identity checks against the reference and the number of substitutes that differ."""
    if len(records) != len(reference):
        raise SystemExit(f"rebuilt file has {len(records)} pairs, reference has {len(reference)}")
    fixed_identical = {
        k: all(a[k] == b[k] for a, b in zip(records, reference)) for k in FIXED_KEYS
    }
    keys_identical = all(set(a) == set(b) for a, b in zip(records, reference))
    changed = [a["case_id"] for a, b in zip(records, reference)
               if a["discordant_image_id"] != b["discordant_image_id"]]
    return {
        "n_pairs": len(records),
        "case_ids_and_order_identical": fixed_identical["case_id"],
        "fixed_fields_identical": fixed_identical,
        "record_keys_identical": keys_identical,
        "n_substitutes_changed": len(changed),
        "n_substitutes_unchanged": len(records) - len(changed),
        "n_discordant_answer_changed": sum(
            1 for a, b in zip(records, reference) if a["discordant_answer"] != b["discordant_answer"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=WORK / "manifests" / "mimic_test.csv")
    ap.add_argument("--reference", type=Path, default=WORK / "pairs" / "mimic_test.json",
                    help="the seed-0 pair file every other MIMIC arm uses")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out-dir", type=Path, default=WORK / "pairs")
    ap.add_argument("--name", default="mimic_test_seed{seed}.json",
                    help="output file name pattern, formatted with {seed}")
    ap.add_argument("--report", type=Path, default=None,
                    help="where to write the JSON report (default <out-dir>/mimic_test_seeds_report.json)")
    ap.add_argument("--check-only", action="store_true", help="rebuild and compare, write nothing")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = ap.parse_args()
    if 0 in args.seeds:
        raise SystemExit("seed 0 is the reference; ask for other seeds")

    ref_bytes = args.reference.read_bytes()
    reference = json.loads(ref_bytes)
    ref_sha = sha256_bytes(ref_bytes)
    cases = load_cases(args.manifest)
    print(f"{len(cases)} cases from {args.manifest}; reference {args.reference} "
          f"({len(reference)} pairs, sha256 {ref_sha})", flush=True)

    # Gate: seed 0 from this manifest and this code must reproduce the reference exactly.
    recs0, rep0 = rebuild(cases, 0)
    sha0 = sha256_bytes(serialize(recs0))
    if sha0 != ref_sha:
        raise SystemExit(f"seed 0 rebuild (sha256 {sha0}) is not byte-identical to the reference "
                         f"({ref_sha}); the manifest or the pairing code has drifted, refusing to "
                         "build other seeds against a different design")
    print(f"seed 0 rebuild is byte-identical to the reference ({rep0.summary()})", flush=True)

    report = {
        "manifest": str(args.manifest), "manifest_sha256": sha256_bytes(args.manifest.read_bytes()),
        "reference": str(args.reference), "reference_sha256": ref_sha,
        "n_cases_manifest": len(cases), "n_pairs": len(reference),
        "pairing": "build_pairs_for_mimic_cxr(seed, allow_random_fallback=False) then cacheable_pairs, "
                   "same call as slurm/10-mimic-manifest-and-pairs.sh",
        "seed0_rebuild_byte_identical": True,
        "seed0_pairing_report": rep0.summary(),
        "seeds": {},
        "n_substitutes_differing_between_seeds": {},
    }
    built: dict[int, list[dict]] = {0: recs0}
    for seed in args.seeds:
        recs, rep = rebuild(cases, seed)
        built[seed] = recs
        cmp = compare(recs, reference)
        if not cmp["case_ids_and_order_identical"] or not all(cmp["fixed_fields_identical"].values()):
            raise SystemExit(f"seed {seed}: a fixed field differs from the reference: {cmp}")
        data = serialize(recs)
        out = args.out_dir / args.name.format(seed=seed)
        entry = {
            "path": str(out), "sha256": sha256_bytes(data), "size_bytes": len(data),
            "pairing_report": rep.summary(),
            "swap_source_counts": dict(Counter(r["swap_source"] for r in recs)),
            "discordant_answer_counts": dict(Counter(r["discordant_answer"] for r in recs)),
            **cmp,
        }
        report["seeds"][str(seed)] = entry
        print(f"seed {seed}: {rep.summary()}; substitutes changed vs seed 0: "
              f"{cmp['n_substitutes_changed']}/{cmp['n_pairs']}; discordant_answer changed: "
              f"{cmp['n_discordant_answer_changed']}; sha256 {entry['sha256']}", flush=True)
        if args.check_only:
            continue
        if out.exists() and not args.overwrite:
            existing = sha256_bytes(out.read_bytes())
            if existing == entry["sha256"]:
                print(f"  {out} already exists with the same content, kept", flush=True)
                continue
            raise SystemExit(f"{out} exists with different content (sha256 {existing}); "
                             "pass --overwrite to replace it")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        print(f"  wrote {out}", flush=True)

    seeds_all = sorted(built)
    for i, a in enumerate(seeds_all):
        for b in seeds_all[i + 1:]:
            n = sum(1 for x, y in zip(built[a], built[b])
                    if x["discordant_image_id"] != y["discordant_image_id"])
            report["n_substitutes_differing_between_seeds"][f"{a}_vs_{b}"] = n
    n_all_same = sum(1 for i in range(len(reference))
                     if len({built[s][i]["discordant_image_id"] for s in seeds_all}) == 1)
    report["n_cases_same_substitute_under_every_seed"] = n_all_same
    print(f"pairwise substitute differences: {report['n_substitutes_differing_between_seeds']}; "
          f"cases with the same substitute under every seed: {n_all_same}", flush=True)

    if not args.check_only:
        rep_path = args.report or (args.out_dir / "mimic_test_seeds_report.json")
        rep_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {rep_path}", flush=True)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
