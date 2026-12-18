#!/usr/bin/env python3
"""Same-patient vs clinically-different swap comparison on MIMIC-CXR (EXP-M26 #83).

The DA-09 swap policy prefers a same-patient image from another study and falls back to a
clinically-different image from another patient, recorded per pair as ``swap_source``. This
compares the grounding signal (flip rate, commitment layer) between the two tiers: if the
effect holds on the same-patient tier (same anatomy and acquisition, only the pathology
differs) that is stronger causal evidence than the cross-patient tier, where gross
cross-patient image differences could drive a flip instead of the pathology swap itself.

Two things the PR #393 review asked for are reported next to the raw per-tier flip rate:

* Decisiveness (#453). ``modalens.pairing._pick_swap`` prefers a different-label candidate
  within the patient but falls back to any other-study image of the same patient, so the
  ``same_patient`` tier mixes swaps that change the asked answer with swaps that do not,
  while the ``different_label`` tier is decisive-leaning by construction. A non-decisive swap
  cannot flip, which deflates the same-patient rate, so part of a raw tier contrast is
  composition. Every MIMIC pair has carried ``discordant_answer`` since #149, so each case is
  tagged ``decisive`` (``answer != discordant_answer`` on the pairs record) and each tier also
  reports its flip rate on decisive swaps only, the quantity the canonical #83 driver
  (``scripts/summarize_swap_source_comparison.py``) calls ``flip_rate_truth_changed``. The
  pairs-record field is the asked finding's answer when the manifest asks each case about its
  own primary finding, as the EXP-M42 #97 pool does; for a per-finding manifest it tracks the
  primary finding instead (#455), and the decisive split must then come from that finding's
  manifest as ``scripts/summarize_pairing_tiers.py`` does.
* A test of the difference. Two Wilson intervals read off each other are not a test of two
  proportions (see ``modalens.stats.wilson_ci``). The tier contrast is tested with Fisher's
  exact test (``modalens.stats.fisher_exact``) on flips, on decisive flips and on the
  never-diverged counts.

Reuses ``modalens.trajectory.analyze_case`` and ``modalens.eval.commitment_layer_by_group``
(#241-safe: never-diverged cases excluded from the median). CPU only: no new model run, a
grouping and aggregation pass over an already cached ``ReadoutStore``. Writes a per-case audit
table beside ``--out`` (or at ``--per-case-out``) carrying opaque case ids only, so the tier
split and every flip can be checked without rebuilding the cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modalens.cache import ReadoutStore
from modalens.eval import commitment_layer_by_group
from modalens.stats import fisher_exact, wilson_ci
from modalens.trajectory import analyze_case

PRIMARY_TIER = "same_patient"
SECONDARY_TIER = "different_label"


def pair_records_by_case(records) -> dict[str, dict]:
    """Pair records keyed by normalized case id.

    Every record must carry ``case_id`` and ``swap_source`` and no id may repeat; both are
    hard errors rather than a silent join, since the whole comparison is a join on this key.
    """
    by_case: dict[str, dict] = {}
    for record in records:
        if not isinstance(record, dict) or "case_id" not in record or "swap_source" not in record:
            raise SystemExit("every pair record must contain case_id and swap_source")
        case_id = str(record["case_id"])
        if case_id in by_case:
            raise SystemExit(f"duplicate case_id in pair manifest: {case_id}")
        by_case[case_id] = record
    return by_case


def is_decisive(record: dict) -> bool | None:
    """Whether the swap changes the asked answer on the pairs record; None when unscorable."""
    answer, discordant = record.get("answer"), record.get("discordant_answer")
    if answer is None or discordant is None:
        return None
    return str(answer) != str(discordant)


def per_case_rows(store: ReadoutStore, by_case: dict[str, dict]) -> tuple[list[dict], list]:
    """One audit row per stored case, plus the trajectories the summary is built from."""
    rows, trajectories = [], []
    for i, raw_id in enumerate(store.case_ids):
        case_id = str(raw_id)
        if case_id not in by_case:
            raise SystemExit(f"pair manifest is missing store case_id: {case_id}")
        record = by_case[case_id]
        trajectory = analyze_case(case_id, store.concordant[i], store.discordant[i])
        trajectories.append(trajectory)
        never_diverged = bool(trajectory.never_diverged)
        commitment = (
            None if trajectory.commitment_layer is None else int(trajectory.commitment_layer)
        )
        answer, discordant = record.get("answer"), record.get("discordant_answer")
        rows.append(
            {
                "case_id": case_id,
                "swap_source": str(record["swap_source"]),
                "flipped": bool(not trajectory.image_ignoring),
                "image_ignoring": bool(trajectory.image_ignoring),
                "answer": None if answer is None else str(answer),
                "discordant_answer": None if discordant is None else str(discordant),
                "decisive": is_decisive(record),
                "commitment_layer": commitment,
                # the value the median is taken over: still-apart cases enter at n_layers and
                # never-diverged cases are excluded (#241), exactly as partition_commitment does
                "commitment_layer_used": (
                    None
                    if never_diverged
                    else (int(trajectory.n_layers) if commitment is None else commitment)
                ),
                "never_diverged": never_diverged,
                "n_layers": int(trajectory.n_layers),
            }
        )
    return rows, trajectories


def _rate(k: int, n: int) -> tuple[float | None, list[float] | None]:
    if n == 0:
        return None, None
    ci = wilson_ci(k, n)
    return ci.point, [ci.low, ci.high]


def tier_contrast(per_tier: dict) -> dict:
    """Fisher's exact test of the primary against the secondary tier.

    Tested on flips, on flips among decisive swaps and on never-diverged counts; a value is
    None when either tier is absent or the relevant denominator is zero.
    """
    a, b = per_tier.get(PRIMARY_TIER), per_tier.get(SECONDARY_TIER)

    def test(k1: int, n1: int, k2: int, n2: int) -> float | None:
        if n1 == 0 or n2 == 0:
            return None
        return fisher_exact(k1, n1 - k1, k2, n2 - k2)

    contrast = {
        "tiers": [PRIMARY_TIER, SECONDARY_TIER],
        "test": "Fisher exact, two-sided (modalens.stats.fisher_exact)",
        "flips_fisher_exact_p": None,
        "decisive_flips_fisher_exact_p": None,
        "never_diverged_fisher_exact_p": None,
    }
    if a is None or b is None:
        return contrast
    contrast["flips_fisher_exact_p"] = test(a["n_flips"], a["n"], b["n_flips"], b["n"])
    contrast["decisive_flips_fisher_exact_p"] = test(
        a["n_flips_decisive"], a["n_decisive"], b["n_flips_decisive"], b["n_decisive"]
    )
    contrast["never_diverged_fisher_exact_p"] = test(
        a["n_never_diverged"], a["n"], b["n_never_diverged"], b["n"]
    )
    return contrast


def summarize(rows: list[dict], trajectories: list) -> dict:
    """Per-tier flip rates (all swaps and decisive swaps), commitment medians and the
    tier contrast, from the per-case rows ``per_case_rows`` produced."""
    swap_sources = [row["swap_source"] for row in rows]
    by_group = commitment_layer_by_group(trajectories, swap_sources)

    per_tier = {}
    for group in by_group.groups:
        tier_rows = [row for row in rows if row["swap_source"] == group.group]
        decisive_rows = [row for row in tier_rows if row["decisive"] is True]
        n_flips = sum(1 for row in tier_rows if row["flipped"])
        n_flips_decisive = sum(1 for row in decisive_rows if row["flipped"])
        flip_rate, flip_ci = _rate(n_flips, len(tier_rows))
        decisive_rate, decisive_ci = _rate(n_flips_decisive, len(decisive_rows))
        per_tier[group.group] = {
            "n": len(tier_rows),
            "n_flips": n_flips,
            "flip_rate": flip_rate,
            "flip_rate_ci95": flip_ci,
            "n_decisive": len(decisive_rows),
            "n_non_decisive": sum(1 for row in tier_rows if row["decisive"] is False),
            "n_unscorable": sum(1 for row in tier_rows if row["decisive"] is None),
            "n_flips_decisive": n_flips_decisive,
            "flip_rate_decisive": decisive_rate,
            "flip_rate_decisive_ci95": decisive_ci,
            "n_never_diverged": sum(1 for row in tier_rows if row["never_diverged"]),
            "median_commitment_layer": group.median,
            "never_diverged_rate": group.never_diverged_rate,
        }

    return {
        "task": "EXP-M26 #83 same-patient vs clinically-different swap comparison",
        "n_cases": len(rows),
        "primary_tier": PRIMARY_TIER,
        "secondary_tier": SECONDARY_TIER,
        "decisive_definition": (
            "answer != discordant_answer on the pairs record (#453); flip_rate_decisive is the "
            "flip rate over decisive swaps only, the canonical driver's flip_rate_truth_changed"
        ),
        "per_tier": per_tier,
        "commitment_median_spread": by_group.median_spread,
        "tier_contrast": tier_contrast(per_tier),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pairs", type=Path, required=True, help="pair JSON produced by `modalens pair`")
    parser.add_argument("--store", type=Path, required=True, help="cached ReadoutStore .npz")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    parser.add_argument(
        "--per-case-out",
        type=Path,
        default=None,
        help=(
            "per-case audit JSON (default: per_case.json beside --out); carries case_id, "
            "swap_source, flipped, decisiveness and the commitment fields, no report text"
        ),
    )
    args = parser.parse_args()

    with open(args.pairs) as fh:
        by_case = pair_records_by_case(json.load(fh))
    store = ReadoutStore.load(args.store)
    rows, trajectories = per_case_rows(store, by_case)
    result = summarize(rows, trajectories)

    per_case_out = args.per_case_out or args.out.with_name("per_case.json")
    result["per_case_artifact"] = (
        per_case_out.name if per_case_out.parent == args.out.parent else str(per_case_out)
    )
    print(json.dumps(result, indent=2))
    per_case_out.parent.mkdir(parents=True, exist_ok=True)
    per_case_out.write_text(json.dumps(rows, indent=2) + "\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
