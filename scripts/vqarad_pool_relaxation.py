#!/usr/bin/env python3
"""VQA-RAD pool relaxation (#338; adapts MIMIC EXP-M52 #162). Read-only over the raw release.

#268 measured the ceiling under the SHIPPED rule -- one pair per normalized question, and every
image used at most once in the whole pool -- and got 66 cases. That second constraint is the
expensive one: it throws away every additional question an image could answer, which is exactly
what MIMIC #162 recovers by asking all 14 CheXpert questions of each study.

This measures what relaxing it buys, and what it costs in leakage safety. Allowing an image to
serve several questions means an image can appear in two different swap groups, and a probe split
that keeps those groups apart would still train and test on the same picture -- the #120 hazard.
So the honest unit is not the question group but the CONNECTED COMPONENT of the
image-sharing graph: groups joined by a shared image must move together through CV.

Reports, for the shipped rule and the relaxed one: pairs, cases, and the CV-group structure that
would have to be used (component count and the largest component, since one giant component would
make grouped CV useless however many cases it yields). No model is run.
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from modalens.datasets.vqarad import (
    _load_rows,
    _resolve_layout,
    _select_counterfactual_pairs,
    image_sharing_components,
    select_relaxed_pairs,
)

# Defaults are the brev-box layout the committed record was produced under (#458); the env knobs
# let slurm/68-vqarad-uncalled-drivers-458.sh run the same bare invocation on ORCD.
RAW_ROOT = Path(os.environ.get("VQARAD_RAW_ROOT", "/data/DATASETS/VQA-RAD"))
OUT = Path(os.environ.get("VQARAD_OUT", "/data/PROJECTS/modalens/outputs/vqarad_pool_relaxation"))
MINING_CEILING_268 = 66  # cases reachable by relaxing the OTHER constraint (#268), for comparison


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT,
                    help="directory holding the canonical OSF release (default: $VQARAD_RAW_ROOT)")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="directory for summary.json (default: $VQARAD_OUT)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = args.out
    metadata_path, image_dir = _resolve_layout(args.raw_root)
    rows = _load_rows(metadata_path)
    shipped = _select_counterfactual_pairs(rows, image_dir)
    relaxed = select_relaxed_pairs(rows, image_dir)

    ids = image_sharing_components(relaxed)
    sizes = defaultdict(int)
    for i in ids:
        sizes[i] += 2  # each pair contributes two cases
    comp = sorted(sizes.values(), reverse=True)
    n_shipped, n_relaxed = len(shipped) * 2, len(relaxed) * 2
    largest_share = comp[0] / n_relaxed if comp else 0.0
    # grouped CV needs enough independent components to build folds; one giant component means the
    # extra cases cannot be split from each other and buy no usable power
    usable = len(comp) >= 5 and largest_share <= 0.5

    summary = {
        "shipped_rule": {"pairs": len(shipped), "cases": n_shipped,
                         "constraint": "one pair per normalized question AND each image used at most once globally"},
        "relaxed_rule": {"pairs": len(relaxed), "cases": n_relaxed,
                         "constraint": "one pair per normalized question; an image may serve several questions (#338)"},
        "gain_cases": n_relaxed - n_shipped,
        "gain_multiple": round(n_relaxed / n_shipped, 2) if n_shipped else None,
        "image_sharing_components": len(comp),
        "largest_component_cases": comp[0] if comp else 0,
        "largest_component_share": round(largest_share, 3),
        "component_sizes_top10": comp[:10],
        "cv_grouping_required": ("connected components of the image-sharing graph, NOT the question "
                                 "swap group: relaxing the image constraint lets one image sit in two "
                                 "question groups, and splitting those apart would train and test on "
                                 "the same picture (#120)"),
        "grouping_is_usable": usable,
        "mining_ceiling_268": MINING_CEILING_268,
        "ci_narrowing_multiple": round((n_relaxed / n_shipped) ** 0.5, 3),
        "verdict": (
            f"Relaxing the one-image-once rule takes the pool from {n_shipped} to {n_relaxed} cases "
            f"({round(n_relaxed / n_shipped, 2)}x), and the grouping stays workable: "
            f"{len(comp)} independent components of the image-sharing graph, largest "
            f"{comp[0] if comp else 0} cases ({largest_share:.1%}). But it does NOT break the "
            f"ceiling. #268 measured {MINING_CEILING_268} cases by relaxing the other constraint "
            f"(several pairs per question, images still globally unique); this relaxation reaches "
            f"{n_relaxed}. Two independent relaxations landing at {min(n_relaxed, MINING_CEILING_268)}"
            f"-{max(n_relaxed, MINING_CEILING_268)} is the real finding: VQA-RAD is capped near "
            f"{MINING_CEILING_268} however the dedup is loosened, because the release simply holds "
            f"few image-decisive closed questions. "
            f"Recommendation: do NOT re-cache for this. {n_relaxed - n_shipped} extra cases narrow a "
            f"CI by about {round(((n_relaxed / n_shipped) ** 0.5 - 1) * 100)}%, while changing the "
            f"pool invalidates every committed VQA-RAD number (#263 lane, #277 matrix) and forces a "
            f"full re-run. The ceiling is the result worth reporting, not the 12 cases."
            if usable else
            f"Pool goes {n_shipped} -> {n_relaxed}, but the largest image-sharing component holds "
            f"{largest_share:.1%} of the pool, too concentrated for grouped CV: the extra cases are "
            f"chained through shared images and add rows without adding independent evidence."
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
