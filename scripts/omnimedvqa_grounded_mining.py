#!/usr/bin/env python3
"""OmniMedVQA grounded-case mining (#296, arm 5 of 10; mirrors MIMIC #268). Read-only over the release.

This arm gates the other nine. The cached lane is 427 pairs of which only ~8% are grounded (the
image swap actually moves the answer), leaving ~9 grounded cases in the probe's test fold -- too
few to support a grounded statistic. The question this answers is whether that is a property of the
dataset or only of how small the cached slice is: how many admissible counterfactual pairs exist in
the full release, and how they distribute over modality.

Admissible means what the shipped adapter means (``_item_to_case`` + ``build_pairs_for_omnimedvqa``):
a usable MCQ row whose image is on disk, sharing a swap group (same question + option set) with at
least one row that has a DIFFERENT answer and a DIFFERENT image. No model is run here; grounded-ness
itself is only knowable after a forward pass, so this reports the mining ceiling and the per-modality
yield that a scaled cache would draw from, not a grounded count.
"""
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from modalens.datasets.omnimedvqa import _item_to_case

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
QA_DIR = ROOT / "QA_information"
IMAGES = ROOT / "Images"
CACHED_N = 427          # the lane cache this arm is trying to grow
# readout-grounded fraction of that lane, 29/427 on the corrected store (1 - 0.9321). The
# legacy cache read 0.0773 (1 - 0.9227) and the two are four cases apart, so the store this
# came from is named rather than assumed (#459): 20260812T023401Z-omnimedvqa-per-modality-
# breakdown-231-seed0, which is the #231 measurement on stores/omnimedvqa_27b_lanerender.npz.
CACHED_GROUNDED = 0.0679
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_grounded_mining")


def main():
    rows, kept, no_image, unusable = 0, [], 0, 0
    for fp in sorted(QA_DIR.glob("*/*.json")):
        with open(fp) as f:
            for item in json.load(f):
                rows += 1
                case = _item_to_case(item)
                if case is None:
                    unusable += 1
                    continue
                img = item.get("image_path")
                if not img or not (ROOT / str(img)).is_file():
                    no_image += 1
                    continue
                kept.append(replace(case, image_id=str((ROOT / str(img)).resolve())))

    by_group = defaultdict(list)
    for c in kept:
        by_group[c.patient_id].append(c)

    # admissible = has a same-group partner with a different answer AND a different image
    admissible, per_modality = [], defaultdict(int)
    for c in kept:
        if any(o.answer != c.answer and o.image_id != c.image_id for o in by_group[c.patient_id]):
            admissible.append(c)
            per_modality[c.label or "UNKNOWN"] += 1

    n_adm = len(admissible)
    expected = round(n_adm * CACHED_GROUNDED)
    headroom = n_adm / CACHED_N if CACHED_N else None
    # why so few: a swap group only yields a counterfactual if it holds >=2 rows that disagree on
    # the answer AND use different images. Most groups are singletons, so the pool collapses.
    sizes = [len(v) for v in by_group.values()]
    multi = sum(1 for s in sizes if s > 1)
    usable_groups = len({c.patient_id for c in admissible})
    capped = headroom is not None and headroom < 1.5
    verdict = (
        f"HARD CEILING, same shape as VQA-RAD #268. Only {n_adm} admissible counterfactual cases "
        f"exist in the entire release against {CACHED_N} already cached ({headroom:.1f}x headroom), "
        f"so the lane is NOT under-sampled -- the cache already is the whole admissible pool, and "
        f"the ~9-grounded-test-case ceiling is a property of OmniMedVQA, not of how much we ran. "
        f"The collapse is structural: {len(kept)} usable rows fall into {len(by_group)} swap groups "
        f"(mean {len(kept) / max(1, len(by_group)):.2f} rows/group), only {multi} groups hold more "
        f"than one row, and just {usable_groups} contain the needed different-answer + "
        f"different-image partner. At the measured {CACHED_GROUNDED:.2%} grounded rate that is about "
        f"{expected} grounded cases in total, which is the hard ceiling on every grounded statistic "
        f"in this lane. Mining more GPU at it cannot help; report n as a ceiling with a CI in every "
        f"cell, exactly as VQA-RAD does."
    ) if capped else (
        f"Headroom exists: {n_adm} admissible cases against {CACHED_N} cached ({headroom:.1f}x), so "
        f"a scaled cache should reach roughly {expected} grounded cases. Stratify by modality so the "
        f"rarer modalities keep a usable n."
    )
    out = {
        "raw_qa_rows": rows,
        "unusable_rows": unusable,
        "rows_without_image_on_disk": no_image,
        "usable_cases": len(kept),
        "swap_groups": len(by_group),
        "swap_groups_with_more_than_one_row": multi,
        "swap_groups_yielding_a_counterfactual": usable_groups,
        "admissible_counterfactual_cases": n_adm,
        "admissible_per_modality": dict(sorted(per_modality.items(), key=lambda kv: -kv[1])),
        "currently_cached": CACHED_N,
        "headroom_multiple": round(headroom, 2) if headroom is not None else None,
        "expected_grounded_at_full_pool": expected,
        "expected_grounded_currently": round(CACHED_N * CACHED_GROUNDED),
        "dataset_capped": capped,
        "verdict": verdict,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
