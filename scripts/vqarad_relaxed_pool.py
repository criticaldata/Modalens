#!/usr/bin/env python3
"""Materialise the relaxed 64-case VQA-RAD pool for caching (#338 fold-in, #380 review).

#380 measured what dropping the one-image-once rule buys (52 -> 64 cases) and recommended not
re-caching, on the grounds that 12 extra cases narrow a CI by ~11%. The review's counter is the
better test: run the matrix on the relaxed pool and show whether any headline actually moves. A
null there is a stronger, citable claim than an argument from CI width.

This is the CPU half -- it writes the manifest and the pair JSON that `modalens cache` consumes.
The one thing it must not get wrong is the split unit: under the relaxed rule an image can serve
two different questions, so `patient_id` is the connected component of the image-sharing graph,
NOT the question swap group. Grouping on the question would leave a case's own image in the
training fold (#120) and inflate every probe number computed on this pool.
"""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from modalens.data import load_cases
from modalens.datasets.base import finalize
from modalens.datasets.vqarad import (
    _case_id,
    _load_rows,
    _normalize_answer,
    _resolve_layout,
    image_sharing_components,
    select_relaxed_pairs,
)
from modalens.schema import Case, Pair

# Default is the brev-box layout the committed record was produced under (#458).
RAW_ROOT = Path(os.environ.get("VQARAD_RAW_ROOT", "/data/DATASETS/VQA-RAD"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="outputs/vqarad_relaxed/manifest.csv")
    ap.add_argument("--pairs", default="outputs/vqarad_relaxed/pairs.json")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT,
                    help="directory holding the canonical OSF release (default: $VQARAD_RAW_ROOT)")
    args = ap.parse_args()

    metadata_path, image_dir = _resolve_layout(args.raw_root)
    rows = _load_rows(metadata_path)
    relaxed = select_relaxed_pairs(rows, image_dir)
    components = image_sharing_components(relaxed)

    cases, pairs = [], []
    for (question, yes_row, no_row), component in zip(relaxed, components):
        ids, images = {}, {}
        for row in (yes_row, no_row):
            answer = _normalize_answer(row["answer"])
            ids[answer] = _case_id(row, question, answer)
            images[answer] = str((image_dir / str(row["image_name"])).resolve())
            cases.append(Case(
                case_id=ids[answer],
                # the SPLIT unit, not the swap unit: an image can serve two questions here, so
                # folds have to move whole image-sharing components (#120/#338)
                patient_id=f"vqarad-imagecomponent-{component:04d}",
                image_id=images[answer],
                report=str(row["question"]).strip(),
                label=answer,
            ))
        # the SWAP unit is the question: each case is shown the other image of the SAME question,
        # which carries the opposite answer. build_pairs cannot do this here -- it pairs within
        # patient_id, and a component spans several questions, so it would swap across questions
        # and silently make this a different experiment.
        for own, other in (("yes", "no"), ("no", "yes")):
            pairs.append(Pair(
                case_id=ids[own], report=str(yes_row["question"]).strip(),
                concordant_image_id=images[own], discordant_image_id=images[other],
                swap_source="same_patient", label=own,
            ))

    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    finalize(cases, args.manifest)
    Path(args.pairs).write_text(json.dumps([asdict(p) for p in pairs], indent=2) + "\n")

    by_case = {c.case_id: c for c in load_cases(args.manifest)}
    assert len(pairs) == len(cases), (len(pairs), len(cases))
    for p in pairs:
        assert p.concordant_image_id != p.discordant_image_id, p.case_id
        assert by_case[p.case_id].image_id == p.concordant_image_id, p.case_id
    print(json.dumps({
        "n_pairs": len(relaxed), "n_cases": len(cases), "n_paired": len(pairs),
        "n_components": len(set(components)),
        "largest_component_cases": 2 * max(components.count(c) for c in set(components)),
        "swap_unit": "normalized question (the counterfactual: same question, opposite answer)",
        "split_unit": "connected component of the image-sharing graph (#120/#338)",
        "manifest": args.manifest, "pairs": args.pairs,
    }, indent=2))


if __name__ == "__main__":
    main()
