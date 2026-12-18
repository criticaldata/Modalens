#!/usr/bin/env python3
"""Blank-image ablation (EXP-M25 #82): does the model use the image at all?

For each pair, renders BOTH the concordant (real image) and the BLANK_IMAGE
(fixed-gray sentinel, report/question unchanged) condition, and compares the
final-layer answer. Agreement -> the model answered from text alone, no image
needed (the pure text-prior rate). This is a separate axis from the concordant/
discordant image SWAP test (sensitivity to *which* image): this one tests
sensitivity to *whether there is a real image at all*.

Only needs final-layer logits, not the full per-layer residual store --
reuses ``modalens.trajectory.final_answer``, does not reimplement it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modalens.datasets import get
from modalens.render import MedGemmaLogitLens
from modalens.schema import Condition, Pair
from modalens.trajectory import final_answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="registered dataset name")
    parser.add_argument("--pairs", type=Path, required=True, help="pair JSON from `modalens pair`")
    parser.add_argument("--out", type=Path, required=True, help="output summary .json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--answers", nargs="+", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    spec = get(args.dataset).SPEC
    answer_labels = args.answers or spec.answer_space
    if not answer_labels:
        raise ValueError(f"dataset {args.dataset!r} has no closed answer space; pass --answers")

    with open(args.pairs) as fh:
        records = json.load(fh)
    pairs = [Pair(**record) for record in records]
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        raise ValueError("pairs file contains no cases")

    load_kwargs = {"device_map": args.device_map}
    if args.model:
        load_kwargs["model_name"] = args.model
    if args.revision:
        load_kwargs["revision"] = args.revision
    renderer = MedGemmaLogitLens.load(answer_labels, **load_kwargs)

    per_case = []
    for pair in pairs:
        concordant_logits, _ = renderer(pair, Condition.CONCORDANT)
        blank_logits, _ = renderer(pair, Condition.BLANK_IMAGE)
        concordant_answer = renderer.answer_labels[final_answer(concordant_logits)]
        blank_answer = renderer.answer_labels[final_answer(blank_logits)]
        per_case.append({
            "case_id": pair.case_id,
            "concordant_answer": concordant_answer,
            "blank_image_answer": blank_answer,
            "agree": concordant_answer == blank_answer,
        })

    n = len(per_case)
    n_agree = sum(c["agree"] for c in per_case)
    summary = {
        "dataset": args.dataset,
        "n_cases": n,
        "model": renderer.model_name,
        "model_revision": renderer.model_revision,
        "answer_labels": renderer.answer_labels,
        "pure_text_prior_rate": n_agree / n,
        "n_agree": n_agree,
        "n_disagree": n - n_agree,
        "per_case": per_case,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_case"}, indent=2))


if __name__ == "__main__":
    main()
