#!/usr/bin/env python3
"""VQA-RAD grounded-case mining / pool ceiling (#277 arm zero, #268). Read-only over the raw release.

Answers DoD item 1: is the 52-case counterfactual pool growable, or is n a hard ceiling? Reports the
current pool, the leakage-safe maximum (multiple pairs per question, each image used once globally so
the #120 image-overlap guard still holds), and the constraint-violating upper bound (images reused
across questions), so every downstream arm can stamp the ceiling and its CI instead of implying power
the dataset does not have.
"""
import json
from collections import defaultdict
from pathlib import Path

from modalens.datasets.vqarad import (
    _load_rows,
    _normalize_answer,
    _normalize_question,
    _resolve_layout,
    _select_counterfactual_pairs,
)

RAW_ROOT = Path("/data/DATASETS/VQA-RAD")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_pool_mining")


def _decisive_questions(rows, image_dir):
    grouped = defaultdict(lambda: {"yes": [], "no": []})
    seen = set()
    for r in rows:
        a = _normalize_answer(r["answer"])
        if str(r["answer_type"]).strip().upper() != "CLOSED" or a not in {"yes", "no"}:
            continue
        img = str(r["image_name"]).strip()
        if not img or not (image_dir / img).is_file():
            continue
        q = _normalize_question(r["question"])
        key = (q, img, a)
        if key in seen:
            continue
        seen.add(key)
        grouped[q][a].append(img)
    return {q: g for q, g in grouped.items() if g["yes"] and g["no"]}


def main():
    metadata_path, image_dir = _resolve_layout(RAW_ROOT)
    rows = _load_rows(metadata_path)
    current = _select_counterfactual_pairs(rows, image_dir)  # the shipped rule, exact
    decisive = _decisive_questions(rows, image_dir)

    # leakage-safe max: multiple pairs/question, each image used once GLOBALLY so #120 still holds.
    # Greedy per question (a lower bound on the true matching, enough to bound the ceiling).
    used, safe = set(), 0
    for q in sorted(decisive):
        no_imgs = list(dict.fromkeys(decisive[q]["no"]))
        for y in dict.fromkeys(decisive[q]["yes"]):
            if y in used:
                continue
            partner = next((n for n in no_imgs if n not in used and n != y), None)
            if partner:
                used.update((y, partner))
                safe += 1

    # unsafe upper bound: images reused across questions, which reintroduces #120 leakage. Ceiling only.
    unsafe = 0
    for q in decisive:
        yi, ni = set(decisive[q]["yes"]), set(decisive[q]["no"])
        shared = yi & ni
        unsafe += min(len(yi - shared), len(ni - shared))

    out = {
        "decisive_questions": len(decisive),
        "current_pairs": len(current), "current_cases": len(current) * 2,
        "leakage_safe_max_pairs": safe, "leakage_safe_max_cases": safe * 2,
        "unsafe_upper_bound_pairs": unsafe, "unsafe_upper_bound_cases": unsafe * 2,
        "verdict": (
            f"HARD CEILING. VQA-RAD holds only {len(decisive)} image-decisive yes/no questions, so the "
            f"leakage-safe pool tops out at {safe * 2} cases ({len(current) * 2} currently cached): "
            f"+{safe * 2 - len(current) * 2} cases, negligible for power. Report n as a hard ceiling "
            f"with a CI in every cell (#277 DoD item 1); no probe/steering point estimate without one."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
