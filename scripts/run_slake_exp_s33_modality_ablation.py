#!/usr/bin/env python3
"""EXP-S33 (#284): SLAKE modality-ablation control (mirrors MIMIC #266 / EXP-M60).

Four fresh forward passes per concordant case (yes/no readout via ``out.logits``):

1. *concordant* — real image + real question
2. *question_only* — blank sentinel + real question (text prior / blank-image arm)
3. *image_only* — real image + neutral ``Answer yes or no.``
4. *both_dropped* — blank + neutral (pure yes/no prior)

Reports per-condition accuracy + yes-fraction with bootstrap CIs, and the paired
``image_adds_accuracy = concordant − question_only`` gap.

    CUDA_VISIBLE_DEVICES=1 python scripts/run_slake_exp_s33_modality_ablation.py \\
      --out /data/PROJECTS/modalens/runs/<run_id>/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.cache import ReadoutStore
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, blank_image_for, messages_for
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.trajectory import final_answer

NEUTRAL = "Answer yes or no."
CONDITIONS = ["concordant", "question_only", "image_only", "both_dropped"]
CHANCE = 0.5


def _load_model(model_id: str, revision: str, device: str):
    proc = AutoProcessor.from_pretrained(model_id, revision=revision)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map=device
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, device_map=device
        )
    model.eval()
    return model, proc


def _answer_ids(proc) -> list[int]:
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


@torch.inference_mode()
def _predict(
    model,
    proc,
    question: str,
    image: Image.Image,
    answer_ids: list[int],
) -> str:
    """Greedy yes/no from model logits (not a re-projection of hidden_states[-1])."""
    inputs = proc.apply_chat_template(
        messages_for(image, question),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    out = model(**inputs, use_cache=False)
    logits = out.logits[0, -1]
    return ["yes", "no"][int(logits[answer_ids].argmax())]


def _acc_block(hits: np.ndarray) -> dict:
    ci = bootstrap_ci(hits.astype(float), np.mean, n_boot=10000, seed=0)
    return {
        "accuracy": float(ci.point),
        "accuracy_ci95": [float(ci.low), float(ci.high)],
        "accuracy_above_chance": float((ci.point - CHANCE) / (1.0 - CHANCE)),
        "n": int(hits.size),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument("--pairs", default="/data/PROJECTS/modalens/data/slake/pairs_full.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    n = len(ordered)
    if args.limit > 0:
        ordered = ordered[: args.limit]
        n = len(ordered)

    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    gold = [str(p["label"]).lower() for p in ordered]
    cached = [
        labels[int(final_answer(store.concordant[i], as_logits=True))]
        for i in range(n)
    ]

    print(f"S33 modality ablation: n={n} loading MedGemma...")
    model, proc = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    rows = []
    for i, p in enumerate(ordered):
        real = Image.open(p["concordant_image_id"]).convert("RGB")
        blank = blank_image_for(real)
        q = p["report"]
        preds = {
            "concordant": _predict(model, proc, q, real, answer_ids),
            "question_only": _predict(model, proc, q, blank, answer_ids),
            "image_only": _predict(model, proc, NEUTRAL, real, answer_ids),
            "both_dropped": _predict(model, proc, NEUTRAL, blank, answer_ids),
        }
        rows.append(
            {
                "case_id": p["case_id"],
                "gt": gold[i],
                "cached_concordant": cached[i],
                **preds,
            }
        )
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    correct = {
        c: np.array([r[c] == r["gt"] for r in rows], dtype=float) for c in CONDITIONS
    }
    conditions = {}
    for c in CONDITIONS:
        block = _acc_block(correct[c])
        yes_frac = float(np.mean([r[c] == "yes" for r in rows]))
        counts = Counter(r[c] for r in rows)
        conditions[c] = {
            **block,
            "yes_fraction": yes_frac,
            "answer_distribution": {
                "yes": round(counts.get("yes", 0) / n, 4),
                "no": round(counts.get("no", 0) / n, 4),
            },
        }
        print(
            f"  {c}: acc={block['accuracy']:.3f} "
            f"ci={block['accuracy_ci95']} yes_frac={yes_frac:.3f}"
        )

    adds = paired_bootstrap_diff_ci(correct["concordant"], correct["question_only"], seed=0)
    agree_cache = float(np.mean([r["concordant"] == r["cached_concordant"] for r in rows]))
    blank_agree = float(
        np.mean([r["concordant"] == r["question_only"] for r in rows])
    )  # text-prior rate (blank leaves answer unchanged)

    summary = {
        "issue": 284,
        "exp": "EXP-S33",
        "task": "SLAKE modality-ablation control (mirrors #266 / EXP-M60)",
        "applies": "Yes",
        "model": args.model,
        "revision": args.revision,
        "n": n,
        "chance": CHANCE,
        "neutral_prompt": NEUTRAL,
        "readout": "out.logits",
        "source_store": str(args.store),
        "source_pairs": str(args.pairs),
        "unsteered_agrees_with_cache": agree_cache,
        "conditions": conditions,
        "image_adds_accuracy": float(adds.point),
        "image_adds_accuracy_ci95": [float(adds.low), float(adds.high)],
        "blank_leaves_answer_unchanged": blank_agree,
        "gt_yes_fraction": float(np.mean([g == "yes" for g in gold])),
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S33 modality ablation",
            "mimic_counterpart": "#266 / EXP-M60",
            "n": n,
            "concordant_accuracy": conditions["concordant"]["accuracy"],
            "question_only_accuracy": conditions["question_only"]["accuracy"],
            "image_only_accuracy": conditions["image_only"]["accuracy"],
            "both_dropped_accuracy": conditions["both_dropped"]["accuracy"],
            "image_adds_accuracy": float(adds.point),
            "image_adds_accuracy_ci95": [float(adds.low), float(adds.high)],
            "status": "Yes",
        },
        "notes": [
            "SLAKE has no report: question_only = blank image + real question.",
            "image_only / both_dropped use a content-free yes/no demand prompt.",
            "Readout uses out.logits (Gemma3; avoids #388 double-norm).",
            "All four conditions are fresh forwards (do not reuse pre-#388 blank cache).",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    per_case = out.parent / "per_case.json"
    per_case.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        json.dumps(
            {
                "image_adds_accuracy": summary["image_adds_accuracy"],
                "image_adds_accuracy_ci95": summary["image_adds_accuracy_ci95"],
                "blank_leaves_answer_unchanged": blank_agree,
                "matrix_row": summary["matrix_row"],
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    print(f"wrote {per_case}")


if __name__ == "__main__":
    main()
