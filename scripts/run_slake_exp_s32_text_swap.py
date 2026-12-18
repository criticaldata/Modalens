#!/usr/bin/env python3
"""EXP-S32 (#283): SLAKE text-side perturbation symmetry (mirrors MIMIC #265 / EXP-M59).

SLAKE has no report, so the text-side arm is a *question-swap*: hold the concordant
image fixed and replace the question with another case's question via a deterministic
roll-by-1 derangement over store order, skipping donors that share the same question
text (each SLAKE swap-group is a yes/no pair on one normalized question — swapping
within the group would be a no-op).

Two fresh ``out.logits`` forwards per case (baseline + question-swap). Image-swap
flip rate is read from the committed store on the same cases so both sides of the
symmetry share one population and the published 48.4% baseline.

    CUDA_VISIBLE_DEVICES=1 python scripts/run_slake_exp_s32_text_swap.py \\
      --out /data/PROJECTS/modalens/runs/<run_id>/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.cache import ReadoutStore
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.trajectory import final_answer

CHANCE = 0.5
UNIFORM_REROLL = 0.5  # binary yes/no: a uniform re-roll changes the answer half the time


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


def _donor_index(i: int, groups: list[str]) -> int:
    """Roll by 1, then keep rolling while the donor shares this case's question group."""
    n = len(groups)
    for k in range(1, n):
        j = (i + k) % n
        if groups[j] != groups[i]:
            return j
    raise SystemExit("all cases share one question group; no text-swap donor")


def _rate(flags: np.ndarray, null: float) -> dict:
    ci = bootstrap_ci(flags.astype(float), np.mean, n_boot=10000, seed=0)
    return {
        "rate": float(ci.point),
        "ci95": [float(ci.low), float(ci.high)],
        "null": null,
        "chance_adjusted": float((ci.point - null) / (1.0 - null)) if null < 1 else None,
        "n": int(flags.size),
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
    if args.limit > 0:
        ordered = ordered[: args.limit]
    n = len(ordered)

    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    cached_con = [
        labels[int(final_answer(store.concordant[i], as_logits=True))] for i in range(n)
    ]
    cached_dis = [
        labels[int(final_answer(store.discordant[i], as_logits=True))] for i in range(n)
    ]
    image_flip = np.array(
        [cached_con[i] != cached_dis[i] for i in range(n)], dtype=float
    )

    # Question text is the swap-group key (SLAKE pairs are yes/no twins of one question).
    groups = [str(p["report"]).strip() for p in ordered]
    donors = [_donor_index(i, groups) for i in range(n)]

    print(f"S32 question-swap: n={n} loading MedGemma...", flush=True)
    model, proc = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    rows = []
    for i, p in enumerate(ordered):
        donor = ordered[donors[i]]
        image = Image.open(p["concordant_image_id"]).convert("RGB")
        baseline = _predict(model, proc, p["report"], image, answer_ids)
        swapped = _predict(model, proc, donor["report"], image, answer_ids)
        rows.append(
            {
                "case_id": p["case_id"],
                "gt": str(p["label"]).lower(),
                "donor_case_id": donor["case_id"],
                "question": p["report"],
                "donor_question": donor["report"],
                "cached_concordant": cached_con[i],
                "cached_discordant": cached_dis[i],
                "image_swap_flip": bool(image_flip[i]),
                "baseline_pred": baseline,
                "question_swap_pred": swapped,
                "question_swap_changed": swapped != baseline,
                "agrees_with_cache": baseline == cached_con[i],
            }
        )
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    q_change = np.array([r["question_swap_changed"] for r in rows], dtype=float)
    q_block = _rate(q_change, UNIFORM_REROLL)
    img_block = _rate(image_flip, UNIFORM_REROLL)
    gap = paired_bootstrap_diff_ci(q_change, image_flip, seed=0)
    agree = float(np.mean([r["agrees_with_cache"] for r in rows]))
    base_acc = _rate(
        np.array([r["baseline_pred"] == r["gt"] for r in rows], dtype=float), CHANCE
    )
    p_yes = float(np.mean([r["baseline_pred"] == "yes" for r in rows]))
    independent_reroll = float(
        1.0 - (p_yes * p_yes + (1.0 - p_yes) * (1.0 - p_yes))
    )
    q_block = {
        **q_block,
        "independent_reroll_change_rate": independent_reroll,
        "fraction_of_independent_reroll": (
            q_block["rate"] / independent_reroll if independent_reroll else None
        ),
    }
    img_block = {
        **img_block,
        "independent_reroll_change_rate": independent_reroll,
        "fraction_of_independent_reroll": (
            img_block["rate"] / independent_reroll if independent_reroll else None
        ),
    }

    summary = {
        "issue": 283,
        "exp": "EXP-S32",
        "task": "SLAKE text-side perturbation symmetry — question-swap (mirrors #265 / EXP-M59)",
        "applies": "Adapted",
        "adapted_as": "question-swap (SLAKE has no report; hold image, swap question)",
        "model": args.model,
        "revision": args.revision,
        "n": n,
        "chance": CHANCE,
        "uniform_reroll_change_rate": UNIFORM_REROLL,
        "readout": "out.logits",
        "source_store": str(args.store),
        "source_pairs": str(args.pairs),
        "unsteered_agrees_with_cache": agree,
        "baseline_yes_fraction": p_yes,
        "question_swap_yes_fraction": float(
            np.mean([r["question_swap_pred"] == "yes" for r in rows])
        ),
        "independent_reroll_reference": {
            "formula": "1 - (p^2 + (1-p)^2)",
            "p": "baseline_yes_fraction",
            "change_rate": independent_reroll,
            "note": (
                "Reference change rate for two independent Bernoulli draws with the same "
                "yes-share p; it is not an upper bound on a perturbation's change rate."
            ),
        },
        "question_swap": q_block,
        "image_swap": img_block,
        "text_minus_image": {
            "point": float(gap.point),
            "ci95": [float(gap.low), float(gap.high)],
        },
        "baseline_accuracy": base_acc,
        "finding": (
            f"Baseline yes-share p={p_yes:.3f} gives an independent-reroll reference "
            f"change rate of {independent_reroll:.3f}. "
            f"Image-swap {img_block['rate']:.3f} and question-swap {q_block['rate']:.3f} both "
            f"approach that reference; the paired gap is not evidence of equivalence."
        ),
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S32 text-side perturbation (question-swap)",
            "mimic_counterpart": "#265 / EXP-M59",
            "n": n,
            "answer_change_rate": q_block["rate"],
            "answer_change_rate_ci95": q_block["ci95"],
            "image_swap_flip_rate": img_block["rate"],
            "image_swap_flip_rate_ci95": img_block["ci95"],
            "text_minus_image": float(gap.point),
            "text_minus_image_ci95": [float(gap.low), float(gap.high)],
            "baseline_yes_fraction": p_yes,
            "independent_reroll_change_rate": independent_reroll,
            "reading": "both_arms_approach_independent_reroll_reference",
            "status": "Adapted",
        },
        "notes": [
            "Adapted from MIMIC report-swap: SLAKE has no report; column is question-swap.",
            "Donor is roll-by-1 over store order, skipping same-question (swap-group) partners.",
            "Image-swap flip rate is from the committed store on the same cases.",
            "Question-swap uses fresh out.logits forwards (Gemma3; avoids #388 double-norm).",
            "The 1-(p^2+(1-p)^2) quantity is an independent-reroll reference, not a hard ceiling.",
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
                "question_swap": summary["question_swap"],
                "image_swap": summary["image_swap"],
                "text_minus_image": summary["text_minus_image"],
                "unsteered_agrees_with_cache": agree,
                "matrix_row": summary["matrix_row"],
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    print(f"wrote {per_case}")


if __name__ == "__main__":
    main()
