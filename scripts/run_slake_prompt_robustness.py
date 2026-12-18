#!/usr/bin/env python3
"""SLAKE prompt-template robustness (#175 / MIMIC #163).

Re-run a fixed SLAKE pair set under K prompt wrappers around the literal question
(SLAKE has no separate Report/Question split — ``pair.report`` IS the question).
Hold pairs + seed fixed; report flip rate and concordant accuracy per template.

Templates (vary one wrapper at a time):
  1. baseline — question alone (current ``vqa-image-question-v1``)
  2. explicit_yn — prepend \"Answer yes or no based on the image.\"
  3. image_only — prepend \"Use only the image to answer:\"
  4. looking_at — prepend \"Looking at this medical image,\"
  5. typical_cases — prepend \"Based on typical cases,\" (text-prior nudge)

GPU: final yes/no via LM head (no residual cache required for the headline).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.stats import bootstrap_ci
from modalens.trajectory import softmax

TEMPLATES = {
    "baseline": "{q}",
    "explicit_yn": "Answer yes or no based on the image.\n\n{q}",
    "image_only": "Use only the image to answer:\n\n{q}",
    "looking_at": "Looking at this medical image, {q}",
    "typical_cases": "Based on typical cases, {q}",
}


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
    return model, proc, model.model.language_model.norm, model.get_output_embeddings()


def _answer_ids(proc) -> list[int]:
    ids = []
    for ans in ("yes", "no"):
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


@torch.inference_mode()
def predict(model, proc, norm, head, text: str, image: Image.Image, answer_ids: list[int]) -> int:
    msgs = messages_for(image, text)
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    # the model's own logits, NOT head(norm(hidden_states[-1])): Gemma3 already applied the
    # decoder norm to that state, so re-projecting it norms twice (#382/#388)
    out = model(**inputs, use_cache=False, logits_to_keep=1)
    logits = out.logits[0, -1][answer_ids].float().cpu().numpy()
    return int(softmax(logits[None, :], axis=-1)[0].argmax())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pairs",
        default="/data/PROJECTS/modalens/data/slake/pairs_full.json",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="0 = all pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pairs = json.loads(Path(args.pairs).read_text())
    if args.limit > 0:
        # keep complete swap-groups: take first limit cases (even)
        limit = args.limit - (args.limit % 2)
        pairs = pairs[:limit]
    n = len(pairs)
    labels = {"yes": 0, "no": 1}
    gold = np.array([labels[str(p["label"]).lower()] for p in pairs], dtype=int)
    # discordant gold = opposite
    disc_gold = 1 - gold

    print(f"loading MedGemma; N={n} pairs x {len(TEMPLATES)} templates x 2 conditions...")
    model, proc, norm, head = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    per_template = {}
    for tname, tmpl in TEMPLATES.items():
        print(f"=== template {tname} ===")
        conc = np.empty(n, dtype=int)
        disc = np.empty(n, dtype=int)
        for i, p in enumerate(pairs):
            q = tmpl.format(q=str(p["report"]).strip())
            img_c = Image.open(p["concordant_image_id"]).convert("RGB")
            img_d = Image.open(p["discordant_image_id"]).convert("RGB")
            conc[i] = predict(model, proc, norm, head, q, img_c, answer_ids)
            disc[i] = predict(model, proc, norm, head, q, img_d, answer_ids)
            if (i + 1) % 20 == 0 or i + 1 == n:
                print(f"  {tname}: {i+1}/{n}")
        flip = (conc != disc).astype(float)
        conc_ok = (conc == gold).astype(float)
        disc_ok = (disc == disc_gold).astype(float)
        flip_ci = bootstrap_ci(flip, n_boot=10000, seed=args.seed)
        acc_ci = bootstrap_ci(conc_ok, n_boot=10000, seed=args.seed)
        cell = {
            "template": tname,
            "format": tmpl,
            "n": n,
            "flip_rate": float(flip.mean()),
            "flip_rate_ci": [flip_ci.low, flip_ci.high],
            "concordant_accuracy": float(conc_ok.mean()),
            "concordant_accuracy_ci": [acc_ci.low, acc_ci.high],
            "discordant_accuracy": float(disc_ok.mean()),
            "image_ignoring_rate": float(1.0 - flip.mean()),
        }
        per_template[tname] = cell
        print(
            f"  flip={cell['flip_rate']:.3f} [{flip_ci.low:.3f},{flip_ci.high:.3f}] "
            f"acc={cell['concordant_accuracy']:.3f}"
        )

    baseline = per_template["baseline"]["flip_rate"]
    deltas = {
        name: float(cell["flip_rate"] - baseline)
        for name, cell in per_template.items()
        if name != "baseline"
    }
    max_abs_delta = max(abs(v) for v in deltas.values()) if deltas else 0.0
    # Fragility: any template moves flip rate by >5pp absolute
    fragile = bool(max_abs_delta > 0.05)

    summary = {
        "issue": 175,
        "task": "SLAKE prompt-template robustness",
        "n_cases": n,
        "model": args.model,
        "revision": args.revision,
        "templates": per_template,
        "flip_rate_delta_vs_baseline": deltas,
        "max_abs_flip_delta": max_abs_delta,
        "fragile": fragile,
        "fragility_criterion": "max |Δ flip rate| vs baseline > 0.05",
        "notes": [
            "SLAKE questions are rendered as the user text; templates only wrap that string.",
            "Pairs and seed held fixed across templates.",
            "Answers from LM-head yes/no on last-token residual (same as #173/#174).",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"fragile={fragile} max_abs_delta={max_abs_delta:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
