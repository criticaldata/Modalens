#!/usr/bin/env python3
"""OmniMedVQA open-ended generation (#297, arm 6 of 10; mirrors MIMIC #269).

Let MedGemma-27B free-generate instead of reading the constrained A/B/C/D logits, then score the
text with a FROZEN rule plus a probability floor. The prompt is the lane's own (run_omnimedvqa's
SYS + render), so agreement_with_greedy isolates the scoring change and not a prompt change: the
greedy letter comes off the same generate() call's position-0 scores.

The frozen rule is where this arm earns its keep here and did not on VQA-RAD. There MedGemma
answered yes/no questions in prose with no leading yes/no, so almost everything went UNMAPPED and
the arm mostly measured its own rule. OmniMedVQA's answer space is a closed set of four option
TEXTS, so a generation that says "Chest region." rather than "A" is still unambiguously mappable:
accept a leading bare letter, else match the text against this case's own four options, else
UNMAPPED.

Chance is 0.25, not 0.5 -- accuracy and agreement carry an above-chance twin. n is the whole
admissible release (arm 5 / #296 found 427 pairs is the ceiling), so every rate ships with a
percentile bootstrap CI and per_case.json keeps the per-case flags for re-analysis.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets.omnimedvqa import _normalize, build_manifest, build_pairs_for_omnimedvqa
from modalens.stats import bootstrap_ci

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_open_ended")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = ["A", "B", "C", "D"]
CHANCE = 0.25  # four-way MCQ, NOT 0.5
FLOOR = 0.5  # abstain when the position-0 mass on the best letter falls below this
MAX_NEW = 16
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
OPT_LINE = re.compile(r"^([A-D])\. (.+)$")


def load_model(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    return model, proc


def render(proc, model, question, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": question}, {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


def _letter_ids(proc):
    ids = []
    for x in LETTERS:
        t = proc.tokenizer(x, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (x, t)
        ids.append(int(t[0]))
    return ids


def options_of(report):
    """Letter -> option text, read back off the rendered prompt the model actually saw.

    Cheaper and safer than re-parsing the raw QA JSON: the adapter's sorted-option order is what
    fixes the letters, and report is that order already rendered.
    """
    out = {}
    for line in report.splitlines():
        m = OPT_LINE.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def frozen_rule(text, options):
    """Frozen text->letter rule (fixed, never tuned): ordered checks against this case's options.

    1. leading bare letter ("A", "A.", "(A)") naming a present option -> that letter
    2. the whole generation normalizes to one option's text           -> that option's letter
    3. exactly one option's text occurs inside the generation         -> that option's letter
    4. otherwise                                                      -> None (UNMAPPED)

    Step 3 demands uniqueness because OmniMedVQA option sets nest ("Lung" alongside "Lung
    nodule"); a substring that hits two options is ambiguous, not an answer. Normalization is the
    adapter's own _normalize, the same one that matched gt_answer to an option in the first place.
    """
    words = text.strip().split()
    if not words:
        return None
    head = words[0].strip("().,:;*").upper()
    if head in options:
        return head
    norm = _normalize(text)
    if not norm:
        return None
    exact = [k for k, v in options.items() if _normalize(v) == norm]
    if len(exact) == 1:
        return exact[0]
    hits = [k for k, v in options.items() if _normalize(v) and _normalize(v) in norm]
    return hits[0] if len(hits) == 1 else None


@torch.inference_mode()
def generate(model, proc, inputs, letter_ids):
    # scores[0] is exactly the position-0 next-token logits that picked the first token, and with
    # do_sample=False and no logits processors they are raw, so softmax over the full vocab gives
    # the true P(letter) and argmax over the four letter ids is the constrained greedy readout --
    # no second forward pass needed.
    out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    new_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
    text = proc.decode(new_ids, skip_special_tokens=True).strip()
    logits0 = out.scores[0][0]
    p_ans = float(torch.softmax(logits0.float(), dim=-1)[letter_ids].max())
    return text, p_ans, LETTERS[int(logits0[letter_ids].argmax())]


def ci(flags):
    if not flags:
        return None
    c = bootstrap_ci(np.asarray(flags, dtype=float), seed=0)
    return [round(c.point, 4), round(c.low, 4), round(c.high, 4)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    build_manifest(ROOT, OUT / "manifest.csv")
    pairs, _ = build_pairs_for_omnimedvqa(load_cases(OUT / "manifest.csv"), seed=0)
    model, proc = load_model(MODEL)
    ids = _letter_ids(proc)

    rows = []
    for i, p in enumerate(pairs):
        image = Image.open(p.concordant_image_id).convert("RGB")
        text, p_ans, greedy = generate(model, proc, render(proc, model, p.report, image), ids)
        opts = options_of(p.report)
        rows.append({"case_id": p.case_id, "modality": p.label, "gt": p.answer,
                     "generated_text": text, "mapped_letter": frozen_rule(text, opts),
                     "p_ans": round(p_ans, 6), "abstained": bool(p_ans < FLOOR),
                     "greedy_letter": greedy, "n_options": len(opts)})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(pairs)} done", flush=True)

    mapped = [r for r in rows if r["mapped_letter"] is not None]
    answered = [r for r in mapped if not r["abstained"]]
    acc = ci([r["mapped_letter"] == r["gt"] for r in answered])
    agree = ci([r["mapped_letter"] == r["greedy_letter"] for r in mapped])
    out = {
        "model": MODEL, "revision": REV, "n": len(rows), "floor": FLOOR, "chance": CHANCE,
        "max_new_tokens": MAX_NEW, "n_mapped": len(mapped), "n_answered": len(answered),
        "accuracy_answered": acc,
        "accuracy_answered_above_chance": round(acc[0] - CHANCE, 4) if acc else None,
        "agreement_with_greedy": agree,
        "agreement_with_greedy_above_chance": round(agree[0] - CHANCE, 4) if agree else None,
        "abstention_rate": ci([r["abstained"] for r in rows]),
        "unmapped_rate": ci([r["mapped_letter"] is None for r in rows]),
        "ci_format": "percentile bootstrap 95% CI as [point, low, high], seed 0",
        "power_note": "n is the entire admissible OmniMedVQA pool (#296), not a sample; read every "
                      "rate at its CI width and do not treat a subgroup split as powered",
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
