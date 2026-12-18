#!/usr/bin/env python3
"""OmniMedVQA text-side perturbation symmetry (#293, arm 2 of 10; mirrors MIMIC #265).

The concordant-vs-discordant image swap is the image-side number. This is its text-side twin.
OmniMedVQA has no report, so the text is the question plus its A/B/C/D option block, and there
are two ways to perturb it -- both are run here:

  * question_swap -- hold the image, replace the whole question+option block with another case's
  * option_swap   -- hold the image and the question, replace only the OPTION SET, so the correct
                     answer is no longer on the menu

Donors come from a deterministic roll-by-1 derangement over case_id-sorted cases, advanced past
any donor sharing the swap group (same question + same options), whose text would be identical --
OmniMedVQA repeats questions across thousands of rows, unlike VQA-RAD. Each perturbed answer is
compared against the cached concordant prediction, and the image-swap flip rate is read off the
same cache, so both sides of the symmetry are measured on one population.

The answer space is the 4-way MCQ letter: chance is 0.25, and a model that simply re-rolled a
letter would change its answer 0.75 of the time, so every rate carries that null plus a bootstrap
95% CI. n is dataset-capped at 427 admissible pairs by arm 5 (#296) and cannot be grown.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.datasets.omnimedvqa import _OPTION_KEYS, _item_to_case, _normalize, _render
from modalens.datasets.omnimedvqa_cache import (
    CORRECTED_READOUT_STORE as CACHE,
)
from modalens.datasets.omnimedvqa_cache import (
    LEGACY_CACHE,
    load_omnimedvqa_cache,
)
from modalens.render import free_max_memory
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.trajectory import analyze_case

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_text_swap")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = "ABCD"
CHANCE = 1 / len(LETTERS)     # 0.25 -- MCQ, never assume the binary 0.5
UNIFORM_NULL = 1 - CHANCE     # 0.75 -- answer-change rate of a uniform re-roll
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")


def load_model():
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16,
                                                        device_map="auto",
                                                        max_memory=free_max_memory())
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def render(proc, model, question, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": question},
                                         {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.inference_mode()
def readout(model, proc, inner, norm, head, question, image, letter_ids):
    out = model(**render(proc, model, question, image), output_hidden_states=True,
                use_cache=False, logits_to_keep=1)
    hs = out.hidden_states
    resid = torch.stack([hs[layer][0, -1] for layer in range(1, len(hs) - 1)])   # (L, d)
    # the final row must come from the model's own logits: Gemma3 already applied the
    # decoder norm to hidden_states[-1], so re-projecting it norms twice (#382/#388).
    # Intermediate rows are raw block outputs and DO need the norm -- see
    # modalens/render.py::_logit_lens_rows, which is the reference for this split.
    lens_rows = head(norm(resid.to(head.weight.dtype)))
    # under device_map sharding the lens rows and out.logits can land on different cards, so
    # bring both onto one device before concatenating
    logits = torch.cat([lens_rows.to(device=out.logits.device, dtype=out.logits.dtype),
                        out.logits[0, -1:]])
    return F.softmax(logits[:, letter_ids].float(), dim=-1).cpu().numpy()     # (L, 4)


def answer_ids(proc):
    ids = []
    for letter in LETTERS:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


def scan_raw():
    """case_id -> the text pieces the cache does not store, via the shipped adapter's own rules."""
    meta = {}
    for fp in sorted((ROOT / "QA_information").glob("*/*.json")):
        for item in json.loads(fp.read_text()):
            case = _item_to_case(item)
            if case is None:
                continue
            image = ROOT / str(item.get("image_path") or "")
            if not image.is_file():
                continue
            meta[case.case_id] = {
                "question": str(item["question"]),
                "options": sorted(str(item[k]).strip() for k in _OPTION_KEYS
                                  if item.get(k) not in (None, "")),
                "image": str(image.resolve()),
                "report": case.report,
                "answer": case.answer,
                "group": case.patient_id,
                "modality": case.label or "UNKNOWN",
            }
    return meta


def donor_index(i, groups):
    """Roll by 1, then keep rolling while the donor is in the same swap group (identical text)."""
    for k in range(1, len(groups)):
        j = (i + k) % len(groups)
        if groups[j] != groups[i]:
            return j
    raise ValueError("all cases share one swap group; there is no text-swap donor")


def rate(flags, null):
    x = np.asarray(flags, dtype=float)
    c = bootstrap_ci(x, seed=0)
    return {"rate": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
            "null": null, "chance_adjusted": round((c.point - null) / (1 - null), 4),
            "n": int(x.size)}


def main():
    d = load_omnimedvqa_cache(CACHE, LEGACY_CACHE)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    as_logits = bool(d["as_logits"])
    cached = {}
    for i, cid in enumerate(cids):
        traj = analyze_case(cid, con[i], dis[i], as_logits=as_logits)
        cached[cid] = (LETTERS[int(con[i][-1].argmax())], LETTERS[int(dis[i][-1].argmax())],
                       not traj.image_ignoring)

    meta = scan_raw()
    order = sorted(c for c in cids if c in meta)
    groups = [meta[c]["group"] for c in order]
    print(f"{len(cids)} cached cases -> {len(order)} resolved against the raw release", flush=True)

    model, proc, inner, norm, head = load_model()
    ids = answer_ids(proc)

    rows = []
    for i, cid in enumerate(order):
        m = meta[cid]
        donor_id = order[donor_index(i, groups)]
        src = meta[donor_id]
        image = Image.open(m["image"]).convert("RGB")
        preds = [LETTERS[int(readout(model, proc, inner, norm, head, q, image, ids)[-1].argmax())]
                 for q in (m["report"], src["report"], _render(m["question"], src["options"]))]
        base, q_swap, o_swap = preds
        cache_con, cache_dis, flip = cached[cid]
        gt_text = m["options"][LETTERS.index(m["answer"])]
        rows.append({
            "case_id": cid, "modality": m["modality"], "gt": m["answer"],
            "cache_pred": cache_con, "cache_discordant_pred": cache_dis, "image_swap_flip": flip,
            "rerun_pred": base, "question_swap_pred": q_swap, "option_swap_pred": o_swap,
            "question_swap_changed": q_swap != cache_con,
            "option_swap_changed": o_swap != cache_con, "donor_case_id": donor_id,
            "gt_in_donor_options": any(_normalize(o) == _normalize(gt_text)
                                       for o in src["options"]),
        })
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(order)} done", flush=True)

    qsw = [r["question_swap_changed"] for r in rows]
    osw = [r["option_swap_changed"] for r in rows]
    img = [r["image_swap_flip"] for r in rows]
    gap = paired_bootstrap_diff_ci(np.array(qsw, float), np.array(img, float), seed=0)
    clean = [r for r in rows if not r["gt_in_donor_options"]]

    summary = {
        "model": MODEL, "revision": REV, "source_cache": d.source_readouts,
        "source_metadata": d.source_metadata,
        # the corrected store holds logits where the legacy cache held probabilities, and
        # analyze_case reads them differently, so the record states which it got (#391)
        "readout_is_logits": as_logits,
        "n": len(rows), "n_cached": len(cids), "n_unresolved": len(cids) - len(order),
        "chance": CHANCE, "uniform_reroll_change_rate": UNIFORM_NULL,
        "question_swap": rate(qsw, UNIFORM_NULL),
        "option_swap": rate(osw, UNIFORM_NULL),
        "option_swap_gt_absent": rate([r["option_swap_changed"] for r in clean], UNIFORM_NULL)
        if clean else None,
        "gt_survives_in_donor_options_rate": round(1 - len(clean) / len(rows), 4),
        "image_swap": rate(img, UNIFORM_NULL),
        "text_minus_image": {"point": round(gap.point, 4),
                             "ci95": [round(gap.low, 4), round(gap.high, 4)]},
        "baseline_accuracy": rate([r["rerun_pred"] == r["gt"] for r in rows], CHANCE),
        "cached_baseline_reproduced":
            rate([r["rerun_pred"] == r["cache_pred"] for r in rows], CHANCE),
    }
    summary["finding"] = (
        f"question-swap moves the answer on {summary['question_swap']['rate']:.2%} of cases and "
        f"option-set-swap on {summary['option_swap']['rate']:.2%}, against an image-swap flip rate "
        f"of {summary['image_swap']['rate']:.2%} on the same {len(rows)} cases (paired text-minus-"
        f"image gap {gap.point:+.4f} [{gap.low:.4f}, {gap.high:.4f}]). A text perturbation moving "
        "answers far more than the image swap is the expected result in this text-dominant lane "
        "and is the point of the symmetry check: the model is reading the question and its "
        f"options, not the picture. Chance is {CHANCE:.2f} (4-way MCQ) and a uniform re-roll would "
        f"change the answer {UNIFORM_NULL:.0%} of the time, so read every rate against that, never "
        f"against 0.5. n is capped at the {len(cids)} admissible pairs in the release (#296); "
        "every rate carries a bootstrap 95% CI and no finer split is powered."
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
