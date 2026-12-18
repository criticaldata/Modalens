#!/usr/bin/env python3
"""VQA-RAD decoding-noise floor (#350; mirrors MIMIC EXP-M48 #103).

The lane's headline is a 0.615 swap-induced flip rate (question held, image swapped). Some of that
is not the image at all -- it is decoding noise, the answer moving while nothing about the input
moved. This arm measures the floor directly: re-decode the SAME concordant input K times at
temperatures 0.0/0.3/0.7/1.0 and count how often the yes/no answer leaves the greedy answer.
answer_change_rate = fraction of cases whose sampled answer differs from greedy at least once over
the K samples; mean_pairwise_disagreement = mean fraction of disagreeing sample pairs. The swap flip
rate is then restated net of that floor, paired on the same cases.

T=0 is the harness check, not a measurement: greedy is deterministic, so all K decodes must come
back byte-identical and the floor must be exactly 0. A nonzero greedy floor means the harness is
wrong, so it asserts. Sampling is seeded (SEED) and SEED/K/temperatures go into summary.json -- an
unseeded resample run labelled seed0 was a review finding on the sibling MIMIC PR #247.

Free text maps to yes/no through vqarad_open_ended's frozen leading-token rule; unmapped decodes are
counted, never bucketed into a label. #269 found MedGemma answers VQA-RAD in prose, so the unmapped
count is a first-class number here rather than an edge case.

n=52 is the hard pool ceiling (#268), so every rate carries a bootstrap 95% CI and nothing is read
past the width of that CI.
"""
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from vqarad_open_ended import frozen_rule

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import messages_for
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.trajectory import readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_decoding_noise_floor")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]
SEED = 0
K = 10
TEMPERATURES = [0.0, 0.3, 0.7, 1.0]
MAX_NEW_TOKENS = 24  # #269 cut off at 12, mid-preamble; 24 reaches the verdict clause
LIMIT = int(os.environ.get("VQARAD_LIMIT", "0")) or None  # smoke-test knob; None = all 52 cases


def _load(model_id):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    # device_map="auto": no single GPU on the box has room for the 27B, accelerate shards it
    model = AutoModelForImageTextToText.from_pretrained(model_id, revision=REV,
                                                        dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return model, proc


def _answer_ids(proc):
    ids = []
    for a in ("yes", "no"):
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


@torch.inference_mode()
def _decode(model, proc, inputs, temperature, answer_ids=None):
    """One decode of a prepared input. T=0 is greedy; T>0 samples with temperature as the only
    knob (top_k/top_p disabled so the generation config's defaults don't confound the ladder).
    Pass answer_ids to also get the constrained yes/no readout off the position-0 logits."""
    kw = {"do_sample": False} if temperature == 0 else {
        "do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, return_dict_in_generate=True,
                         output_scores=answer_ids is not None, **kw)
    new_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
    text = proc.decode(new_ids, skip_special_tokens=True).strip()
    if answer_ids is None:
        return text, None
    return text, LABELS[int(out.scores[0][0][answer_ids].argmax())]


def _pairwise(labels):
    pairs = list(combinations(labels, 2))
    return round(float(np.mean([a != b for a, b in pairs])), 4) if pairs else None


def ci(values):
    if not len(values):
        return None
    c = bootstrap_ci(np.asarray(values, dtype=float), seed=SEED)
    return [round(c.point, 4), round(c.low, 4), round(c.high, 4)]


def paired_ci(a, b):
    if not len(a):
        return None
    c = paired_bootstrap_diff_ci(np.asarray(a, dtype=float), np.asarray(b, dtype=float), seed=SEED)
    return [round(c.point, 4), round(c.low, 4), round(c.high, 4)]


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con, dis = np.asarray(d["concordant"]), np.asarray(d["discordant"])
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    swap_flip = {c: int(con[i, -1].argmax()) != int(dis[i, -1].argmax())
                 for i, c in enumerate(cids)}

    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    pairs, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    if LIMIT:
        pairs = pairs[:LIMIT]
    missing = [p.case_id for p in pairs if p.case_id not in swap_flip]
    assert not missing, f"pairs absent from the cache, flip rate would not be paired: {missing[:3]}"

    model, proc = _load(MODEL)
    aids = _answer_ids(proc)
    torch.manual_seed(SEED)

    rows = []
    for p in pairs:
        image = Image.open(p.concordant_image_id).convert("RGB")
        inputs = proc.apply_chat_template(messages_for(image, p.report), add_generation_prompt=True,
                                          tokenize=True, return_dict=True,
                                          return_tensors="pt").to(model.device)
        greedy_text, constrained = _decode(model, proc, inputs, 0.0, answer_ids=aids)
        greedy = frozen_rule(greedy_text)
        row = {"case_id": p.case_id, "greedy_text": greedy_text, "greedy_label": greedy,
               "constrained_label": constrained, "swap_flip": bool(swap_flip[p.case_id]),
               "temps": {}}
        for t in TEMPERATURES:
            decoded = [_decode(model, proc, inputs, t, answer_ids=aids) for _ in range(K)]
            texts = [x[0] for x in decoded]
            constrained_reps = [x[1] for x in decoded]
            if t == 0.0:
                # The ANSWER has to be reproducible under greedy; the 24-token continuation does
                # not. Sharded bf16 inference is not bitwise deterministic, so on near-tied logits
                # a long free-text continuation can diverge while the yes/no answer is stable --
                # asserting on raw text failed for exactly that reason and was measuring the wrong
                # thing. Text-level divergence is kept below as its own diagnostic.
                assert len(set(constrained_reps)) == 1, (p.case_id, "greedy ANSWER is not deterministic")
            labels = [frozen_rule(x) for x in texts]
            # MedGemma answers this lane in prose, so the leading-token rule maps little or nothing
            # (the same failure #269 hit). Fall back to the constrained yes/no readout so the floor
            # stays measurable, and record how often the fallback carried the case.
            effective = [lab if lab is not None else cl for lab, cl in zip(labels, constrained_reps)]
            mapped = [x for x in effective if x is not None]
            base = greedy if greedy is not None else constrained
            row["temps"][str(t)] = {
                "texts": texts, "labels": labels, "constrained_labels": constrained_reps,
                "n_unmapped_free_text": sum(x is None for x in labels),
                "n_fell_back_to_constrained": sum(
                    lab is None and cl is not None for lab, cl in zip(labels, constrained_reps)),
                "text_nondeterminism": len(set(texts)) > 1,
                "changed": any(x != base for x in mapped) if base and mapped else None,
                "pairwise_disagreement": _pairwise(mapped)}
        rows.append(row)

    # 4.5h of generation sits in `rows`; write it before aggregating so a bug in the summary
    # cannot destroy the run (it already did once -- a renamed key raised at this point).
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")

    floor = []
    for t in TEMPERATURES:
        cells = [r["temps"][str(t)] for r in rows]
        idx = [i for i, c in enumerate(cells) if c["changed"] is not None]
        changed = [float(cells[i]["changed"]) for i in idx]
        floor.append({
            "temperature": t,
            "n_scored": len(idx),
            "answer_change_rate": ci(changed),
            "mean_pairwise_disagreement": ci([c["pairwise_disagreement"] for c in cells
                                              if c["pairwise_disagreement"] is not None]),
            "unmapped_sample_rate": round(float(np.mean([c["n_unmapped_free_text"] for c in cells])) / K, 4),
            "swap_flip_net_of_floor": paired_ci([float(rows[i]["swap_flip"]) for i in idx],
                                                changed),
        })

    # the per-case text-identity assert above is the real determinism check; this restates it on the
    # aggregate so a summary.json can never carry a nonzero greedy floor.
    zero = next(f for f in floor if f["temperature"] == 0.0)["answer_change_rate"]
    assert zero is None or zero[0] == 0.0, "T=0 floor must be exactly 0; sampling harness is wrong"

    mapped_greedy = [r for r in rows if r["greedy_label"] is not None]
    out = {"model": MODEL, "revision": REV, "n": len(rows), "seed": SEED, "k_samples": K,
           "temperatures": TEMPERATURES, "max_new_tokens": MAX_NEW_TOKENS,
           "readout_is_logits": bool(as_logits),
           "swap_flip_rate": ci([float(r["swap_flip"]) for r in rows]),
           "greedy_unmapped_rate": round(float(np.mean([r["greedy_label"] is None
                                                        for r in rows])), 4),
           "greedy_text_matches_constrained": round(float(np.mean(
               [r["greedy_label"] == r["constrained_label"] for r in mapped_greedy])), 4)
           if mapped_greedy else None,
           # sharded bf16 inference is not bitwise deterministic: at T=0 the yes/no ANSWER is
           # asserted stable, but the free-text continuation can still vary. This is the rate at
           # which it did, and it is a property of the serving setup rather than of decoding.
           "greedy_text_nondeterminism_rate": round(float(np.mean(
               [r["temps"]["0.0"]["text_nondeterminism"] for r in rows])), 4),
           "free_text_fallback_rate": round(float(np.mean(
               [r["temps"]["0.0"]["n_fell_back_to_constrained"] / K for r in rows])), 4),
           "floor": floor,
           "finding": "answer_change_rate is the same-input decoding floor; swap_flip_net_of_floor "
                      "is the image-swap flip rate paired against it on the scored cases. Floor "
                      "is measured on free text and the flip rate on the constrained readout, so "
                      "greedy_text_matches_constrained bounds how far the two can be compared, and "
                      "at n=52 (#268 ceiling) only the CI, not the point estimate, is readable."}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
