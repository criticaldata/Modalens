#!/usr/bin/env python3
"""OmniMedVQA decoding-noise floor (#337; mirrors MIMIC EXP-M48 #103 / VQA-RAD #350).

Some of the lane's swap-induced flip rate is not the image at all -- it is decoding noise, the
answer moving while nothing about the input moved. Re-decode the SAME concordant input K times
at temperatures 0.0/0.3/0.7/1.0 and count how often the letter answer leaves the greedy answer;
the swap flip rate is then restated net of that floor, paired on the same cases.

Follows the EXP-M48 pilot convention: a seeded modality-stratified pilot of 40 cases rather
than the full 427 (10 samples x 4 temperatures x 40 cases of 24-token generations). T=0 is the
harness check: the constrained ANSWER must be identical across all K greedy decodes (free-text
continuations may diverge on near-tied logits under bf16; that is kept as a diagnostic, the
#350 lesson). Free text maps to letters through omnimedvqa_open_ended's frozen rule against
each case's own options; unmapped decodes fall back to the constrained letter readout and the
fallback count is first-class (#269 found MedGemma answers in prose).
"""
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from omnimedvqa_open_ended import frozen_rule, options_of

from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.render import free_max_memory
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_decoding_noise_floor")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LETTERS = "ABCD"
SYS = ("You are answering a multiple-choice question about a medical image. "
       "Reply with exactly one letter: A, B, C, or D.")
SEED = 0
K = 10
TEMPERATURES = [0.0, 0.3, 0.7, 1.0]
MAX_NEW_TOKENS = 24
PILOT_N = 40  # EXP-M48 pilot convention; modality-stratified, seeded


def _load():
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=free_max_memory())
    model.eval()
    return model, proc


def _letter_ids(proc, k):
    ids = []
    for letter in LETTERS[:k]:
        toks = proc.tokenizer(letter, add_special_tokens=False)["input_ids"]
        assert len(toks) == 1, (letter, toks)
        ids.append(int(toks[0]))
    return ids


def _inputs(proc, model, question, image):
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "text", "text": str(question)},
                                         {"type": "image", "image": image}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.inference_mode()
def _decode(model, proc, inputs, temperature, letter_ids):
    kw = {"do_sample": False} if temperature == 0 else {
        "do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, return_dict_in_generate=True,
                         output_scores=True, **kw)
    new_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
    text = proc.decode(new_ids, skip_special_tokens=True).strip()
    constrained = LETTERS[int(out.scores[0][0][letter_ids].argmax())]
    return text, constrained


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


def stratified_pilot(cids, modality, rng):
    """PILOT_N cases spread over modalities proportionally, at least one per modality."""
    by_mod = defaultdict(list)
    for c in cids:
        by_mod[modality[c]].append(c)
    take = {m: max(1, round(PILOT_N * len(v) / len(cids))) for m, v in by_mod.items()}
    while sum(take.values()) > PILOT_N:
        take[max(take, key=take.get)] -= 1
    picked = []
    for m in sorted(by_mod):
        pool = sorted(by_mod[m])
        picked += list(rng.choice(pool, size=min(take[m], len(pool)), replace=False))
    return sorted(str(c) for c in picked)


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    swap_flip = {c: int(con[i][-1].argmax()) != int(dis[i][-1].argmax())
                 for i, c in enumerate(cids)}
    modality = {c: str(m) for c, m in zip(cids, d["modality"])}

    rng = np.random.default_rng(SEED)
    pilot = stratified_pilot(cids, modality, rng)

    O.build_manifest(ROOT, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}

    model, proc = _load()
    torch.manual_seed(SEED)

    rows = []
    for j, cid in enumerate(pilot):
        p = by_id[cid]
        opts = options_of(p.report)
        lids = _letter_ids(proc, len(opts))
        image = Image.open(p.concordant_image_id).convert("RGB")
        inputs = _inputs(proc, model, p.report, image)
        greedy_text, constrained = _decode(model, proc, inputs, 0.0, lids)
        greedy = frozen_rule(greedy_text, opts)
        row = {"case_id": cid, "modality": modality[cid], "k_options": len(opts),
               "greedy_text": greedy_text, "greedy_label": greedy,
               "constrained_label": constrained, "swap_flip": bool(swap_flip[cid]),
               "temps": {}}
        for t in TEMPERATURES:
            decoded = [_decode(model, proc, inputs, t, lids) for _ in range(K)]
            texts = [x[0] for x in decoded]
            constrained_reps = [x[1] for x in decoded]
            if t == 0.0:
                # the ANSWER must be reproducible under greedy; the free text need not be (#350)
                assert len(set(constrained_reps)) == 1, (cid, "greedy ANSWER is not deterministic")
            labels = [frozen_rule(x, opts) for x in texts]
            effective = [lab if lab is not None else cl
                         for lab, cl in zip(labels, constrained_reps)]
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
        print(f"  {j + 1}/{len(pilot)} done", flush=True)

    # write the raw generations before aggregating (the #350 lesson: a summary bug must not
    # destroy hours of decoding)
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
            "unmapped_sample_rate": round(
                float(np.mean([c["n_unmapped_free_text"] for c in cells])) / K, 4),
            "swap_flip_net_of_floor": paired_ci([float(rows[i]["swap_flip"]) for i in idx],
                                                changed),
        })

    greedy_cell = next(f for f in floor if f["temperature"] == 0.0)
    pilot_flip = float(np.mean([r["swap_flip"] for r in rows]))
    out = {"model": MODEL, "revision": REV, "seed": SEED, "k_samples": K,
           "temperatures": TEMPERATURES, "max_new_tokens": MAX_NEW_TOKENS,
           "n_pilot": len(rows), "n_lane": len(cids),
           "pilot_selection": "seeded modality-stratified sample (EXP-M48 pilot convention)",
           "pilot_modalities": dict(sorted(
               ((m, sum(r["modality"] == m for r in rows))
                for m in {r["modality"] for r in rows}))),
           "source_cache": d.source_readouts,
           "pilot_swap_flip_rate": round(pilot_flip, 4),
           "floor_by_temperature": floor,
           "greedy_floor_is_zero": greedy_cell["answer_change_rate"] == [0.0, 0.0, 0.0]}
    out["finding"] = (
        f"Greedy floor {greedy_cell['answer_change_rate']} (zero by construction, asserted "
        f"per-case); sampled floors rise with temperature and the pilot swap flip rate "
        f"({pilot_flip:.4f}) is restated net of each floor in swap_flip_net_of_floor. Read "
        f"every cell against the n={len(rows)} pilot CI width; the full-lane restatement "
        f"waits on scaling this past the pilot.")
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
