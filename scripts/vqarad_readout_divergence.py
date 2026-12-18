#!/usr/bin/env python3
"""Diagnose the fresh-vs-cache readout disagreement on VQA-RAD (#382).

#346 measured readout_forward_agreement = 0.654: a fresh forward pass and the committed
vqarad_logit_full.npz agree on only 65% of yes/no answers. This script runs the issue's
definition of done -- dump the tokenized prompt and the final-token answer logits from both
paths and diff them -- for every one of the 52 cases, along all three suspect axes:

  (a) pair provenance -- the cache was built from /data/DATASETS/VQA-RAD/pairs.json; the arm
      drivers rebuild the manifest and pairs (seed=0) at run time. Diff (report, image) per case.
  (b) readout convention -- the cache resolves answer ids IN the serialized chat context
      (answer_token_ids_for) and reads output.logits; the drivers tokenize bare "yes"/"no" and
      recompute head(norm(hidden_states[-1])). Compare ids and both projections side by side.
  (c) cache staleness -- re-run the cache builder's own path today and compare its final row
      against the stored npz row. If those differ on identical inputs, the cache predates a
      rendering change and must be rebuilt.

One forward pass per case is enough when (a) and the tokenized prompts come out identical --
every readout variant is then computed from that same pass. A second driver-style pass runs
only for cases whose inputs actually differ.

  (d) trajectory parity -- (a)-(c) only settle the FINAL answer, but #343 quotes a commitment
      layer, which reads every layer. So the whole per-layer trajectory is recomputed through
      MedGemmaLogitLens (the cache builder's own renderer, not a reimplementation) for both
      conditions, and the commitment statistic #343 actually cites is compared against the
      cached one. This is the "recompute the commitment layer from a fresh pass too" option
      from the #386 review, run rather than argued.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.data import load_cases
from modalens.datasets import vqarad as V
from modalens.lens import answer_token_ids_for
from modalens.pairing import build_pairs
from modalens.render import MedGemmaLogitLens, messages_for, prompt_context_for, question_for
from modalens.schema import Condition, Pair
from modalens.trajectory import analyze_case, partition_commitment, readout_is_logits

CACHE = Path("/data/DATASETS/VQA-RAD/vqarad_logit_full.npz")
PAIRS = Path("/data/DATASETS/VQA-RAD/pairs.json")
OUT = Path("/data/PROJECTS/modalens/outputs/vqarad_readout_divergence")
MODEL = "google/medgemma-27b-it"
REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
LABELS = ["yes", "no"]


def _free_max_memory(headroom=0.75):
    caps = {}
    for i in range(torch.cuda.device_count()):
        free = torch.cuda.mem_get_info(i)[0]
        caps[i] = f"{max(1, int(free * headroom) // 2**30)}GiB"
    return caps


def cache_inputs(proc, model, pair):
    """The builder's path: question_for(pair), pixel_values cast to the model dtype."""
    image = Image.open(pair.image_for(Condition.CONCORDANT)).convert("RGB")
    inputs = proc.apply_chat_template(messages_for(image, question_for(pair)),
                                      add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt")
    moved = {}
    for k, v in inputs.items():
        if not hasattr(v, "to"):
            moved[k] = v
        elif torch.is_floating_point(v):
            moved[k] = v.to(device=model.device, dtype=model.dtype)
        else:
            moved[k] = v.to(model.device)
    return moved


def driver_inputs(proc, model, question, image_path):
    """The arm drivers' path: rebuilt pairing, no dtype cast on pixel_values."""
    image = Image.open(image_path).convert("RGB")
    return proc.apply_chat_template(messages_for(image, question), add_generation_prompt=True,
                                    tokenize=True, return_dict=True,
                                    return_tensors="pt").to(model.device)


def readouts(model, norm, head, inputs, ctx_ids, bare_ids):
    out = model(**inputs, output_hidden_states=True, use_cache=False,
                return_dict=True, logits_to_keep=1)
    final = out.logits.reshape(-1, out.logits.shape[-1])[-1]
    lens = head(norm(out.hidden_states[-1][0, -1].to(head.weight.dtype)))
    return {
        "cache_conv": [float(final[i]) for i in ctx_ids],      # output.logits @ context ids
        "driver_conv": [float(lens[i]) for i in bare_ids],     # head(norm(h[-1])) @ bare ids
        "cross_final_bare": [float(final[i]) for i in bare_ids],
        "cross_lens_ctx": [float(lens[i]) for i in ctx_ids],
    }


def main():
    d = np.load(CACHE, allow_pickle=True)
    cids = [str(c) for c in d["case_ids"]]
    con = np.asarray(d["concordant"])
    stored_final = con[:, -1, :]

    cache_pairs = {p["case_id"]: Pair(**p) for p in json.loads(PAIRS.read_text())}
    V.build_manifest("/data/DATASETS/VQA-RAD", "outputs/vqarad_full/manifest.csv")
    rebuilt, _ = build_pairs(load_cases("outputs/vqarad_full/manifest.csv"), seed=0)
    rebuilt = {p.case_id: p for p in rebuilt}

    # (a) pair provenance
    provenance = []
    for c in cids:
        cp, rp = cache_pairs.get(c), rebuilt.get(c)
        if rp is None:
            provenance.append({"case_id": c, "missing_from_rebuilt": True})
            continue
        if (cp.report != rp.report
                or cp.concordant_image_id != rp.concordant_image_id
                or question_for(cp) != rp.report):
            provenance.append({"case_id": c, "cache_report": cp.report, "rebuilt_report": rp.report,
                               "cache_image": cp.concordant_image_id,
                               "rebuilt_image": rp.concordant_image_id})
    print(f"(a) pair provenance: {len(provenance)} of {len(cids)} cases differ")

    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    ctx = prompt_context_for(proc)
    ctx_ids = answer_token_ids_for(LABELS, proc, prompt_context=ctx)
    bare_ids = [int(proc.tokenizer(a, add_special_tokens=False)["input_ids"][0]) for a in LABELS]
    tok = proc.tokenizer.convert_ids_to_tokens
    print(f"(b) answer ids: context={ctx_ids} {[tok(i) for i in ctx_ids]} "
          f"bare={bare_ids} {[tok(i) for i in bare_ids]} match={ctx_ids == bare_ids}")

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, device_map="auto",
        max_memory=_free_max_memory())
    model.eval()
    model.requires_grad_(False)
    norm, head = model.model.language_model.norm, model.get_output_embeddings()

    rows, detail = [], None
    agree = {"cache_vs_stored": 0, "driver_vs_stored": 0, "cache_vs_driver": 0,
             "tokens_identical": 0, "pixels_identical": 0}
    with torch.inference_mode():
        for i, c in enumerate(cids):
            cp, rp = cache_pairs[c], rebuilt.get(c)
            ci = cache_inputs(proc, model, cp)
            di = driver_inputs(proc, model, rp.report, rp.concordant_image_id) if rp else None

            same_tok = di is not None and torch.equal(ci["input_ids"], di["input_ids"])
            same_px = di is not None and torch.equal(
                ci["pixel_values"], di["pixel_values"].to(ci["pixel_values"].dtype))
            agree["tokens_identical"] += int(same_tok)
            agree["pixels_identical"] += int(same_px)

            r = readouts(model, norm, head, ci, ctx_ids, bare_ids)
            r2 = r if (same_tok and same_px) else (
                readouts(model, norm, head, di, ctx_ids, bare_ids) if di else None)

            a_stored = int(np.argmax(stored_final[i]))
            a_cache = int(np.argmax(r["cache_conv"]))
            a_driver = int(np.argmax(r2["driver_conv"])) if r2 else None
            agree["cache_vs_stored"] += int(a_cache == a_stored)
            agree["driver_vs_stored"] += int(a_driver == a_stored)
            agree["cache_vs_driver"] += int(a_cache == a_driver)

            rows.append({"case_id": c, "stored": LABELS[a_stored], "fresh_cache_conv": LABELS[a_cache],
                         "fresh_driver_conv": LABELS[a_driver] if a_driver is not None else None,
                         "same_tokens": same_tok, "same_pixels": same_px,
                         "stored_row": [round(float(x), 4) for x in stored_final[i]],
                         "cache_conv": [round(x, 4) for x in r["cache_conv"]],
                         "driver_conv": [round(x, 4) for x in r2["driver_conv"]] if r2 else None})

            if detail is None and a_cache != a_stored:
                ids = ci["input_ids"][0].tolist()
                detail = {"case_id": c, "question": question_for(cp),
                          "n_tokens": len(ids), "input_ids_head": ids[:40], "input_ids_tail": ids[-40:],
                          "context_tail_text": proc.tokenizer.decode(ids[-40:]),
                          "stored_row": [float(x) for x in stored_final[i]],
                          "fresh": {k: [round(x, 4) for x in v] for k, v in r.items()}}
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(cids)} cases", flush=True)

    # (d) the #343 cross-reference: its causal-depth curve is fresh but its commitment layer comes
    # from the cached trajectory. Final-answer agreement alone does not license that -- the
    # commitment layer reads every layer, not the last one -- so recompute the whole trajectory
    # through the cache builder's own renderer and compare the statistic #343 actually quotes.
    renderer = MedGemmaLogitLens(model=model, processor=proc, answer_labels=LABELS,
                                 answer_token_ids=ctx_ids)
    dis = np.asarray(d["discordant"])
    as_logits = readout_is_logits(con, d["readout_method"] if "readout_method" in d.files else None)
    fresh_traj, cached_traj, layer_rows = [], [], []
    for i, c in enumerate(cids):
        pair = cache_pairs[c]
        f_con, _ = renderer(pair, Condition.CONCORDANT)
        f_dis, _ = renderer(pair, Condition.DISCORDANT)
        fresh_traj.append(analyze_case(c, f_con, f_dis, as_logits=as_logits))
        cached_traj.append(analyze_case(c, con[i], dis[i], as_logits=as_logits))
        layer_rows.append({
            "case_id": c,
            "fresh_commitment_layer": fresh_traj[-1].commitment_layer,
            "cached_commitment_layer": cached_traj[-1].commitment_layer,
            "fresh_image_ignoring": bool(fresh_traj[-1].image_ignoring),
            "cached_image_ignoring": bool(cached_traj[-1].image_ignoring),
            "max_abs_logit_delta": round(float(np.abs(f_con - con[i]).max()), 5),
        })
    f_part, c_part = partition_commitment(fresh_traj), partition_commitment(cached_traj)
    trajectory = {
        "fresh_commitment_layer_median": f_part.median,
        "cached_commitment_layer_median": c_part.median,
        "fresh_never_diverged_rate": round(f_part.never_diverged_rate, 4),
        "cached_never_diverged_rate": round(c_part.never_diverged_rate, 4),
        "per_case_commitment_layer_agreement": round(float(np.mean(
            [r["fresh_commitment_layer"] == r["cached_commitment_layer"] for r in layer_rows])), 4),
        "image_ignoring_agreement": round(float(np.mean(
            [r["fresh_image_ignoring"] == r["cached_image_ignoring"] for r in layer_rows])), 4),
        "max_abs_logit_delta_over_all_layers": round(
            max(r["max_abs_logit_delta"] for r in layer_rows), 5),
    }

    n = len(cids)
    summary = {"model": MODEL, "revision": REV, "cache_revision": str(d["model_revision"]),
               "n": n, "answer_ids": {"context": ctx_ids, "bare": bare_ids},
               "provenance_mismatches": len(provenance),
               "agreement": {k: round(v / n, 4) for k, v in agree.items()},
               "trajectory_fresh_vs_cached": trajectory,
               "verdict": None, "first_disagreeing_case": detail}
    frac = summary["agreement"]
    if frac["cache_vs_stored"] < 0.95:
        summary["verdict"] = ("STALE CACHE: re-running the builder's own path today does not "
                              "reproduce the stored rows -- rebuild vqarad_logit_full.npz and "
                              "restate the lane numbers")
    elif frac["cache_vs_driver"] < 0.95:
        summary["verdict"] = ("CONVENTION DIVERGENCE: builder path reproduces the cache but the "
                              "driver convention reads a different answer -- reconcile ids/projection")
    else:
        summary["verdict"] = "both paths agree with the cache; #346's 0.654 needs another explanation"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (OUT / "trajectory.json").write_text(json.dumps(layer_rows, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "first_disagreeing_case"}, indent=2))


if __name__ == "__main__":
    main()
