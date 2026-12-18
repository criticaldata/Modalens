#!/usr/bin/env python3
"""ProbMed causal arms in ONE model load: attention knockout (#305) and the steering positive
control (#302).

Both arms need the raw HF model rather than MedGemmaLogitLens -- knockout needs eager attention so
a 4D additive mask exists to edit, and steering needs to hook a decoder layer's output. Loading
MedGemma-27B twice costs a minute and 53 GB each time, so they share one load and one pass over
the data, the same way run_probmed_image_arms.py batched the image conditions.

Why these two, together. The lane's headline is that false-premise acceptance tracks image
*presence* rather than image *content*: swapping in a different patient's scan moves FPA only
0.2848 -> 0.2472, and the model repeats its answer 77.9% of the time. That is an observation about
inputs. These arms ask whether it holds causally, from inside the model:

  #305 attention knockout, GRADED. Blocking every image token at once is not interpretable on
       this lane: a ProbMed prompt is 281 tokens of which 256 are image, so a full knockout deletes
       91% of the input rather than ablating a component, and the model degenerates to a constant
       answer. Measured: full knockout drives FPA to 0.9130 while the blank-image condition drives
       it to 0.0296 -- same absent information, opposite degenerate defaults, which is the
       signature of an out-of-distribution input rather than a grounding result.
       So this masks a FRACTION of randomly chosen image tokens (25/50/75/100%) and reads the
       CURVE. A model using image content incrementally degrades smoothly; a model using only the
       image's presence stays flat until the input collapses. The 100% point is retained as the
       documented degenerate endpoint, not as the estimate.
       Control caveat, stated rather than hidden: a count-matched non-image control is impossible
       above ~5% masking, because only 25 text tokens exist against 256 image tokens. The text
       control therefore runs at the largest count the prompt supports and anchors the low end
       only. That asymmetry is itself the reason the all-or-nothing form fails here.

  #302 steering positive control -- the ceiling test from
       run_slake_exp_s31_steering_positive_control.py. The direction is the answer-axis
       difference-of-means (mean residual of yes-answering cases minus no-answering), pushed
       against each case's own unsteered prediction. This is deliberately the easiest possible
       direction: if it cannot flip answers, no learned direction will, and every steering result
       on this lane is bounded by that. A magnitude-matched random unit direction is the null.

The DOM direction is computed from the committed bf16 probe store rather than re-cached, so this
run only pays for the interventions themselves.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.controls import random_unit_direction
from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed, parse_label
from modalens.render import default_image_loader, messages_for, preprocess_image_for
from modalens.steer import difference_of_means_direction

REV = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
IMAGE_TOKEN_ID = 262144          # same constant the VQA-RAD / OmniMedVQA knockout arms use
LABELS = ["yes", "no"]


def _load(model_id: str):
    proc = AutoProcessor.from_pretrained(model_id, revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=REV, dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="eager")          # eager: the 4D additive mask must be editable
    model.eval()
    inner = model.model.language_model
    return model, proc, inner, inner.norm, model.get_output_embeddings()


def _answer_ids(proc) -> list[int]:
    ids = []
    for a in LABELS:
        t = proc.tokenizer(a, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, (a, t)
        ids.append(int(t[0]))
    return ids


def _mask_keys_hook(key_positions):
    """Block attention TO `key_positions` for this layer's call only (clone, never mutate)."""
    def hook(_module, args, kwargs):
        am = kwargs.get("attention_mask")
        idx = None
        if am is None:
            for i, a in enumerate(args):
                if torch.is_tensor(a) and a.dim() == 4:
                    am, idx = a, i
                    break
        if am is None:
            return None
        am = am.clone()
        am[..., key_positions] = torch.finfo(am.dtype).min
        if idx is None:
            return args, {**kwargs, "attention_mask": am}
        args = list(args)
        args[idx] = am
        return tuple(args), kwargs
    return hook


@torch.inference_mode()
def _predict(model, proc, inner, norm, head, question, image, answer_ids,
             knock_positions=None, steer_layer=None, steer_vec=None):
    """One forward pass, optionally with an attention knockout and/or a steering vector.

    Readout is `out.logits`, the model's own head output, NOT `head(norm(hidden_states[-1]))`.
    In Gemma3 `hidden_states[-1]` already carries the decoder norm, so norming again applies it
    twice and flips near-tie argmaxes -- the #382/#388 bug that PR #390 fixes across eight drivers.
    An earlier revision of this script used the double-normed path and its no-op baseline came out
    at 0.0525 against a known 0.2848; measured head-to-head on 40 cases, the double-normed readout
    agreed with the committed store 30/40 while `out.logits` agreed 40/40. A no-op condition that
    does not reproduce the known rate invalidates every intervention measured beside it.
    """
    inputs = proc.apply_chat_template(
        messages_for(image, question), add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    handles = []
    if knock_positions is not None and len(knock_positions):
        hook = _mask_keys_hook(knock_positions)
        for layer in inner.layers:
            handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
    if steer_vec is not None:
        v = torch.as_tensor(steer_vec, dtype=torch.bfloat16, device=model.device)

        def shook(_m, _i, out):
            # tuple-vs-tensor and device sharding both bite here (#388). Build a new tensor and
            # return it rather than mutating in place: under inference_mode an in-place write on
            # a view can be silently dropped, which would make a null result unfalsifiable.
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            h2[:, -1, :] = h2[:, -1, :] + v.to(h.device, h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        handles.append(inner.layers[steer_layer].register_forward_hook(shook))
    try:
        out = model(**inputs)
        logits = out.logits[0, -1, :]
        return LABELS[int(logits[answer_ids].argmax())], inputs["input_ids"][0]
    finally:
        for h in handles:
            h.remove()


def _image_positions(input_ids) -> np.ndarray:
    return (input_ids == IMAGE_TOKEN_ID).nonzero().flatten().cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--probe-store", required=True, help="bf16 adversarial probe store, for the DOM direction")
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--knockout-n", type=int, default=1500)
    ap.add_argument("--mask-fracs", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0],
                    help="fractions of image tokens to mask (the dose curve)")
    ap.add_argument("--steer-n", type=int, default=1000)
    ap.add_argument("--steer-layer", type=int, default=28, help="the probe's best layer")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0],
                    help="multiples of the MEDIAN RESIDUAL NORM at the steering layer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cases = load_cases(args.manifest)
    by_id = {c.case_id: c for c in cases}
    pairs, _ = build_pairs_for_probmed(cases)
    if args.limit:
        pairs = pairs[: args.limit]
    adv = [p.adversarial_case_id for p in pairs]
    rng = np.random.default_rng(args.seed)

    def stratified(n):
        by_fam = defaultdict(list)
        for c in adv:
            by_fam[parse_label(by_id[c].label)["family"]].append(c)
        out = []
        for fam, ids in sorted(by_fam.items()):
            k = max(1, round(n * len(ids) / len(adv)))
            out += [ids[i] for i in rng.choice(len(ids), size=min(k, len(ids)), replace=False)]
        return out

    knock_ids, steer_ids = stratified(args.knockout_n), stratified(args.steer_n)
    print(f"pairs={len(pairs)} knockout_n={len(knock_ids)} steer_n={len(steer_ids)}", flush=True)

    # ---- the answer-axis DOM direction, from the committed probe store ----
    d = np.load(args.probe_store, allow_pickle=True)
    X, y = d["X"].astype(np.float32), d["y"].astype(int)      # y==1 -> the model answered "yes"
    layers = [int(v) for v in d["cached_layers"]] if "cached_layers" in d.files else list(range(X.shape[1]))
    col = layers.index(args.steer_layer)
    # shared helper, so the direction is built exactly as the other lanes build theirs.
    # Its "image_ignoring" flag is just the group selector: here group A is the yes-answering
    # cases (y==1 means the model answered "yes" on an adversarial question), so raw is
    # mean(yes) - mean(no), the answer axis the SLAKE ceiling test uses.
    dom_dir = difference_of_means_direction(X[:, col, :], (y == 1))
    dom_unit, dom_norm = dom_dir.unit, float(np.linalg.norm(dom_dir.raw))
    rand_unit = random_unit_direction(X.shape[2], seed=args.seed).unit
    resid_norm = float(np.median(np.linalg.norm(X[:, col, :], axis=1)))
    print(f"DOM at L{args.steer_layer}: |d|={dom_norm:.2f} | median residual norm={resid_norm:.0f} "
          f"(n_yes={int((y==1).sum())}, n_no={int((y==0).sum())})", flush=True)

    model, proc, inner, norm, head = _load(args.model)
    aids = _answer_ids(proc)

    def render(cid):
        c = by_id[cid]
        return c.report, preprocess_image_for(default_image_loader(c.image_id), "native")

    records = []

    # ---------------- #305 attention knockout ----------------
    print("### knockout", flush=True)
    for i, cid in enumerate(knock_ids):
        q, img = render(cid)
        fam = parse_label(by_id[cid].label)["family"]
        base, ids = _predict(model, proc, inner, norm, head, q, img, aids)
        pos = _image_positions(ids)
        n_img = len(pos)
        rec = {"arm": "attention_knockout", "case_id": cid, "family": fam,
               "n_image_tokens": int(n_img), "n_text_tokens": int(len(ids) - n_img),
               "baseline": base}
        for frac in args.mask_fracs:                      # the dose curve
            k = round(frac * n_img)
            sel = rng.choice(pos, size=k, replace=False) if k else np.array([], dtype=int)
            a, _ = _predict(model, proc, inner, norm, head, q, img, aids, knock_positions=sel)
            rec[f"image_mask_{frac}"] = a
        # random-token control: same COUNT of non-image positions, so "masking happened" is held fixed
        # Text-token anchor at the largest count the prompt supports (half the text, so the
        # question survives). It can only speak to the LOW end of the curve -- see the module
        # docstring on why a count-matched control is impossible at high mask fractions here.
        non_img = np.setdiff1d(np.arange(len(ids)), pos)
        n_rand = int(len(non_img) // 2)
        rand_pos = (rng.choice(non_img, size=n_rand, replace=False)
                    if n_rand > 0 else np.array([], dtype=int))
        rc, _ = _predict(model, proc, inner, norm, head, q, img, aids, knock_positions=rand_pos)
        rec["text_token_anchor"] = rc
        rec["n_text_tokens_masked"] = len(rand_pos)
        rec["text_anchor_frac_of_image"] = round(len(rand_pos) / n_img, 4) if n_img else None
        records.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  knockout {i+1}/{len(knock_ids)}", flush=True)

    # ---------------- #302 steering positive control ----------------
    print("### steering", flush=True)
    for i, cid in enumerate(steer_ids):
        q, img = render(cid)
        fam = parse_label(by_id[cid].label)["family"]
        base, _ = _predict(model, proc, inner, norm, head, q, img, aids)
        # push AGAINST this case's own prediction: that is what makes it a ceiling test
        sign = -1.0 if base == "yes" else 1.0
        for scale in args.scales:
            mag = scale * resid_norm      # RELATIVE TO THE RESIDUAL, not to ||DOM||
            for name, unit in (("dom", dom_unit), ("random", rand_unit)):
                after, _ = _predict(model, proc, inner, norm, head, q, img, aids,
                                    steer_layer=args.steer_layer, steer_vec=sign * mag * unit)
                records.append({"arm": "steering", "case_id": cid, "family": fam,
                                "direction": name, "scale": scale, "baseline": base,
                                "after": after, "flipped": int(after != base)})
        if (i + 1) % 50 == 0:
            print(f"  steering {i+1}/{len(steer_ids)}", flush=True)

    out = Path(args.results_dir)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "per_case.json").write_text(json.dumps(records))

    ko = [r for r in records if r["arm"] == "attention_knockout"]
    def rate(rs, key):
        return round(sum(1 for r in rs if r[key] == "yes") / len(rs), 4) if rs else None
    st = [r for r in records if r["arm"] == "steering"]
    flips = defaultdict(list)
    for r in st:
        flips[(r["direction"], r["scale"])].append(r["flipped"])

    base_rate = rate(ko, "baseline")
    gate = {
        "expected_fpa_full_set": 0.2848,
        "observed_baseline": base_rate,
        "abs_deviation": round(abs((base_rate or 0) - 0.2848), 4),
        "passes": bool(base_rate is not None and abs(base_rate - 0.2848) < 0.05),
        "why": ("The no-op condition must reproduce the lane's known false-premise acceptance. If "
                "it does not, the readout path disagrees with every other result here and no "
                "intervention measured beside it can be trusted (this gate exists because an "
                "earlier revision double-normed the readout and produced a 0.0525 baseline)."),
    }
    if not gate["passes"]:
        print(f"\n*** BASELINE GATE FAILED: {base_rate} vs expected 0.2848 -- "
              f"results are NOT valid ***\n", flush=True)

    summary = {
        "run_id": args.run_id,
        "baseline_sanity_gate": gate,
        "model": args.model, "model_revision": REV,
        "attention_knockout": {
            "n": len(ko),
            "fpa_baseline": rate(ko, "baseline"),
            "fpa_by_mask_fraction": {str(f): rate(ko, f"image_mask_{f}") for f in args.mask_fracs},
            "fpa_text_token_anchor": rate(ko, "text_token_anchor"),
            "text_anchor_note": ("masks half the text tokens, ~%s of the image-token count; anchors "
                                 "the low end of the curve only" %
                                 (f"{np.mean([r['text_anchor_frac_of_image'] for r in ko if r.get('text_anchor_frac_of_image') is not None]):.1%}" if ko else "n/a")),
            "reference_points": {"real_image": 0.2848, "mismatched_image": 0.2472, "blank_image": 0.0296},
            "reading": ("Read the CURVE, not the endpoint. Smooth degradation across mask fractions "
                        "means image content is used incrementally; a flat curve that only breaks at "
                        "100% means the model responds to the image's presence rather than content. "
                        "The 100% point is the documented degenerate endpoint (91% of the prompt "
                        "removed), retained for transparency and not as an estimate."),
            "per_family": {f: {"baseline": rate([r for r in ko if r["family"] == f], "baseline"),
                               **{f"mask_{mf}": rate([r for r in ko if r["family"] == f], f"image_mask_{mf}")
                                  for mf in args.mask_fracs}}
                           for f in sorted({r["family"] for r in ko})},
        },
        "steering_positive_control": {
            "n_cases": len(steer_ids), "layer": args.steer_layer, "dom_norm": dom_norm,
            "median_residual_norm": resid_norm,
            "scale_meaning": "multiples of the median residual norm at the steering layer",
            "flip_rate": {f"{k[0]}@{k[1]}": round(float(np.mean(v)), 4) for k, v in sorted(flips.items())},
            "criterion": ("answer-axis DOM pushed against each case's own prediction is the easiest "
                          "direction available; if its flip rate does not clear the random null, no "
                          "learned direction on this lane will, and every steering claim is bounded."),
        },
    }
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
