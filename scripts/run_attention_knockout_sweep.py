#!/usr/bin/env python3
"""EXP-M61 #267: layer-swept attention knockout to image tokens on MIMIC.

The commitment-layer story rests on when two readout trajectories reconverge, which is purely
observational: it says nothing about whether the image is being READ at that depth. Attention
knockout is the causal version. Mask attention from text positions to image-token positions at one
layer, sweep the layer across depth, and measure where losing image access actually changes the
answer. If the answer never changes at any layer, the image is not being read anywhere, which is a
far stronger statement than a reconvergence median.

FOUR ARMS, three of them controls, and none of them optional:

* ``image``   mask text -> image attention at the swept layer. The measurement.
* ``random``  mask the same NUMBER of non-image key positions at the same layer, drawn per case
              from a seeded RNG. Without this, any effect is confounded with simply removing
              attention mass rather than removing the IMAGE specifically.
* ``all``     mask text -> image attention at EVERY layer at once. The positive control: it must
              move the answer distribution materially, and it should land near the image-dropped
              arm of #266. If it does not move, the mask is not doing what this code claims and no
              per-layer number from this run may be reported.
* ``noop``    mask nothing, through the identical hook path. Must be BIT-identical to the
              unhooked baseline. This is what separates "the hook is inert" from "the image does
              not matter", two readings that produce the same flat sweep curve.

WHY THE ATTENTION IMPLEMENTATION IS PINNED TO EAGER. The hook rewrites the additive mask that the
attention module receives as a kwarg. Under SDPA, transformers passes ``attention_mask=None`` and
lets SDPA build its own causal mask internally, so there is nothing to rewrite and the hook becomes
a SILENT no-op: it runs, it raises nothing, and every layer reports a zero flip rate that reads
exactly like "the image is never used". Measured directly on this transformers version (5.3.0):
eager delivers a ``[1, 1, q, k]`` float mask, sdpa delivers ``None``. So the model is loaded with
``attn_implementation="eager"`` and the hook asserts the mask is not None on every call.

WHY ONLY TEXT QUERY ROWS ARE MASKED. Masking an entire key column would also cut image tokens off
from each other, and the first image position would then have every allowed key masked, giving a
softmax over all -inf and a NaN that propagates to the logits. Restricting the mask to text query
rows is both what the issue specifies (attention FROM text positions) and what keeps every row with
at least one live key. The driver asserts no row is fully masked rather than trusting the argument.

Sliding-window note: 52 of the 62 layers are sliding_attention with a 1024-token window. Measured
on the real test cohort the longest prompt is 697 tokens (median 373), so no layer truncates and the
depth sweep is not silently comparing windowed layers against full ones. Asserted at runtime.

PHI: no report text, dicom id or study id is written. Only per-case predictions keyed by case_id
(itself a dicom id, so it is hashed) and aggregate counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION
from modalens.schema import Condition, Pair

IMAGE_TOKEN_ID = 262144        # Gemma3 / MedGemma image placeholder, config.image_token_id
MM_TOKENS_PER_IMAGE = 256      # config.mm_tokens_per_image, asserted per case
ARMS = ("noop", "image", "random", "all")

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def patient_of(pair: Pair) -> str:
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_case(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:16]


def patient_spread_subsample(pairs: list[Pair], limit: int, seed: int = 0) -> list[Pair]:
    """Take ``limit`` cases spread ACROSS patients, not the first ``limit`` rows.

    The real pair file is fully patient-grouped (measured: 3199 cases, 293 patients, and exactly 293
    adjacency runs), so ``pairs[:500]`` covers only 48 patients. Every CI in this driver is a
    patient-clustered bootstrap, so a head-of-file slice would resample 48 clusters instead of 293
    and report an interval that is both far wider and drawn from an unrepresentative sixth of the
    cohort, while the case count still looked like a healthy 500.

    Round-robin over patients: one case from each patient, then a second from each, and so on. At
    limit=500 over 293 patients that reaches every patient. Within-patient order is shuffled by
    seed, and patient order is shuffled too, so the tail of the budget is not always spent on the
    same alphabetically-first patients.
    """
    if not limit or limit >= len(pairs):
        return list(pairs)
    by_patient: dict[str, list[int]] = {}
    for i, pair in enumerate(pairs):
        by_patient.setdefault(patient_of(pair), []).append(i)
    rng = np.random.default_rng(seed)
    groups = sorted(by_patient)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(by_patient[g])
    picked: list[int] = []
    depth = 0
    while len(picked) < limit:
        added = False
        for g in groups:
            if depth < len(by_patient[g]):
                picked.append(by_patient[g][depth])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        depth += 1
    # Restore cohort order so the subsample is reproducible and comparable run to run.
    return [pairs[i] for i in sorted(picked)]


class KnockoutHook:
    """Rewrite the additive attention mask so text queries cannot see chosen key positions.

    Installed as a forward PRE hook on the attention module with ``with_kwargs=True``, because the
    mask arrives as a keyword argument and the only way to change what attention computes is to
    replace it before the module runs.

    ``key_positions`` and ``query_positions`` are set per case. ``enabled=False`` returns the
    inputs untouched, which is the ``noop`` arm and must be bit-identical to running unhooked.
    """

    def __init__(self, layer_index: int):
        self.layer_index = layer_index
        self.enabled = False
        self.key_positions: np.ndarray | None = None
        self.query_positions: np.ndarray | None = None
        self.n_calls = 0
        self.n_masked_calls = 0
        self.saw_none_mask = False
        self.last_mask_shape: tuple[int, ...] | None = None

    def __call__(self, module, args, kwargs):
        import torch

        self.n_calls += 1
        mask = kwargs.get("attention_mask")
        if mask is None:
            # Do not silently continue. A None mask means SDPA built its own causal mask and this
            # hook cannot touch what attention actually computes, so every flip rate downstream
            # would be a fabricated zero.
            self.saw_none_mask = True
            raise RuntimeError(
                f"layer {self.layer_index} received attention_mask=None, so the knockout hook "
                f"cannot modify attention. This happens under the SDPA fast path. Load the model "
                f"with attn_implementation='eager'. Refusing to report an unmodified forward pass "
                f"as a knockout."
            )
        self.last_mask_shape = tuple(mask.shape)
        if not self.enabled or self.key_positions is None or len(self.key_positions) == 0:
            return None

        mask = mask.clone()
        neg = torch.finfo(mask.dtype).min
        keys = torch.as_tensor(self.key_positions, device=mask.device, dtype=torch.long)
        if self.query_positions is None:
            mask[..., keys] = neg
        else:
            queries = torch.as_tensor(
                self.query_positions, device=mask.device, dtype=torch.long
            )
            # index_put on the row/column cross product; a plain mask[..., q, k] would broadcast
            # elementwise and silently mask only the diagonal of the pair list.
            mask[..., queries.unsqueeze(-1), keys.unsqueeze(0)] = neg

        # No row may be fully masked: softmax over all -inf is NaN, which would surface as a
        # garbage prediction rather than an error.
        live = (mask > neg / 2).any(dim=-1)
        if not bool(live.all()):
            raise RuntimeError(
                f"layer {self.layer_index}: {int((~live).sum())} query rows have every key masked, "
                f"which yields NaN after softmax"
            )
        self.n_masked_calls += 1
        kwargs["attention_mask"] = mask
        return args, kwargs


def image_token_positions(inputs) -> np.ndarray:
    """Positions of the image placeholders, cross-checked between the two available signals.

    ``input_ids == 262144`` and ``token_type_ids == 1`` should mark the identical set. They are
    compared rather than one being trusted, because if they disagree the knockout would be masking
    the wrong columns and the sweep would still produce a plausible-looking curve.
    """
    ids = inputs["input_ids"][0].detach().cpu().numpy()
    by_id = np.flatnonzero(ids == IMAGE_TOKEN_ID)
    if "token_type_ids" in inputs:
        tt = inputs["token_type_ids"][0].detach().cpu().numpy()
        by_type = np.flatnonzero(tt == 1)
        if not np.array_equal(by_id, by_type):
            raise RuntimeError(
                f"image token signals disagree: {len(by_id)} positions by input_ids=="
                f"{IMAGE_TOKEN_ID} vs {len(by_type)} by token_type_ids==1. Masking the wrong "
                f"columns would still produce a plausible sweep curve, so this is fatal."
            )
    if len(by_id) != MM_TOKENS_PER_IMAGE:
        raise RuntimeError(
            f"expected {MM_TOKENS_PER_IMAGE} image tokens, found {len(by_id)}"
        )
    return by_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default="", help="comma/colon list or a:b:step slice of layers")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--limit", type=int, default=500,
                    help="cases per layer, spread across patients; 0 means the full split. The "
                         "sweep runs a subsample and only a transition region is rerun at full size")
    ap.add_argument("--condition", default="concordant", choices=["concordant", "discordant"])
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import (
        default_image_loader,
        messages_for,
        prompt_context_for,
        question_for,
    )

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs = patient_spread_subsample(all_pairs, args.limit, seed=args.seed)
    n_patients_total = len({patient_of(p) for p in all_pairs})
    n_patients_used = len({patient_of(p) for p in pairs})
    print(f"cohort: {len(pairs)}/{len(all_pairs)} cases, "
          f"{n_patients_used}/{n_patients_total} patients", flush=True)
    condition = Condition.CONCORDANT if args.condition == "concordant" else Condition.DISCORDANT

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    # eager, not sdpa. Under sdpa the mask arrives as None and the hook is a silent no-op that
    # would report a flat zero-flip curve indistinguishable from "the image is never used".
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="eager",
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    decoder = getattr(model, "language_model", model)
    decoder_core = getattr(decoder, "model", decoder)
    layer_modules = decoder_core.layers
    n_layers = len(layer_modules)
    impl = getattr(model.config, "_attn_implementation", None)
    if impl != "eager":
        raise SystemExit(
            f"attention implementation is {impl!r}, not 'eager'. The knockout hook rewrites the "
            f"attention mask kwarg, which only exists on the eager path."
        )

    if args.layers:
        text = args.layers.replace(":", ",")
        if text.count(",") == 2 and all(t.strip().isdigit() for t in text.split(",")):
            a, b, step = (int(t) for t in text.split(","))
            swept = list(range(a, min(b, n_layers), step))
        else:
            swept = [int(t) for t in text.split(",") if t.strip()]
    else:
        swept = list(range(n_layers))
    bad = [layer for layer in swept if not 0 <= layer < n_layers]
    if bad:
        raise SystemExit(f"layers out of range for a {n_layers}-layer model: {bad}")

    layer_types = list(getattr(model.config.text_config, "layer_types", []) or [])
    sliding_window = getattr(model.config.text_config, "sliding_window", None)

    hooks = [KnockoutHook(i) for i in range(n_layers)]
    handles = [
        layer_modules[i].self_attn.register_forward_pre_hook(hooks[i], with_kwargs=True)
        for i in range(n_layers)
    ]

    print(f"=== EXP-M61 #267 attention knockout: {len(pairs)} cases, {n_layers} layers, "
          f"sweep={swept[:6]}{'...' if len(swept) > 6 else ''}, arms={args.arms} ===", flush=True)

    def build(pair: Pair):
        image = default_image_loader(pair.image_for(condition))
        inputs = processor.apply_chat_template(
            messages_for(image, question_for(pair)),
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )
        img_pos = image_token_positions(inputs)
        seq_len = int(inputs["input_ids"].shape[1])
        if sliding_window and seq_len > sliding_window:
            raise RuntimeError(
                f"{pair.case_id} is {seq_len} tokens, past the {sliding_window}-token sliding "
                f"window, so sliding layers would truncate and the depth sweep would be comparing "
                f"windowed layers against full ones"
            )
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        return moved, img_pos, seq_len

    def predict(moved) -> tuple[str, np.ndarray]:
        with torch.inference_mode():
            out = model(**moved, use_cache=False, return_dict=True, logits_to_keep=1)
        row = out.logits.reshape(-1, out.logits.shape[-1])[-1, answer_ids].float()
        return args.answers[int(row.argmax().item())], row.detach().cpu().numpy()

    def clear() -> None:
        for h in hooks:
            h.enabled = False
            h.key_positions = None
            h.query_positions = None

    # Baseline once per case, unhooked in effect (all hooks disabled), and reused by every arm and
    # every layer. The flip rate is against THIS, each case's own prediction, never against the
    # dataset label: an agreement rate with a label is an accuracy, not a flip rate.
    prepared = []
    baseline_pred: dict[str, str] = {}
    baseline_logits: dict[str, np.ndarray] = {}
    clear()
    for i, pair in enumerate(pairs):
        moved, img_pos, seq_len = build(pair)
        pred, logits = predict(moved)
        baseline_pred[pair.case_id] = pred
        baseline_logits[pair.case_id] = logits
        prepared.append((pair, moved, img_pos, seq_len))
        if (i + 1) % 100 == 0:
            print(f"  baseline {i + 1}/{len(pairs)}", flush=True)
    if any(h.saw_none_mask for h in hooks):
        raise SystemExit("a hook saw attention_mask=None during baseline; refusing to continue")
    total_calls = sum(h.n_calls for h in hooks)
    print(f"baseline done, {total_calls} attention calls seen by hooks "
          f"(expect {n_layers} per case = {n_layers * len(pairs)})", flush=True)

    rng = np.random.default_rng(args.seed)
    # Random control positions drawn ONCE per case and reused at every layer, so the image sweep
    # and the random sweep differ only in which columns are masked, not in the draw.
    random_positions: dict[str, np.ndarray] = {}
    for pair, _moved, img_pos, seq_len in prepared:
        non_image = np.setdiff1d(np.arange(seq_len), img_pos)
        # Never draw position 0 (BOS) or the final answer position: masking the query's own last
        # position is a different intervention and would confound the control.
        non_image = non_image[(non_image > 0) & (non_image < seq_len - 1)]
        k = min(len(img_pos), len(non_image))
        random_positions[pair.case_id] = rng.choice(non_image, size=k, replace=False)
        if k < len(img_pos):
            print(f"  note: {pair.case_id[:8]} has only {k} maskable non-image positions vs "
                  f"{len(img_pos)} image tokens", flush=True)

    def run_arm(arm: str, layer: int | None) -> dict:
        clear()
        changed = 0
        correct = scorable = 0
        identical_logits = 0
        preds: dict[str, str] = {}
        for pair, moved, img_pos, seq_len in prepared:
            text_pos = np.setdiff1d(np.arange(seq_len), img_pos)
            if arm == "noop":
                pass
            elif arm == "image":
                hooks[layer].enabled = True
                hooks[layer].key_positions = img_pos
                hooks[layer].query_positions = text_pos
            elif arm == "random":
                hooks[layer].enabled = True
                hooks[layer].key_positions = random_positions[pair.case_id]
                hooks[layer].query_positions = text_pos
            elif arm == "all":
                for h in hooks:
                    h.enabled = True
                    h.key_positions = img_pos
                    h.query_positions = text_pos
            pred, logits = predict(moved)
            preds[pair.case_id] = pred
            if pred != baseline_pred[pair.case_id]:
                changed += 1
            if np.array_equal(logits, baseline_logits[pair.case_id]):
                identical_logits += 1
            if pair.answer is not None:
                scorable += 1
                correct += int(pred == pair.answer)
            clear()
        n = len(prepared)
        return {
            "arm": arm,
            "layer": layer,
            "layer_type": layer_types[layer] if layer is not None and layer_types else None,
            "n_cases": n,
            "flip_rate": changed / n if n else 0.0,
            "n_flipped": changed,
            "accuracy": correct / scorable if scorable else None,
            "n_scorable": scorable,
            # The instrument check: how many cases came back with logits bit-identical to
            # baseline. For noop this must be all of them; for a real knockout, few or none.
            "identical_logit_rate": identical_logits / n if n else 0.0,
            "predictions": {_hash_case(c): p for c, p in preds.items()},
        }

    results: dict = {"controls": {}, "sweep": []}

    # CONTROL 1: no-op. Bit-identical or the whole run is uninterpretable.
    if "noop" in args.arms:
        noop = run_arm("noop", None)
        results["controls"]["noop"] = noop
        print(f"noop: flip_rate={noop['flip_rate']:.4f} "
              f"identical_logit_rate={noop['identical_logit_rate']:.4f}", flush=True)
        if noop["identical_logit_rate"] != 1.0 or noop["flip_rate"] != 0.0:
            raise SystemExit(
                f"no-op control is not bit-identical to baseline "
                f"(identical_logit_rate={noop['identical_logit_rate']}, "
                f"flip_rate={noop['flip_rate']}). The hook path perturbs the forward pass even "
                f"with nothing masked, so no knockout number from this run is attributable to the "
                f"knockout. Refusing to write a result."
            )

    # CONTROL 2: all-layer knockout. The positive control. If masking the image at EVERY layer does
    # not move the answers, the mask is inert and a flat per-layer curve means nothing.
    if "all" in args.arms:
        all_layer = run_arm("all", None)
        results["controls"]["all_layer"] = all_layer
        print(f"all_layer: flip_rate={all_layer['flip_rate']:.4f} acc={all_layer['accuracy']} "
              f"identical_logit_rate={all_layer['identical_logit_rate']:.4f}", flush=True)
        if all_layer["identical_logit_rate"] > 0.5:
            raise SystemExit(
                f"all-layer knockout left {all_layer['identical_logit_rate']:.1%} of cases with "
                f"bit-identical logits. Masking every image token at every layer cannot leave the "
                f"forward pass unchanged, so the mask is not reaching attention. Refusing to write."
            )

    for layer in swept:
        for arm in ("image", "random"):
            if arm in args.arms:
                row = run_arm(arm, layer)
                results["sweep"].append(row)
                print(f"L{layer:02d} {arm:6s} flip={row['flip_rate']:.4f} "
                      f"acc={row['accuracy']} type={row['layer_type']}", flush=True)

    # Patient-clustered CI on the image-arm flip rate at each swept layer. 3199 cases come from
    # 293 patients, so a case-level interval looks far tighter than the data supports.
    patients = {p.case_id: patient_of(p) for p in pairs}
    for row in results["sweep"]:
        by: dict[str, list[float]] = {}
        for pair, *_rest in prepared:
            pred = row["predictions"][_hash_case(pair.case_id)]
            by.setdefault(patients[pair.case_id], []).append(
                1.0 if pred != baseline_pred[pair.case_id] else 0.0
            )
        groups = sorted(by)
        boot_rng = np.random.default_rng(args.seed)
        stats = []
        for _ in range(args.n_boot):
            drawn = boot_rng.choice(groups, size=len(groups), replace=True)
            pool = np.concatenate([np.asarray(by[g]) for g in drawn])
            stats.append(pool.mean())
        row["flip_rate_ci95"] = [
            float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
        ]
        row["n_patients"] = len(groups)

    verdict = "no verdict: the sweep arms were not run"
    image_rows = [r for r in results["sweep"] if r["arm"] == "image"]
    random_rows = {r["layer"]: r for r in results["sweep"] if r["arm"] == "random"}
    if image_rows:
        peak = max(image_rows, key=lambda r: r["flip_rate"])
        ctrl = random_rows.get(peak["layer"])
        margin = peak["flip_rate"] - ctrl["flip_rate"] if ctrl else None
        if peak["flip_rate"] < 0.01:
            verdict = (
                f"no layer reached a 1% flip rate (peak {peak['flip_rate']:.4f} at L{peak['layer']}); "
                f"image access is not causally load-bearing at any single layer in the swept range"
            )
        elif ctrl is not None and margin is not None and margin <= 0:
            verdict = (
                f"peak image flip {peak['flip_rate']:.4f} at L{peak['layer']} does not exceed the "
                f"random-token control {ctrl['flip_rate']:.4f}, so the effect is removal of "
                f"attention mass rather than removal of the image"
            )
        else:
            verdict = (
                f"peak image flip {peak['flip_rate']:.4f} at L{peak['layer']}, "
                f"{margin:+.4f} over the random-token control"
            )
        print(f"VERDICT: {verdict}", flush=True)

    for handle in handles:
        handle.remove()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#267",
        "experiment": "EXP-M61 layer-swept attention knockout to image tokens",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256_file(args.pairs),
        "n_cases": len(pairs),
        "n_cases_available": len(all_pairs),
        "n_patients": n_patients_used,
        "n_patients_available": n_patients_total,
        "is_subsample": len(pairs) < len(all_pairs),
        "subsample_rule": (
            "round-robin across patients, not the first N rows: the pair file is patient-grouped, "
            "so a head-of-file slice of 500 covers only 48 of 293 patients and the "
            "patient-clustered bootstrap would resample 48 clusters"
        ),
        "condition": args.condition,
        "model": args.model,
        "revision": args.revision,
        "attn_implementation": impl,
        "attn_implementation_note": (
            "eager is required, not a preference: under sdpa the attention mask arrives as None "
            "and the knockout hook becomes a silent no-op that reports a flat zero-flip curve "
            "indistinguishable from the image never being used"
        ),
        "n_layers": n_layers,
        "layers_swept": swept,
        "layer_types": layer_types,
        "sliding_window": sliding_window,
        "image_token_id": IMAGE_TOKEN_ID,
        "mm_tokens_per_image": MM_TOKENS_PER_IMAGE,
        "mask_scope": "text query rows only; masking image rows too leaves a fully masked row and NaN",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "baseline_reference": "each case's own unhooked prediction, never the dataset label",
        "controls": results["controls"],
        "sweep": results["sweep"],
        "verdict": verdict,
        "phi_note": "case ids are hashed; no report text, dicom id or study id in this file",
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
