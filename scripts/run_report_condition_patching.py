#!/usr/bin/env python3
"""Cross-condition residual patching: report-absent state transplanted into the report-present run.

THE QUESTION. The attention-knockout arm asks where the report is READ. This arm asks the
complementary question: is there a depth at which the report-present run's residual stream CARRIES
the suppression, such that replacing it with the report-absent run's residual restores image
sensitivity. If a single layer's answer-position vector is enough, the suppression is localized
there. If no layer is enough, or if a semantically wrong donor moves the answer just as much, it is
not localized and this file says so.

DESIGN, one case at a time, on the SAME image:

  run A  report present   ``Report: R\\n\\nQuestion: Q``
  run B  report absent    ``Question: Q``

Both are run on BOTH image sides (concordant and substituted) as a batch of 2, because the two
sides share their text exactly and differ only in ``pixel_values``. At layer L the hook overwrites
run A's residual with run B's captured residual, side for side, and the patched forward pass
continues through every layer above L exactly as if the model had produced that activation itself
(swap-and-continue, the identical hook point and convention as
``scripts/run_activation_patching.py``'s ``_PatchResidualHook``, extended here to write several
positions at once and to read its source from a DIFFERENT-LENGTH prompt).

TWO POSITION VARIANTS. ``answer`` writes the final answer position only. ``suffix`` writes the
longest common TOKEN suffix of the two prompts, which is exactly the shared
``Question: ...<end_of_turn><start_of_turn>model`` tail: run A and run B have different lengths, so
"all text positions" is only well defined on the span the two prompts actually share, and it is
found by comparing token ids from the end rather than assumed.

TWO READOUTS, both reported:

* ``flip_to_absent``  on ELIGIBLE cases (the substituted side, where run A and run B disagree),
                      the fraction whose patched run A prediction becomes run B's prediction. With
                      a binary answer space and eligibility requiring disagreement, this is the same
                      quantity as "the patch changed the answer at all", so the intervention and its
                      control are measured on one identical scale.
* ``image_flip_rate`` the paper's own statistic: the flip rate BETWEEN the two images under
                      patching, to be read against the report-present baseline (about 1.4%) and the
                      report-absent baseline (about 10.3%), both measured in-run on this same
                      subsample.

CONTROL, mandatory. The same patch, at the same layer, at the same positions, sourced from a
DIFFERENT case's report-absent run: format matched (same prompt shape, same capture point) and
magnitude matched (a real residual of the same layer and norm scale), but semantically wrong. The
donor is drawn from a ring of recently processed cases and is required to belong to a DIFFERENT
patient, since the pairs file is patient-grouped and a same-patient donor carries a related report.
If the wrong donor moves the answer as much as the right one, there is no locus and the verdict
says so.

NOOP CONTROL. Source = the run's OWN captured residual at that layer, written through the same
hook. It must reproduce the unhooked forward pass within numerical tolerance, or the hook perturbs
the run by itself and no patched number here is attributable to the patch.

PHI: no report text, dicom id or study id is written. Case ids are hashed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_attention_knockout_sweep import patient_of  # noqa: E402
from run_frozen_protocol_stats import patient_cluster_bootstrap  # noqa: E402
from run_report_knockout_sweep import (  # noqa: E402
    _hash_case,
    _sha256_file,
    parse_layers,
    stratified_subsample,
)

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION  # noqa: E402
from modalens.schema import Condition, Pair  # noqa: E402

POSITION_VARIANTS = ("answer", "suffix")


class MultiPositionPatchHook:
    """Capture and/or overwrite a decoder layer's OUTPUT hidden state at several positions.

    Extends ``run_activation_patching._PatchResidualHook`` in the two ways this experiment needs
    and nothing else: it handles a LIST of positions rather than one, and the positions it reads
    from (``capture_positions``, in the shorter report-absent prompt) may differ from the positions
    it writes to (``write_positions``, in the longer report-present prompt), which single-position
    patching never had to express. The hook point is unchanged: the raw decoder layer output,
    PRE-final-norm, so a captured vector is a valid source for its own layer by construction. The
    noop control exists precisely because that guarantee is easy to lose.
    """

    def __init__(self, layer_index: int):
        self.layer_index = layer_index
        self.enabled = False
        self.capture = False
        self.capture_positions: list[int] | None = None
        self.write_positions: list[int] | None = None
        self.source = None  # (batch, n_positions, dim)
        self.captured = None  # (batch, n_positions, dim)

    def __call__(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.capture and self.capture_positions is not None:
            self.captured = hidden[:, self.capture_positions, :].detach().clone()
        if not self.enabled or self.source is None or self.write_positions is None:
            return output
        hidden[:, self.write_positions, :] = self.source.to(
            dtype=hidden.dtype, device=hidden.device
        )
        return output


def common_suffix_len(ids_a: np.ndarray, ids_b: np.ndarray) -> int:
    n = 0
    limit = min(len(ids_a), len(ids_b))
    while n < limit and int(ids_a[-1 - n]) == int(ids_b[-1 - n]):
        n += 1
    return n


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--positions", nargs="+", default=list(POSITION_VARIANTS),
                    choices=list(POSITION_VARIANTS))
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1,
                    help="shard the SUBSAMPLE by case (stride slicing, so each shard keeps the "
                         "round-robin's patient spread); layers are not sharded because both "
                         "capture passes are per case and every layer reuses them")
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--donor-ring", type=int, default=24)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--noop-cases", type=int, default=10)
    ap.add_argument("--noop-tolerance", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import TunedLensReadout, answer_token_ids_for
    from modalens.render import (
        default_image_loader,
        messages_for,
        prompt_context_for,
        question_for,
    )

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, strata = stratified_subsample(all_pairs, args.limit, args.seed, args.decisive_share)
    if args.n_shards > 1:
        pairs = pairs[args.shard :: args.n_shards]
    n_patients_total = len({patient_of(p) for p in all_pairs})
    n_patients_used = len({patient_of(p) for p in pairs})
    print(
        f"cohort: {len(pairs)}/{len(all_pairs)} cases, {n_patients_used}/{n_patients_total} "
        f"patients, strata={strata}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        device_map=args.device_map,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device
    if device.type != "cuda":
        raise SystemExit(
            f"model landed on {device}, not cuda; pass --device-map cuda rather than auto"
        )

    decoder = TunedLensReadout.unwrap_text_decoder(model)  # noqa: SLF001
    decoder_core = getattr(decoder, "model", decoder)
    layer_modules = decoder_core.layers
    n_layers = len(layer_modules)
    swept = parse_layers(args.layers, n_layers)
    bad = [layer for layer in swept if not 0 <= layer < n_layers]
    if bad:
        raise SystemExit(f"layers out of range for a {n_layers}-layer model: {bad}")

    hooks = [MultiPositionPatchHook(i) for i in range(n_layers)]
    handles = [layer_modules[i].register_forward_hook(hooks[i]) for i in range(n_layers)]

    def clear() -> None:
        for h in hooks:
            h.enabled = False
            h.capture = False
            h.capture_positions = None
            h.write_positions = None
            h.source = None
            h.captured = None

    def to_device(inputs):
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        return moved

    def load_images(pair: Pair):
        """Decode the case's two radiographs once, concurrently; both prompts reuse them.

        Same reason as ``run_report_knockout_sweep.load_images``: full-resolution MIMIC-CXR-JPG
        decoding dominates preparation, and this driver renders each case twice (report present and
        report absent) off the identical pair of images.
        """
        from concurrent.futures import ThreadPoolExecutor

        paths = [pair.image_for(c) for c in (Condition.CONCORDANT, Condition.DISCORDANT)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(default_image_loader, paths))

    def render(pair: Pair, drop_report: bool, images=None):
        text = f"Question: {pair.question}" if drop_report else question_for(pair)
        if images is None:
            images = load_images(pair)
        singles = []
        for image in images:
            singles.append(
                processor.apply_chat_template(
                    messages_for(image, text),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            )
        if not torch.equal(singles[0]["input_ids"], singles[1]["input_ids"]):
            return None
        if torch.equal(singles[0]["pixel_values"], singles[1]["pixel_values"]):
            return None
        batched = {}
        for key, value in singles[0].items():
            other = singles[1][key]
            batched[key] = torch.cat([value, other], dim=0) if torch.is_tensor(value) else value
        return batched

    def predict(inputs) -> tuple[list[str], np.ndarray]:
        with torch.inference_mode():
            out = model(**to_device(inputs), use_cache=False, return_dict=True, logits_to_keep=1)
        rows = out.logits[:, -1, :][:, answer_ids].float()
        return [args.answers[int(i)] for i in rows.argmax(dim=-1).tolist()], rows.cpu().numpy()

    def predict_and_capture(inputs, positions: list[int]):
        for h in hooks:
            h.capture = True
            h.capture_positions = positions
        preds, logits = predict(inputs)
        captured = [h.captured.detach().to("cpu") for h in hooks]
        for h in hooks:
            h.capture = False
            h.capture_positions = None
            h.captured = None
        return preds, logits, captured

    rng = np.random.default_rng(args.seed)
    records = []
    ring: list[dict] = []
    n_skipped = 0
    n_donor_same_patient = 0
    t0 = time.time()

    # Per-layer, per-position-variant tallies, filled case by case so no run keeps more than the
    # donor ring's worth of residuals resident.
    keys = [(layer, variant) for layer in swept for variant in args.positions]
    patched_pred: dict[tuple[int, str], list[list[str]]] = {k: [] for k in keys}
    control_pred: dict[tuple[int, str], list[list[str]]] = {k: [] for k in keys}
    noop_results: list[dict] = []
    noop_layers = sorted({swept[0], swept[len(swept) // 2], swept[-1]})

    for i, pair in enumerate(pairs):
        images = load_images(pair)
        present = render(pair, drop_report=False, images=images)
        absent = render(pair, drop_report=True, images=images)
        if present is None or absent is None:
            n_skipped += 1
            continue
        ids_p = present["input_ids"][0].numpy()
        ids_a = absent["input_ids"][0].numpy()
        len_p, len_a = int(ids_p.shape[0]), int(ids_a.shape[0])
        k_suffix = common_suffix_len(ids_p, ids_a)
        if k_suffix < 2:
            n_skipped += 1
            continue
        pos_map = {
            "answer": ([len_p - 1], [len_a - 1], 1),
            "suffix": (
                list(range(len_p - k_suffix, len_p)),
                list(range(len_a - k_suffix, len_a)),
                k_suffix,
            ),
        }

        clear()
        # One capture pass per prompt per position-variant set: capture at the widest variant
        # requested and slice narrower ones out of it, so the number of capture passes does not
        # grow with the number of variants.
        widest = "suffix" if "suffix" in args.positions else "answer"
        wp, wa, _ = pos_map[widest]
        preds_present, logits_present, resid_present = predict_and_capture(present, wp)
        preds_absent, _logits_absent, resid_absent = predict_and_capture(absent, wa)
        clear()

        record = {
            "pair": pair,
            "present": present,
            "pos_map": pos_map,
            "widest": widest,
            "preds_present": preds_present,
            "preds_absent": preds_absent,
            "eligible": preds_present[1] != preds_absent[1],
            "decisive": bool(
                pair.discordant_answer is not None and pair.discordant_answer != pair.answer
            ),
        }

        def slice_resid(resid, variant, side_positions_widest, wanted):
            """Take the wanted positions out of the widest capture, aligned from the END."""
            if variant == widest:
                return resid
            n = len(wanted)
            return [r[:, -n:, :] for r in resid]

        # NOOP CONTROL on the first few cases: source = this run's own captured residual.
        if i < args.noop_cases:
            for layer in noop_layers:
                clear()
                hooks[layer].enabled = True
                hooks[layer].write_positions = wp
                hooks[layer].source = resid_present[layer]
                _preds, logits_hooked = predict(present)
                clear()
                diff = float(np.abs(logits_hooked - logits_present).max())
                noop_results.append({"layer": layer, "case_index": i, "max_abs_logit_diff": diff})

        for variant in args.positions:
            write_pos, read_pos, npos = pos_map[variant]
            source_self = slice_resid(resid_absent, variant, wa, read_pos)
            donor = None
            if ring:
                candidates = [d for d in ring if d["patient"] != patient_of(pair)]
                if not candidates:
                    candidates = ring
                    n_donor_same_patient += 1
                donor = candidates[int(rng.integers(0, len(candidates)))]
            for layer in swept:
                clear()
                hooks[layer].enabled = True
                hooks[layer].write_positions = write_pos
                hooks[layer].source = source_self[layer]
                preds_patched, _ = predict(present)
                clear()
                patched_pred[(layer, variant)].append(preds_patched)

                if donor is not None:
                    d_resid = donor["resid"][variant][layer]
                    n_use = min(d_resid.shape[1], npos)
                    clear()
                    hooks[layer].enabled = True
                    hooks[layer].write_positions = write_pos[-n_use:]
                    hooks[layer].source = d_resid[:, -n_use:, :]
                    preds_control, _ = predict(present)
                    clear()
                    control_pred[(layer, variant)].append(preds_control)
                else:
                    control_pred[(layer, variant)].append([None, None])

        ring.append(
            {
                "patient": patient_of(pair),
                "resid": {
                    variant: slice_resid(resid_absent, variant, wa, pos_map[variant][1])
                    for variant in args.positions
                },
            }
        )
        if len(ring) > args.donor_ring:
            ring.pop(0)
        record.pop("present")
        records.append(record)
        if (i + 1) % 10 == 0:
            done = len(records)
            rate = (time.time() - t0) / max(done, 1)
            print(
                f"  case {i + 1}/{len(pairs)} ({rate:.1f}s/case, "
                f"eta {rate * (len(pairs) - i - 1) / 60:.0f}m)",
                flush=True,
            )

    for handle in handles:
        handle.remove()
    if not records:
        raise SystemExit("no usable cases")

    if noop_results and max(r["max_abs_logit_diff"] for r in noop_results) > args.noop_tolerance:
        raise SystemExit(
            f"noop patch control exceeded tolerance {args.noop_tolerance}: {noop_results}. The "
            f"hook perturbs the forward pass even when the source is the run's own residual, so "
            f"no patched number here is attributable to the patch. Refusing to write."
        )
    print(
        f"noop control: max |logit diff| = "
        f"{max(r['max_abs_logit_diff'] for r in noop_results) if noop_results else float('nan'):.6f}",
        flush=True,
    )

    patients = np.asarray([patient_of(r["pair"]) for r in records], dtype=object)
    eligible = np.asarray([r["eligible"] for r in records], dtype=bool)

    def _mean(arr: np.ndarray) -> float | None:
        return float(arr.mean()) if arr.size else None

    def ci(values: np.ndarray, mask: np.ndarray | None = None):
        vals = values if mask is None else values[mask]
        pats = patients if mask is None else patients[mask]
        if vals.size == 0:
            return None, [float("nan"), float("nan")]
        return patient_cluster_bootstrap(_mean, pats, args.n_boot, args.seed, vals)

    def image_flips(preds: list[list[str]]) -> np.ndarray:
        return np.asarray([float(p[0] != p[1]) for p in preds])

    present_flip, present_ci = ci(image_flips([r["preds_present"] for r in records]))
    absent_flip, absent_ci = ci(image_flips([r["preds_absent"] for r in records]))
    print(
        f"BASELINE report_present image-flip={present_flip:.4f} {present_ci}\n"
        f"BASELINE report_absent  image-flip={absent_flip:.4f} {absent_ci}\n"
        f"eligible (present vs absent disagree on the substituted image): "
        f"{int(eligible.sum())}/{len(records)}",
        flush=True,
    )
    if not eligible.any():
        raise SystemExit("no eligible cases: report-present and report-absent never disagree")

    sweep = []
    # Per-case outcome bits, so the shards (which hold DISJOINT cases) can be pooled afterwards
    # with one patient-clustered bootstrap over the union rather than by averaging two intervals,
    # which is not a thing that can be done.
    per_case_bits: dict[str, dict[str, str]] = {}
    for layer in swept:
        for variant in args.positions:
            patched = patched_pred[(layer, variant)]
            control = control_pred[(layer, variant)]
            target = np.asarray(
                [
                    float(p[1] == r["preds_absent"][1])
                    for p, r in zip(patched, records, strict=True)
                ]
            )
            ctrl_ok = np.asarray([c[1] is not None for c in control], dtype=bool)
            ctrl_target = np.asarray(
                [
                    float(c[1] == r["preds_absent"][1]) if c[1] is not None else 0.0
                    for c, r in zip(control, records, strict=True)
                ]
            )
            mask = eligible
            ctrl_mask = eligible & ctrl_ok
            point, interval = ci(target, mask)
            cpoint, cinterval = ci(ctrl_target, ctrl_mask)
            iflip, iflip_ci = ci(image_flips(patched))
            cflip_list = [c for c in control if c[1] is not None]
            cflip, cflip_ci = (None, [float("nan"), float("nan")])
            if cflip_list:
                cflip, cflip_ci = ci(image_flips(control), ctrl_ok)
            sweep.append(
                {
                    "layer": layer,
                    "position_variant": variant,
                    "n_eligible": int(mask.sum()),
                    "flip_to_absent": point,
                    "flip_to_absent_ci95": interval,
                    "control_flip_to_absent": cpoint,
                    "control_flip_to_absent_ci95": cinterval,
                    "n_control_eligible": int(ctrl_mask.sum()),
                    "image_flip_rate_patched": iflip,
                    "image_flip_rate_patched_ci95": iflip_ci,
                    "image_flip_rate_control": cflip,
                    "image_flip_rate_control_ci95": cflip_ci,
                    "separates_from_control": bool(
                        interval[0] > cinterval[1] if cpoint is not None else False
                    ),
                }
            )
            per_case_bits[f"{layer}:{variant}"] = {
                "patched_to_absent": "".join(str(int(v)) for v in target),
                "control_to_absent": "".join(str(int(v)) for v in ctrl_target),
                "control_available": "".join(str(int(v)) for v in ctrl_ok),
                "image_flip_patched": "".join(str(int(v)) for v in image_flips(patched)),
                "image_flip_control": "".join(
                    str(int(c[0] != c[1])) if c[1] is not None else "0" for c in control
                ),
            }
            print(
                f"L{layer:02d} {variant:6s} flip_to_absent={point:.4f} {interval} "
                f"control={cpoint if cpoint is None else round(cpoint, 4)} {cinterval} "
                f"image_flip={iflip:.4f}",
                flush=True,
            )

    separating = [r for r in sweep if r["separates_from_control"]]
    if separating:
        best = max(separating, key=lambda r: r["flip_to_absent"])
        verdict = (
            f"cross-condition patching separates from the wrong-donor control at "
            f"{len(separating)} swept point(s); the largest is L{best['layer']} "
            f"({best['position_variant']}), flip_to_absent {best['flip_to_absent']:.4f} "
            f"{best['flip_to_absent_ci95']} against control "
            f"{best['control_flip_to_absent']:.4f} {best['control_flip_to_absent_ci95']}"
        )
    else:
        verdict = (
            "NO swept layer shows the true report-absent patch separating from a semantically "
            "wrong, format- and magnitude-matched donor patch. Whatever the patch does to the "
            "answer is not specific to the donor's content, so this arm localizes nothing."
        )
    print(f"VERDICT: {verdict}", flush=True)

    out = {
        "experiment": "cross-condition residual patching, report-absent into report-present",
        "question": "is the report's suppression of image sensitivity localized to one depth",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256_file(args.pairs),
        "n_cases": len(records),
        "n_cases_available": len(all_pairs),
        "n_skipped": n_skipped,
        "n_patients": n_patients_used,
        "n_patients_available": n_patients_total,
        "strata": strata,
        "model": args.model,
        "revision": args.revision,
        "device": str(device),
        "n_layers": n_layers,
        "layers_swept": swept,
        "position_variants": list(args.positions),
        "seed": args.seed,
        "n_boot": args.n_boot,
        "donor_ring": args.donor_ring,
        "n_donor_same_patient_fallbacks": n_donor_same_patient,
        "eligibility": (
            "report-present and report-absent disagree on the SUBSTITUTED image; a binary answer "
            "space makes 'the patch moved the answer' and 'the patch reached the report-absent "
            "answer' the same event on these cases"
        ),
        "n_eligible": int(eligible.sum()),
        "baselines": {
            "report_present_image_flip_rate": present_flip,
            "report_present_image_flip_rate_ci95": present_ci,
            "report_absent_image_flip_rate": absent_flip,
            "report_absent_image_flip_rate_ci95": absent_ci,
        },
        "noop_control": {
            "layers_checked": noop_layers,
            "results": noop_results,
            "tolerance": args.noop_tolerance,
        },
        "sweep": sweep,
        "separating_points": separating,
        "verdict": verdict,
        "case_ids_hashed": [_hash_case(r["pair"].case_id) for r in records],
        "patients_hashed": [_hash_case(p) for p in patients.tolist()],
        "eligible_bits": "".join(str(int(v)) for v in eligible),
        "image_flip_present_bits": "".join(
            str(int(r["preds_present"][0] != r["preds_present"][1])) for r in records
        ),
        "image_flip_absent_bits": "".join(
            str(int(r["preds_absent"][0] != r["preds_absent"][1])) for r in records
        ),
        "per_case_bits": per_case_bits,
        "phi_note": "case ids are hashed; no report text, dicom id or study id in this file",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
