#!/usr/bin/env python3
"""EXP-M66 #272: graded image-corruption dose-response on MIMIC.

The blank-image ablation is binary: real image or gray sentinel. It found the answer barely
moves, which is consistent with two very different stories. Either the image contributes nothing,
or it contributes a little and one all-or-nothing perturbation cannot resolve the difference. A
graded dose separates them, and a monotone trend is much harder to explain away than a single
ablation point.

Fifteen levels across three corruption families plus the two anchors:

* ``native``     level 0, the uncorrupted anchor.
* ``blur``       Gaussian blur, sigma 1/2/4/8/16 px.
* ``noise``      additive Gaussian noise at SNR 20/10/5/2/1 dB.
* ``occlusion``  centred patch covering 10/25/50/75% of area.
* ``sentinel``   the gray blank image, which must reproduce the #228 rate on this cohort.

Corruption happens on an in-memory copy. MIMIC images are read in place from the shared
read-only tree under the PhysioNet DUA and a modified image is never written to disk.

A KNOWN CONFOUND IN THE NOISE ARM, measured rather than assumed. Additive Gaussian noise on a
uint8 image has to clip at 0, and a chest radiograph is mostly dark, so the clipping is asymmetric
and heavy noise also BRIGHTENS the image. On a synthetic dark test image the level means ran 50.0
(native) to 72.6 (SNR 1 dB). A response to the noise family therefore cannot be attributed to
noise alone. That is why the realized pixel mean/std of every level is recorded in the output, and
why the occlusion family is the arm to read for a brightness-free dose: it substitutes a fixed
mid-gray patch and does not rescale anything outside it. Blur preserves the mean exactly (verified
50.00 at every sigma) and is the second clean family.

THE SENTINEL TRAP. Commitment layers here go through ``partition_commitment``, never a raw
median over ``commitment_layer``. ``commitment_layer`` returns integer 0 for a never-diverged
case; being a finite int it survives both ``is not None`` and ``np.isfinite``. Never-diverged
cases are image-ignoring by construction, so the sentinels concentrate entirely in the ignoring
arm and manufacture exactly the direction a commitment test asks about. Excluding them once moved
a one-sided p from 0.001167 to 0.050561 while leaving every median at 59.0, so a median-identity
check does NOT clear a p-value claim. The never-diverged rate is 79.52% (logit lens), the
majority of cases, and the same trap has already been reintroduced in new code once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from modalens.eval import spearman_trend
from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    blank_image_for,
    default_image_loader,
)
from modalens.schema import Pair
from modalens.trajectory import analyze_case, partition_commitment

# Ordered so the severity index IS the dose. Level 0 is the anchor of every family and the
# sentinel is the terminal level: a family's trend test runs over its own ordered subset.
LEVELS: list[dict] = [
    {"name": "native", "family": "anchor", "severity": 0, "kind": "native"},
    {"name": "blur_s1", "family": "blur", "severity": 1, "kind": "blur", "sigma": 1.0},
    {"name": "blur_s2", "family": "blur", "severity": 2, "kind": "blur", "sigma": 2.0},
    {"name": "blur_s4", "family": "blur", "severity": 3, "kind": "blur", "sigma": 4.0},
    {"name": "blur_s8", "family": "blur", "severity": 4, "kind": "blur", "sigma": 8.0},
    {"name": "blur_s16", "family": "blur", "severity": 5, "kind": "blur", "sigma": 16.0},
    {"name": "noise_snr20", "family": "noise", "severity": 1, "kind": "noise", "snr_db": 20.0},
    {"name": "noise_snr10", "family": "noise", "severity": 2, "kind": "noise", "snr_db": 10.0},
    {"name": "noise_snr5", "family": "noise", "severity": 3, "kind": "noise", "snr_db": 5.0},
    {"name": "noise_snr2", "family": "noise", "severity": 4, "kind": "noise", "snr_db": 2.0},
    {"name": "noise_snr1", "family": "noise", "severity": 5, "kind": "noise", "snr_db": 1.0},
    {"name": "occl_10", "family": "occlusion", "severity": 1, "kind": "occlusion", "area": 0.10},
    {"name": "occl_25", "family": "occlusion", "severity": 2, "kind": "occlusion", "area": 0.25},
    {"name": "occl_50", "family": "occlusion", "severity": 3, "kind": "occlusion", "area": 0.50},
    {"name": "occl_75", "family": "occlusion", "severity": 4, "kind": "occlusion", "area": 0.75},
    {"name": "sentinel", "family": "anchor", "severity": 6, "kind": "sentinel"},
]

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def subject_of(pair: Pair) -> str:
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corrupt(image, level: dict, rng: np.random.Generator):
    """Apply one corruption level to an in-memory COPY. Never writes to disk."""
    from PIL import Image, ImageFilter

    kind = level["kind"]
    if kind == "native":
        return image
    if kind == "sentinel":
        return blank_image_for(image)
    if kind == "blur":
        # Pillow's GaussianBlur radius is the standard deviation, so sigma maps directly.
        return image.filter(ImageFilter.GaussianBlur(radius=level["sigma"]))
    if kind == "noise":
        arr = np.asarray(image, dtype=np.float32)
        # SNR in dB relative to the image's own signal power, so the same nominal SNR means the
        # same relative corruption on a dark and a bright radiograph. A fixed absolute sigma
        # would silently be a much harsher corruption on low-contrast images.
        signal_power = float((arr ** 2).mean())
        noise_power = signal_power / (10.0 ** (level["snr_db"] / 10.0))
        noisy = arr + rng.normal(0.0, np.sqrt(noise_power), size=arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), mode="RGB")
    if kind == "occlusion":
        arr = np.array(image, dtype=np.uint8).copy()
        h, w = arr.shape[:2]
        # Centred square covering the requested FRACTION OF AREA, so side = sqrt(area).
        side_h = int(round(h * np.sqrt(level["area"])))
        side_w = int(round(w * np.sqrt(level["area"])))
        top, left = (h - side_h) // 2, (w - side_w) // 2
        arr[top:top + side_h, left:left + side_w, :] = 127
        return Image.fromarray(arr, mode="RGB")
    raise ValueError(f"unknown corruption kind {kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--level", required=True,
                    choices=[lv["name"] for lv in LEVELS] + ["all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import answer_position_residuals  # noqa: PLC2701
    from modalens.render import (
        decoder_shape,
        logit_lens_rows,
        messages_for,
        prompt_context_for,
        question_for,
    )

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if args.limit:
        pairs = pairs[: args.limit]
    levels = LEVELS if args.level == "all" else [lv for lv in LEVELS if lv["name"] == args.level]

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    print(f"=== EXP-M66 #272 corruption dose-response: {len(pairs)} pairs, "
          f"levels={[lv['name'] for lv in levels]} ===", flush=True)

    def readout(pair: Pair, level: dict, rng: np.random.Generator,
                stats: list | None = None) -> np.ndarray:
        image = default_image_loader(pair.concordant_image_id)
        image = corrupt(image, level, rng)
        if stats is not None:
            # Realized pixel statistics on the REAL image, so the uint8 clipping confound in the
            # noise arm is a measured number in the output rather than a caveat in a docstring.
            arr = np.asarray(image, dtype=np.float32)
            stats.append((float(arr.mean()), float(arr.std())))
        inputs = processor.apply_chat_template(
            messages_for(image, question_for(pair)), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
        )
        if "pixel_values" not in inputs:
            raise ValueError("no pixel_values; a corruption level must still send an image")
        moved = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                moved[k] = v
            elif torch.is_floating_point(v):
                moved[k] = v.to(device=device, dtype=model.dtype)
            else:
                moved[k] = v.to(device=device)
        with torch.inference_mode():
            out = model(**moved, output_hidden_states=True, use_cache=False,
                        return_dict=True, logits_to_keep=1)
            residuals = answer_position_residuals(
                out.hidden_states, moved.get("attention_mask"), decoder_shape(model)
            )
            return logit_lens_rows(model, residuals, answer_ids, final_logits=out.logits)

    per_level = {}
    for level in levels:
        # Seeded per level so the noise arm is reproducible and independent across levels.
        rng = np.random.default_rng(args.seed + level["severity"] * 101)
        flips = changed = 0
        trajectories = []
        preds = []
        pixel_stats: list = []
        for i, pair in enumerate(pairs):
            native = readout(pair, LEVELS[0], rng) if level["kind"] != "native" else None
            corrupted = readout(pair, level, rng, stats=pixel_stats)
            pred = args.answers[int(np.argmax(corrupted[-1]))]
            preds.append(pred)
            if native is not None:
                base_pred = args.answers[int(np.argmax(native[-1]))]
                if pred != base_pred:
                    changed += 1
                # Divergence between the native and corrupted trajectories, so the commitment
                # statistic describes when the CORRUPTION stops mattering with depth.
                trajectories.append(
                    analyze_case(pair.case_id, native, corrupted, threshold=args.threshold)
                )
            if pair.answer is not None and pred != pair.answer:
                flips += 1
            if (i + 1) % 250 == 0:
                print(f"  {level['name']}: {i + 1}/{len(pairs)}", flush=True)

        scorable = [p for p in pairs if p.answer is not None]
        correct = sum(
            1 for p, pred in zip(pairs, preds) if p.answer is not None and pred == p.answer
        )
        row = {
            "level": level["name"],
            "family": level["family"],
            "severity": level["severity"],
            "params": {k: v for k, v in level.items() if k not in ("name", "family", "severity", "kind")},
            "n_cases": len(pairs),
            "accuracy": correct / len(scorable) if scorable else None,
            "n_scorable": len(scorable),
            "answer_change_rate_vs_native": changed / len(pairs) if level["kind"] != "native" else 0.0,
            "n_changed": changed,
            # Realized, not nominal. A shift in pixel_mean across the noise levels IS the uint8
            # clipping confound; the occlusion and blur families are the arms to read if it is
            # large, since blur preserves the mean exactly.
            "pixel_mean": float(np.mean([s[0] for s in pixel_stats])) if pixel_stats else None,
            "pixel_std": float(np.mean([s[1] for s in pixel_stats])) if pixel_stats else None,
        }
        if trajectories:
            part = partition_commitment(trajectories)
            row["commitment"] = {
                # median over the reconverged + still-apart populations ONLY. The never-diverged
                # rate is reported as a rate, on its own, and its layer-0 sentinels never enter
                # the median.
                "median_via_partition": part.median,
                "never_diverged_rate": part.never_diverged_rate,
                "n_never_diverged": len(part.never_diverged),
                "n_still_apart": len(part.still_apart),
                "n_reconverged": len(part.reconverged),
            }
        per_level[level["name"]] = row
        print(f"{level['name']:14s} acc={row['accuracy']} "
              f"change_vs_native={row['answer_change_rate_vs_native']:.4f} "
              f"{('never_div=' + format(row['commitment']['never_diverged_rate'], '.4f')) if 'commitment' in row else ''}",
              flush=True)

    trends = {}
    if len(per_level) > 2:
        for family in ("blur", "noise", "occlusion"):
            members = sorted(
                (r for r in per_level.values() if r["family"] == family),
                key=lambda r: r["severity"],
            )
            anchor = per_level.get("native")
            if anchor:
                members = [anchor] + members
            if len(members) < 3:
                continue
            sev = np.array([r["severity"] for r in members], dtype=float)
            resp = np.array([r["answer_change_rate_vs_native"] for r in members], dtype=float)
            # spearman_trend raises on a constant response (e.g. every level answered
            # identically) rather than silently returning NaN; that is a real "cannot test
            # this trend" state for this family, not an error in the driver, so it is caught
            # and recorded as None rather than crashing the whole summary (matches the
            # _safe_trend pattern in run_mimic_swap_severity_dose_response.py).
            try:
                trend = spearman_trend(sev, resp)
            except ValueError as e:
                print(f"trend {family:10s} not testable: {e}", flush=True)
                trends[family] = {"rho": None, "p_two_sided": None, "n_levels": len(members),
                                  "levels": [r["level"] for r in members],
                                  "response": resp.tolist(), "not_testable_reason": str(e)}
                continue
            trends[family] = {"rho": trend.rho, "p_two_sided": trend.p_two_sided,
                              "n_levels": len(members),
                              "levels": [r["level"] for r in members],
                              "response": resp.tolist()}
            print(f"trend {family:10s} rho={trend.rho:+.4f} p={trend.p_two_sided:.4g} "
                  f"over {len(members)} levels", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#272",
        "experiment": "EXP-M66 graded image-corruption dose-response",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256(args.pairs),
        "model": args.model,
        "revision": args.revision,
        "threshold": args.threshold,
        "seed": args.seed,
        "levels_preregistered": LEVELS,
        "per_level": per_level,
        "trends": trends,
        "commitment_note": (
            "every commitment statistic goes through partition_commitment; never-diverged "
            "layer-0 sentinels are reported as a rate and never pooled into a median"
        ),
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
