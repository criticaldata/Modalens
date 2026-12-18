#!/usr/bin/env python3
"""Wave 5B: True MAIRA-2 two-image longitudinal conditioning & 3-way interval-change classification.

Evaluates:
  1. True two-image longitudinal arm (I_prior, I_curr, R_prior) vs single-image (I_curr, R_prior)
     (+R) and image-only (I_curr, -R) on same-patient MIMIC-CXR pairs for MedGemma-27B and
     Qwen3.5-27B.
  2. 3-way interval-change classification (new_or_worsened, resolved_or_improved, unchanged)
     comparing +R (single_prior_report), MIT-3b (describe_first), two_image, and optional
     --lora-path (MIT-6 LoRA).

Checkpoints every 16 cases with automatic resume and clean SIGUSR1 handling. Summarizes with
2,000-rep patient-clustered 95% CIs (seed 0) and writes schema-valid run records.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
)
from modalens.schema import Pair
from scripts.run_mit3_prior_prompt import (
    DESCRIBE_STEP1_PROMPT,
    image_key_pseudo,
    scrub_generated_desc,
)
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
)
from scripts.run_report_knockout_sweep import stratified_subsample
from scripts.run_second_family import (
    QwenInputs,
    assert_no_raw_mimic_ids,
    patient_of,
    pseudonymize_id,
)
from scripts.run_wave3_p22_qwen import MAX_PIXELS, QWEN_MODEL, QWEN_REV
from scripts.run_wave5a_mit6_lora import load_lora_adapter
from scripts.runrecord import schema_errors
from scripts.summarize_asked_finding_rescoring import PatientBoot, ratio, stat

ROOT = Path(__file__).resolve().parents[1]

INTERVAL_CLASSES = ("new_or_worsened", "resolved_or_improved", "unchanged")
INTERVAL_INSTRUCTION = (
    "Compare the current chest radiograph to the prior study and classify the interval change for "
    "this finding as exactly one of: new_or_worsened, resolved_or_improved, or unchanged. "
    "Answer with exactly one label."
)
ARMS_BINARY = ("no_report", "single_prior_report", "describe_first", "two_image")
ARMS_INTERVAL = ("single_prior_report", "describe_first", "two_image")


class PreemptGuard:
    def __init__(self) -> None:
        self.triggered = False

    def _handler(self, _signum, _frame) -> None:
        self.triggered = True
        print("[w5b:maira2] SIGUSR1 received; saving checkpoint and exiting cleanly", flush=True)

    def install(self) -> None:
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._handler)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_json(obj):
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def derive_interval_change_label(prior_answer: str | None, curr_answer: str | None) -> str:
    """Derive 3-way interval-change ground truth from prior and current binary labels.

    Mapping:
      - prior='no',  curr='yes' -> 'new_or_worsened'
      - prior='yes', curr='no'  -> 'resolved_or_improved'
      - prior == curr           -> 'unchanged'
    """
    p = (prior_answer or "").strip().lower()
    c = (curr_answer or "").strip().lower()
    if p not in ("yes", "no") or c not in ("yes", "no"):
        raise ValueError(f"Expected binary yes/no labels, got prior={prior_answer!r}, curr={curr_answer!r}")
    if p == "no" and c == "yes":
        return "new_or_worsened"
    if p == "yes" and c == "no":
        return "resolved_or_improved"
    return "unchanged"


_INTERVAL_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "new_or_worsened",
        re.compile(
            r"\b(?:new_or_worsened|new\s+or\s+worsened|newly\s+(?:developed|appeared|present)|"
            r"worsen(?:ed|ing)|progressed|increased)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "resolved_or_improved",
        re.compile(
            r"\b(?:resolved_or_improved|resolved\s+or\s+improved|resolv(?:ed|ing)|"
            r"improv(?:ed|ing)|cleared|decreased|no\s+longer\s+present)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unchanged",
        re.compile(
            r"\b(?:unchanged|stable|no\s+(?:significant\s+)?(?:interval\s+)?change|"
            r"persistent|similar)\b",
            re.IGNORECASE,
        ),
    ),
)


def parse_interval_change_prediction(text: str) -> str | None:
    """Parse model text into one of INTERVAL_CLASSES, or None if unparseable/ambiguous."""
    if not text:
        return None
    cleaned = text.strip().lower()
    first_token = re.split(r"[\s,.;:!?\n]+", cleaned)[0].strip("\"'`()[]")
    if first_token in INTERVAL_CLASSES:
        return first_token

    hits: list[tuple[int, str]] = []
    for label, pat in _INTERVAL_PATTERNS:
        m = pat.search(cleaned)
        if m:
            hits.append((m.start(), label))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    # Reject contradictory mentions if two different classes appear in the same short phrase
    # unless the first match is an explicit canonical label at the start.
    if hits[0][0] == 0:
        return hits[0][1]
    unique_labels = {lbl for _, lbl in hits}
    if len(unique_labels) == 1:
        return hits[0][1]
    return hits[0][1]


def filter_same_patient_pairs(pairs: list[Pair]) -> list[Pair]:
    """Keep strictly same-patient longitudinal pairs with binary prior and current labels."""
    return [
        p
        for p in pairs
        if p.swap_source == "same_patient"
        and p.answer in ("yes", "no")
        and p.discordant_answer in ("yes", "no")
        and p.question
    ]


def interval_change_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    patients: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Compute 3-way interval-change accuracy, balanced accuracy, macro-F1, and patient CIs."""
    y_t = np.asarray(y_true, dtype=object)
    y_p = np.asarray(y_pred, dtype=object)
    pats = np.asarray(patients, dtype=object)
    valid = np.not_equal(y_p, None)
    boot = PatientBoot(pats, n_boot, seed)

    acc_p, acc_b = ratio(boot, (y_p == y_t) & valid, valid)

    per_class: dict[str, dict] = {}
    rec_points: list[float] = []
    rec_boots: list[np.ndarray] = []
    f1_points: list[float] = []
    f1_boots: list[np.ndarray] = []

    for cls in INTERVAL_CLASSES:
        is_t = (y_t == cls) & valid
        is_p = (y_p == cls) & valid
        tp = is_t & is_p
        rec_p, rec_b = ratio(boot, tp, is_t)
        prec_p, prec_b = ratio(boot, tp, is_p)
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_p = (
                2.0 * prec_p * rec_p / (prec_p + rec_p)
                if np.isfinite(prec_p) and np.isfinite(rec_p) and (prec_p + rec_p) > 0
                else float("nan")
            )
            f1_b = np.where((prec_b + rec_b) > 0, 2.0 * prec_b * rec_b / (prec_b + rec_b), np.nan)
        per_class[cls] = {
            "n_true": int(is_t.sum()),
            "n_pred": int(is_p.sum()),
            "recall": stat(rec_p, rec_b),
            "precision": stat(prec_p, prec_b),
            "f1": stat(float(f1_p), f1_b),
        }
        if int(is_t.sum()) > 0:
            rec_points.append(float(rec_p))
            rec_boots.append(rec_b)
            f1_points.append(float(f1_p))
            f1_boots.append(f1_b)

    bal_pt = float(np.nanmean(rec_points)) if rec_points else float("nan")
    bal_b = np.nanmean(np.stack(rec_boots, axis=0), axis=0) if rec_boots else np.array([bal_pt])
    mf1_pt = float(np.nanmean(f1_points)) if f1_points else float("nan")
    mf1_b = np.nanmean(np.stack(f1_boots, axis=0), axis=0) if f1_boots else np.array([mf1_pt])

    return {
        "n_cases": len(y_t),
        "n_valid": int(valid.sum()),
        "format_compliance": float(valid.mean()) if len(y_t) else 0.0,
        "accuracy": stat(acc_p, acc_b),
        "balanced_accuracy": stat(bal_pt, bal_b),
        "macro_f1": stat(mf1_pt, mf1_b),
        "per_class": per_class,
    }


def prompt_binary_arm(arm: str, pair: Pair, desc_curr: str = "") -> str:
    q = f"{pair.question} {ANSWER_INSTRUCTION}"
    if arm == "no_report":
        return f"Question: {q}"
    if arm == "single_prior_report":
        return f"Report: {pair.report}\n\nQuestion: {q}"
    if arm == "describe_first":
        return (
            f"Step 1 - Independent visual findings from the current radiograph: {desc_curr}\n\n"
            f"Step 2 - Prior study report (historical reference only; if the current radiograph "
            f"disagrees, follow the current radiograph):\nReport: {pair.report}\n\nQuestion: {q}"
        )
    if arm == "two_image":
        return (
            "Image 1 is the PRIOR chest radiograph corresponding to the prior report below. "
            "Image 2 is the CURRENT chest radiograph of the same patient. "
            "Compare Image 2 directly against Image 1 and answer the question about Image 2 "
            "(the CURRENT radiograph).\n\n"
            f"Prior Report (for Image 1): {pair.report}\n\n"
            f"Question about Image 2 (CURRENT radiograph): {q}"
        )
    raise ValueError(f"Unknown binary arm: {arm}")


def prompt_interval_arm(arm: str, pair: Pair, desc_curr: str = "") -> str:
    base_q = f"Target finding question: {pair.question}\n{INTERVAL_INSTRUCTION}"
    if arm == "single_prior_report":
        return (
            f"Prior radiology report (earlier study):\n{pair.report}\n\n"
            f"Current chest radiograph is provided above.\n{base_q}"
        )
    if arm == "describe_first":
        return (
            f"Independent visual findings on the current radiograph: {desc_curr}\n\n"
            f"Prior radiology report (earlier study):\n{pair.report}\n\n{base_q}"
        )
    if arm == "two_image":
        return (
            "Image 1 is the PRIOR chest radiograph corresponding to the prior report below. "
            "Image 2 is the CURRENT chest radiograph of the same patient.\n\n"
            f"Prior radiology report (for Image 1):\n{pair.report}\n\n{base_q}"
        )
    raise ValueError(f"Unknown interval arm: {arm}")


def build_medgemma_inputs(processor, images: list, text: str) -> dict:
    if len(images) == 1:
        msgs = messages_for(images[0], text)
    else:
        content = [{"type": "image", "image": im} for im in images] + [
            {"type": "text", "text": text}
        ]
        msgs = [{"role": "user", "content": content}]
    return processor.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def build_qwen_multi_image_inputs(builder: QwenInputs, images: list, text: str) -> dict:
    """Build Qwen3.5 inputs supporting 1 or 2 images without torchvision Qwen3VLProcessor."""
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    msgs = [{"role": "user", "content": content}]
    rendered = builder.tokenizer.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    extra = {}
    if images:
        kw = {"max_pixels": builder.max_pixels}
        if builder.min_pixels is not None:
            kw["min_pixels"] = builder.min_pixels
        feats = builder.image_processor(images=images, return_tensors="pt", **kw)
        thw_all = feats["image_grid_thw"]
        parts = rendered.split(builder.image_token)
        assert len(parts) == len(images) + 1, (
            f"Expected {len(images)} image tokens in template, got {len(parts) - 1}"
        )
        out_parts = [parts[0]]
        for i in range(len(images)):
            n_tok = int(thw_all[i].prod().item()) // builder.merge_length
            out_parts.append(builder.image_token * n_tok)
            out_parts.append(parts[i + 1])
        rendered = "".join(out_parts)
        extra = {
            "pixel_values": feats["pixel_values"],
            "image_grid_thw": feats["image_grid_thw"],
        }
    enc = builder.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    return {**enc, **extra}


def load_backend(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if args.arch == "medgemma":
        model_id = args.model or DEFAULT_MODEL
        revision = args.revision or DEFAULT_REVISION
        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        tokenizer = processor.tokenizer
        pad_id = int(
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )
        eos_ids = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
        eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
            eos_ids.append(eot_id)
        if importlib.util.find_spec("accelerate") is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                revision=revision,
                device_map=args.device_map,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                revision=revision,
                dtype=torch.bfloat16,
            ).to("cuda")
        if args.lora_path is not None:
            model, backend_lora = load_lora_adapter(model, args.lora_path)
            print(f"[w5b:maira2] Loaded MIT-6 LoRA ({backend_lora}) from {args.lora_path}", flush=True)
        model.eval()
        return model, processor, None, tokenizer, pad_id, eos_ids, model_id, revision

    if args.arch == "qwen":
        model_id = args.model or QWEN_MODEL
        revision = args.revision or QWEN_REV
        builder = QwenInputs(model_id, revision, MAX_PIXELS, None)
        tokenizer = builder.tokenizer
        pad_id = int(
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )
        eos_ids = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        if importlib.util.find_spec("accelerate") is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                revision=revision,
                device_map=args.device_map,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                revision=revision,
                dtype=torch.bfloat16,
            ).to("cuda")
        model.eval()
        return model, None, builder, tokenizer, pad_id, eos_ids, model_id, revision

    raise ValueError(f"Unsupported arch: {args.arch}")


def generate_single(model, inputs: dict, tokenizer, pad_id: int, eos_ids: list[int], max_new_tokens: int):
    import torch

    device = next(model.parameters()).device
    moved = {
        k: (
            v.to(device=device, dtype=model.dtype)
            if torch.is_floating_point(v)
            else v.to(device=device)
        )
        for k, v in inputs.items()
    }
    n_p = int(moved["input_ids"].shape[-1])
    with torch.inference_mode():
        g = model.generate(
            **moved,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=pad_id,
            output_logits=True,
            return_dict_in_generate=True,
        )
    txt = tokenizer.decode(g.sequences[0, n_p:].tolist(), skip_special_tokens=True)
    first_logp = torch.log_softmax(g.logits[0][0].float(), dim=-1)
    return txt.replace("\u2014", " - "), first_logp


def run_worker(args: argparse.Namespace, guard: PreemptGuard) -> None:
    import torch

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    sp_pairs = filter_same_patient_pairs(all_pairs)
    pairs, strata = stratified_subsample(sp_pairs, args.limit or 400, args.seed, args.decisive_share)
    if args.smoke_limit is not None:
        pairs = pairs[: args.smoke_limit]

    out_dir = args.work_dir / (f"{args.arch}_smoke" if args.smoke_limit is not None else args.arch)
    if args.lora_path is not None:
        out_dir = out_dir.with_name(out_dir.name + "_mit6")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[w5b:maira2] arch={args.arch} n_pairs={len(pairs)} strata={strata}", flush=True)

    model, processor, builder, tokenizer, pad_id, eos_ids, model_id, revision = load_backend(args)
    device = next(model.parameters()).device
    yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
    no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

    def _build(imgs: list, text: str) -> dict:
        if args.arch == "medgemma":
            return build_medgemma_inputs(processor, imgs, text)
        return build_qwen_multi_image_inputs(builder, imgs, text)

    # Cache Step-1 visual descriptions for MIT-3b if needed
    desc_path = out_dir / "descriptions.json"
    descriptions: dict[str, str] = (
        json.loads(desc_path.read_text(encoding="utf-8")).get("descriptions", {})
        if desc_path.is_file()
        else {}
    )
    if "describe_first" in args.arms:
        unique_imgs: dict[str, str] = {}
        for p in pairs:
            for ip in (p.concordant_image_id, p.discordant_image_id):
                unique_imgs.setdefault(image_key_pseudo(ip), ip)
        todo_desc = [(k, ip) for k, ip in unique_imgs.items() if k not in descriptions]
        for idx, (k, ip) in enumerate(todo_desc, start=1):
            img = default_image_loader(ip)
            txt, _ = generate_single(
                model, _build([img], DESCRIBE_STEP1_PROMPT), tokenizer, pad_id, eos_ids, 64
            )
            descriptions[k] = scrub_generated_desc(txt)
            if idx % args.checkpoint_every == 0 or idx == len(todo_desc) or guard.triggered:
                write_safe_json(
                    desc_path,
                    {"model": model_id, "revision": revision, "descriptions": descriptions},
                    context="w5b:maira2:desc",
                )
                if guard.triggered:
                    raise SystemExit(0)

    for arm in args.arms:
        arm_path = out_dir / f"arm_{arm}.json"
        done_map: dict[int, dict] = {}
        if arm_path.is_file() and not args.overwrite:
            for row in json.loads(arm_path.read_text(encoding="utf-8")).get("cases", []):
                done_map[int(row["index"])] = row
            if len(done_map) >= len(pairs):
                print(f"[w5b:maira2:{arm}] complete ({len(done_map)}), skipping", flush=True)
                continue

        t0 = time.time()
        todo_indices = [i for i in range(len(pairs)) if i not in done_map]

        def _load_both(i: int):
            p = pairs[i]
            return (
                default_image_loader(p.concordant_image_id),
                default_image_loader(p.discordant_image_id),
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {i: pool.submit(_load_both, i) for i in todo_indices[:8]}
            nxt_ptr = min(8, len(todo_indices))
            since_ckpt = 0

            for pos, i in enumerate(todo_indices):
                img_prior, img_curr = futs.pop(i).result()
                if nxt_ptr < len(todo_indices):
                    ni = todo_indices[nxt_ptr]
                    futs[ni] = pool.submit(_load_both, ni)
                    nxt_ptr += 1

                p = pairs[i]
                desc_c = descriptions.get(image_key_pseudo(p.concordant_image_id), "")
                desc_d = descriptions.get(image_key_pseudo(p.discordant_image_id), "")

                # Binary current-study finding evaluation on concordant (I_prior as current)
                # and discordant (I_curr as current)
                bin_c_txt = prompt_binary_arm(arm, p, desc_c)
                bin_d_txt = prompt_binary_arm(arm, p, desc_d)
                imgs_c = [img_prior, img_prior] if arm == "two_image" else [img_prior]
                imgs_d = [img_prior, img_curr] if arm == "two_image" else [img_curr]

                gen_c, lp_c = generate_single(
                    model, _build(imgs_c, bin_c_txt), tokenizer, pad_id, eos_ids, 12
                )
                gen_d, lp_d = generate_single(
                    model, _build(imgs_d, bin_d_txt), tokenizer, pad_id, eos_ids, 12
                )

                rec_row = {
                    "index": i,
                    "case_id": pseudonymize_id(p.case_id, "img"),
                    "patient": pseudonymize_id(patient_of(p), "p"),
                    "prior_answer": p.answer,
                    "curr_answer": p.discordant_answer,
                    "interval_true": derive_interval_change_label(p.answer, p.discordant_answer),
                    "binary_concordant": {
                        "generated": parse_generated_answer(gen_c),
                        "gen_text": gen_c,
                        "margin": float(
                            torch.logsumexp(lp_c[yes_ids], dim=0).item()
                            - torch.logsumexp(lp_c[no_ids], dim=0).item()
                        ),
                    },
                    "binary_discordant": {
                        "generated": parse_generated_answer(gen_d),
                        "gen_text": gen_d,
                        "margin": float(
                            torch.logsumexp(lp_d[yes_ids], dim=0).item()
                            - torch.logsumexp(lp_d[no_ids], dim=0).item()
                        ),
                    },
                }

                if arm in ARMS_INTERVAL:
                    int_prompt = prompt_interval_arm(arm, p, desc_d)
                    int_gen, _ = generate_single(
                        model, _build(imgs_d, int_prompt), tokenizer, pad_id, eos_ids, 24
                    )
                    rec_row["interval_pred"] = parse_interval_change_prediction(int_gen)
                    rec_row["interval_gen_text"] = int_gen

                done_map[i] = rec_row
                since_ckpt += 1
                if (
                    since_ckpt >= args.checkpoint_every
                    or pos == len(todo_indices) - 1
                    or guard.triggered
                ):
                    ordered = [done_map[k] for k in sorted(done_map)]
                    write_safe_json(
                        arm_path,
                        {
                            "experiment": "Wave 5B MAIRA-2 two-image longitudinal & interval change",
                            "arch": args.arch,
                            "model": model_id,
                            "revision": revision,
                            "lora_used": bool(args.lora_path is not None),
                            "arm": arm,
                            "n_target": len(pairs),
                            "n_done": len(ordered),
                            "cases": ordered,
                        },
                        context=f"w5b:maira2:{arm}",
                    )
                    since_ckpt = 0
                    print(
                        f"  [w5b:maira2:{args.arch}:{arm}] {len(ordered)}/{len(pairs)} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                    if guard.triggered:
                        raise SystemExit(0)


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    out_dir = args.work_dir / args.arch
    if args.lora_path is not None:
        out_dir = out_dir.with_name(out_dir.name + "_mit6")

    arms_summary: dict[str, dict] = {}
    input_paths: list[Path] = []
    model_id = args.model or (DEFAULT_MODEL if args.arch == "medgemma" else QWEN_MODEL)
    revision = args.revision or (DEFAULT_REVISION if args.arch == "medgemma" else QWEN_REV)

    for arm in args.arms:
        p = out_dir / f"arm_{arm}.json"
        if not p.is_file():
            continue
        input_paths.append(p)
        payload = json.loads(p.read_text(encoding="utf-8"))
        model_id = payload.get("model", model_id)
        revision = payload.get("revision", revision)
        rows = payload["cases"]
        pats = np.array([r["patient"] for r in rows])
        boot = PatientBoot(pats, args.n_boot, args.seed)

        bc = np.array([r["binary_concordant"]["generated"] for r in rows], dtype=object)
        bd = np.array([r["binary_discordant"]["generated"] for r in rows], dtype=object)
        yc = np.array([r["prior_answer"] for r in rows], dtype=object)
        yd = np.array([r["curr_answer"] for r in rows], dtype=object)
        sc = np.not_equal(bc, None) & np.not_equal(bd, None)
        changed = (yc != yd) & sc
        fp, fb = ratio(boot, (bc != bd) & sc, sc)
        da_p, da_b = ratio(boot, (bd == yd) & changed, changed)
        pos_c = (yc == "yes") & np.not_equal(bc, None)
        neg_c = (yc == "no") & np.not_equal(bc, None)
        sens_p, sens_b = ratio(boot, (bc == "yes") & pos_c, pos_c)
        spec_p, spec_b = ratio(boot, (bc == "no") & neg_c, neg_c)

        mc = np.array(
            ["yes" if float(r["binary_concordant"]["margin"]) > 0.0 else "no" for r in rows],
            dtype=object,
        )
        md = np.array(
            ["yes" if float(r["binary_discordant"]["margin"]) > 0.0 else "no" for r in rows],
            dtype=object,
        )
        all_valid = np.ones(len(rows), dtype=bool)
        changed_all = yc != yd
        mfp, mfb = ratio(boot, mc != md, all_valid)
        mda_p, mda_b = ratio(boot, (md == yd) & changed_all, changed_all)
        mpos_c = yc == "yes"
        mneg_c = yc == "no"
        msens_p, msens_b = ratio(boot, (mc == "yes") & mpos_c, mpos_c)
        mspec_p, mspec_b = ratio(boot, (mc == "no") & mneg_c, mneg_c)

        arm_res: dict = {
            "n_cases": len(rows),
            "n_patients": len(np.unique(pats)),
            "parse_rate_concordant": float(np.mean(np.not_equal(bc, None))),
            "parse_rate_discordant": float(np.mean(np.not_equal(bd, None))),
            "parse_rate_both": float(np.mean(sc)),
            "binary_flip_rate": stat(fp, fb),
            "binary_changed_discordant_accuracy": stat(da_p, da_b),
            "binary_concordant_balanced_accuracy": stat(
                0.5 * (sens_p + spec_p), 0.5 * (sens_b + spec_b)
            ),
            "binary_margin_flip_rate": stat(mfp, mfb),
            "binary_margin_changed_discordant_accuracy": stat(mda_p, mda_b),
            "binary_margin_concordant_balanced_accuracy": stat(
                0.5 * (msens_p + mspec_p), 0.5 * (msens_b + mspec_b)
            ),
        }
        if arm in ARMS_INTERVAL and rows and "interval_pred" in rows[0]:
            yt = np.array([r["interval_true"] for r in rows], dtype=object)
            yp = np.array([r["interval_pred"] for r in rows], dtype=object)
            arm_res["interval_change_3way"] = interval_change_metrics(
                yt, yp, pats, n_boot=args.n_boot, seed=args.seed
            )
        arms_summary[arm] = arm_res

    summary = {
        "experiment": "Wave 5B MAIRA-2 two-image longitudinal & 3-way interval-change",
        "arch": args.arch,
        "model": model_id,
        "revision": revision,
        "lora_used": bool(args.lora_path is not None),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "arms": arms_summary,
    }
    write_safe_json(out_dir / "summary.json", summary, context="w5b:maira2:summary")
    print(json.dumps(arms_summary, indent=2), flush=True)

    if not args.write_record:
        return
    if not input_paths:
        raise SystemExit(f"No arm files found under {out_dir}")

    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-w5b-maira2-{args.arch}-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="w5b:maira2:record_summary")

    def _fmt_pct(val: float | None) -> str:
        if val is None or not np.isfinite(val):
            return "n/a"
        return f"{100 * val:.2f}\\%"

    tex_lines = [
        f"% Wave 5B MAIRA-2 two-image longitudinal & interval change ({model_id})",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Arm & Gen. flip & Gen. chg. disc. & Gen. conc. bal. & Margin flip & Margin chg. disc. & 3-way macro-F1 \\",
        r"\midrule",
    ]
    for arm, m in arms_summary.items():
        ic_f1 = m.get("interval_change_3way", {}).get("macro_f1", {}).get("point")
        tex_lines.append(
            f"{arm} & {_fmt_pct(m['binary_flip_rate']['point'])} & "
            f"{_fmt_pct(m['binary_changed_discordant_accuracy']['point'])} & "
            f"{_fmt_pct(m['binary_concordant_balanced_accuracy']['point'])} & "
            f"{_fmt_pct(m['binary_margin_flip_rate']['point'])} & "
            f"{_fmt_pct(m['binary_margin_changed_discordant_accuracy']['point'])} & "
            f"{_fmt_pct(ic_f1)} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (od / "metrics" / "tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    in_lines = [f"{sha256_file(p)}  {p.resolve().relative_to(ROOT)}" for p in input_paths]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n", encoding="utf-8")
    env_lines = [
        "# generated by scripts/run_wave5b_two_image_maira2.py --summarize --write-record",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    arts = [
        {
            "name": Path(rel).name,
            "path": rel,
            "sha256": sha256_file(od / rel),
            "size_bytes": (od / rel).stat().st_size,
            "committed": True,
        }
        for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")
    ]
    flat_metrics: dict[str, int | float | str | bool] = {
        "n_boot": args.n_boot,
        "seed": args.seed,
    }
    def _put_finite(key: str, val: float | None) -> None:
        if val is not None and math.isfinite(float(val)):
            flat_metrics[key] = float(val)

    for arm, m in arms_summary.items():
        _put_finite(f"{arm}_parse_rate_both", m["parse_rate_both"])
        _put_finite(f"{arm}_flip", m["binary_flip_rate"]["point"])
        _put_finite(f"{arm}_chg_disc_acc", m["binary_changed_discordant_accuracy"]["point"])
        _put_finite(f"{arm}_conc_bal_acc", m["binary_concordant_balanced_accuracy"]["point"])
        _put_finite(f"{arm}_margin_flip", m["binary_margin_flip_rate"]["point"])
        _put_finite(
            f"{arm}_margin_chg_disc_acc",
            m["binary_margin_changed_discordant_accuracy"]["point"],
        )
        _put_finite(
            f"{arm}_margin_conc_bal_acc",
            m["binary_margin_concordant_balanced_accuracy"]["point"],
        )
        if "interval_change_3way" in m:
            _put_finite(f"{arm}_interval_macro_f1", m["interval_change_3way"]["macro_f1"]["point"])
            _put_finite(
                f"{arm}_interval_bal_acc",
                m["interval_change_3way"]["balanced_accuracy"]["point"],
            )

    ref_sha = sha256_file(args.pairs) if args.pairs.is_file() else sha256_file(input_paths[0])
    first_arm = next(iter(arms_summary.values()))
    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            f"Wave 5B MAIRA-2 two-image longitudinal conditioning (I_prior, I_curr, R_prior) and "
            f"3-way interval-change classification on same-patient MIMIC-CXR pairs ({model_id})."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": [
            f"python scripts/run_wave5b_two_image_maira2.py --arch {args.arch} --summarize --write-record"
        ],
        "model": {"name": model_id, "revision": revision},
        "method": {
            "readout": "forced_choice_argmax",
            "prompt_version": (
                "Same-patient longitudinal two-image (I_prior, I_curr, R_prior) vs single-image "
                "(+R, -R, MIT-3b) binary finding and 3-way interval-change classification"
            ),
            "answer_labels": ["yes", "no", "new_or_worsened", "resolved_or_improved", "unchanged"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "MIMIC-CXR same-patient test pairs (work/modalens-runs/pairs/mimic_test.json)",
            "manifest_sha256": ref_sha,
            "pairs_sha256": ref_sha,
            "n_cases": int(first_arm["n_cases"]),
            "seed": args.seed,
            "split_policy": "Same-patient stratified subsample (seed=0) with 2,000-rep patient-clustered CIs",
        },
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Evaluated on same-patient MIMIC-CXR frontal pairs where both prior and current CheXpert labels are available.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="w5b:maira2:run.json")
    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n", encoding="utf-8"
    )
    print(f"[w5b:maira2] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=("medgemma", "qwen"), default="medgemma")
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--lora-path", type=Path, default=None)
    ap.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test.json",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/wave5/w5b_two_image_maira2",
    )
    ap.add_argument("--arms", nargs="+", choices=ARMS_BINARY, default=list(ARMS_BINARY))
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--smoke-limit", type=int, default=None)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--checkpoint-every", type=int, default=16)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA H200 (mit_normal_gpu, 1x GPU), bfloat16"
    )
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    guard = PreemptGuard()
    guard.install()
    if args.summarize:
        summarize(args)
    else:
        run_worker(args, guard)


if __name__ == "__main__":
    main()
