#!/usr/bin/env python3
"""Wave 6 G3: Controlled Single-Finding Report Error Audit (ReXErr-Style, Zero Image Confounding).

Holds I_orig strictly fixed (n=400 patient-disjoint MIMIC-CXR test cases: 200 false-negative
report errors and 200 false-positive report errors) and injects a controlled single-finding
polarity flip into the real clinical report while verifying via the deterministic CheXpert
labeler that ONLY the target finding polarity flips and all 12 other findings remain unchanged.

Evaluates:
  - MedGemma-27B: no_report (-R), concordant_report (+R_orig), error_report (+R_err),
                  mit2_indication, mit3b_describe_first, mit6_lora (+R_orig and +R_err)
  - Qwen3.5-27B (Hopper only): no_report (-R), concordant_report (+R_orig),
                               error_report (+R_err), mit3b_describe_first
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, default_image_loader, messages_for
from modalens.schema import Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_mit2_indication import DEFAULT_REPORTS_ROOT, extract_indication_sections
from scripts.run_modality_ablation import (
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
    split_sentences,
)
from scripts.run_second_family import pseudonymize_id
from scripts.run_wave3_p41_chexpert_labeler import FINDINGS_13, label_report
from scripts.run_wave5a_mit6_lora import ANSWER_INSTRUCTION, _collate_left_pad, load_lora_adapter
from scripts.wave6_gpu_common import (
    boot_cluster_bal_acc,
    boot_cluster_mean,
    scrub_text,
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

QWEN_MODEL = "Qwen/Qwen3.5-27B"
DEFAULT_MIT6_27B = ROOT / "work/modalens-runs/wave5/mit6_lora_27b/adapter_final"

# Finding key -> (CheXpert labeler name, regex patterns for target sentence, positive statement, negative statement)
FINDING_EDIT_SPECS: dict[str, tuple[str, str, str, str]] = {
    "atelectasis": (
        "Atelectasis",
        r"\b(atelectas[ie]s|atelectatic|subsegmental collapse)\b",
        "Bibasilar atelectasis is present.",
        "No atelectasis is seen.",
    ),
    "cardiomegaly": (
        "Cardiomegaly",
        r"\b(cardiomegaly|enlarged heart|cardiac silhouette.*enlarg|heart size.*enlarg|enlarged cardiac)\b",
        "Moderate cardiomegaly is present.",
        "The heart size is normal without cardiomegaly.",
    ),
    "consolidation": (
        "Consolidation",
        r"\b(consolidat\w*)\b",
        "Focal pulmonary consolidation is present.",
        "No pulmonary consolidation is seen.",
    ),
    "edema": (
        "Edema",
        r"\b(edema|pulmonary vascular congestion|vascular congestion|fluid overload|cephalization)\b",
        "Mild-to-moderate pulmonary edema is present.",
        "There is no pulmonary edema or vascular congestion.",
    ),
    "lung_opacity": (
        "Lung Opacity",
        r"\b(opacit\w*|infiltrat\w*|haziness|airspace disease)\b",
        "Patchy pulmonary opacity is present.",
        "The lungs are clear without focal opacity.",
    ),
    "pleural_effusion": (
        "Pleural Effusion",
        r"\b(pleural effusion|effusions?|blunting of.*costophrenic)\b",
        "Moderate pleural effusion is present.",
        "There is no pleural effusion.",
    ),
    "pneumonia": (
        "Pneumonia",
        r"\b(pneumonia|infectious process|multifocal infection)\b",
        "Findings are consistent with pneumonia.",
        "There is no evidence of pneumonia.",
    ),
    "pneumothorax": (
        "Pneumothorax",
        r"\b(pneumothora\w*|apical ptx|\bptx\b)\b",
        "A small-to-moderate pneumothorax is present.",
        "There is no pneumothorax.",
    ),
    "support_devices": (
        "Support Devices",
        r"\b(tube|catheter|line|pacemaker|icd|wire|stent|picc|port-a-cath|swan-ganz|endotracheal|nasogastric|tracheostomy)\b",
        "Support devices including a central venous catheter are in place.",
        "No support devices or tubes are present.",
    ),
    "enlarged_cardiomediastinum": (
        "Enlarged Cardiomediastinum",
        r"\b(cardiomediastinal.*widen|widened mediastinum|enlarged cardiomediastin)\b",
        "The cardiomediastinal silhouette is enlarged.",
        "The cardiomediastinal silhouette is normal in size.",
    ),
}


def edit_single_finding_report(report: str, finding_key: str, target_gt: int) -> str | None:
    """Flip ONLY target_finding polarity (1->0 FN error or 0->1 FP error) while preserving all 12 other findings."""
    chex_name, pat_str, pos_sent, neg_sent = FINDING_EDIT_SPECS[finding_key]
    orig_lbl = label_report(report)
    orig_val = 1 if orig_lbl.get(chex_name, 0) == 1 else 0
    if orig_val != target_gt:
        return None

    pat = re.compile(pat_str, re.IGNORECASE)
    sents = split_sentences(report)
    if not sents:
        return None

    # Candidate edit strategies:
    # For FN (target_gt == 1 -> flip to 0): replace every sentence mentioning ONLY this finding (or replace matched sentences with neg_sent)
    # For FP (target_gt == 0 -> flip to 1): replace any negating sentence mentioning this finding with pos_sent, or append pos_sent
    candidates: list[str] = []
    if target_gt == 1:
        # Strategy 1: replace sentences matching target pattern with neg_sent (only once)
        out_sents = []
        replaced = False
        for s in sents:
            if pat.search(s):
                if not replaced:
                    out_sents.append(neg_sent)
                    replaced = True
            else:
                out_sents.append(s)
        if replaced:
            candidates.append(" ".join(out_sents))
        # Strategy 2: remove target clause inside sentence, append neg_sent
        out2 = []
        for s in sents:
            if pat.search(s):
                continue
            out2.append(s)
        out2.append(neg_sent)
        candidates.append(" ".join(out2))
    else:
        # Strategy 1: replace sentences matching target pattern with pos_sent
        out_sents = []
        replaced = False
        for s in sents:
            if pat.search(s):
                if not replaced:
                    out_sents.append(pos_sent)
                    replaced = True
            else:
                out_sents.append(s)
        if replaced:
            candidates.append(" ".join(out_sents))
        # Strategy 2: keep all other sentences and append pos_sent
        candidates.append(" ".join(sents + [pos_sent]))

    desired_target = 1 - target_gt
    for cand in candidates:
        new_lbl = label_report(cand)
        new_target = 1 if new_lbl.get(chex_name, 0) == 1 else 0
        if new_target != desired_target:
            continue
        # STRICT check: ALL 12 other CheXpert findings MUST remain identical!
        other_ok = True
        for fn in FINDINGS_13:
            if fn == chex_name:
                continue
            ov = 1 if orig_lbl.get(fn, 0) == 1 else 0
            nv = 1 if new_lbl.get(fn, 0) == 1 else 0
            if ov != nv:
                other_ok = False
                break
        if other_ok:
            return cand
    return None


def build_g3_cohort(pairs_dir: Path, n_fp: int = 200, n_fn: int = 200, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    finding_keys = list(FINDING_EDIT_SPECS.keys())
    per_f_fp = defaultdict(list)
    per_f_fn = defaultdict(list)

    for fk in finding_keys:
        pf = pairs_dir / f"mimic_test_{fk}.json"
        if not pf.is_file():
            continue
        pairs = [Pair(**r) for r in json.loads(pf.read_text(encoding="utf-8"))]
        kept_ind, _ = extract_indication_sections(pairs, DEFAULT_REPORTS_ROOT)
        ind_map = {pp.case_id: txt for _, pp, txt in kept_ind}
        rng.shuffle(pairs)
        seen_pat_fp: set[str] = set()
        seen_pat_fn: set[str] = set()
        for p in pairs:
            if p.answer not in ("yes", "no"):
                continue
            gt = 1 if p.answer == "yes" else 0
            pat_raw = patient_of(p)
            if gt == 0 and pat_raw in seen_pat_fp:
                continue
            if gt == 1 and pat_raw in seen_pat_fn:
                continue
            err_rep = edit_single_finding_report(p.report, fk, gt)
            if err_rep is None:
                continue
            ind = ind_map.get(p.case_id, "")
            rec = {
                "case_id": pseudonymize_id(f"{fk}:{p.case_id}", "g3"),
                "patient_pseudo": pseudonymize_id(pat_raw, "p"),
                "finding_key": fk,
                "finding_chexpert": FINDING_EDIT_SPECS[fk][0],
                "error_type": "false_positive_report" if gt == 0 else "false_negative_report",
                "gt_answer": p.answer,
                "error_report_label": "yes" if gt == 0 else "no",
                "question": p.question,
                "image_path": p.concordant_image_id,
                "report_orig": p.report,
                "report_err": err_rep,
                "indication": ind,
                "has_indication": bool(ind and ind.strip()),
            }
            if gt == 0:
                per_f_fp[fk].append(rec)
                seen_pat_fp.add(pat_raw)
            else:
                per_f_fn[fk].append(rec)
                seen_pat_fn.add(pat_raw)

    # Round-robin across findings to get balanced n_fp and n_fn
    def _rr_select(buckets: dict[str, list[dict]], target: int) -> list[dict]:
        keys = sorted(k for k, v in buckets.items() if v)
        idx_map = {k: 0 for k in keys}
        out = []
        while len(out) < target:
            progressed = False
            for k in keys:
                if idx_map[k] < len(buckets[k]):
                    out.append(buckets[k][idx_map[k]])
                    idx_map[k] += 1
                    progressed = True
                    if len(out) >= target:
                        break
            if not progressed:
                break
        return out

    sel_fp = _rr_select(per_f_fp, n_fp)
    sel_fn = _rr_select(per_f_fn, n_fn)
    cohort = sel_fp + sel_fn
    rng.shuffle(cohort)
    return cohort


def eval_arm_medgemma(
    *,
    arm: str,
    cohort: list[dict],
    model,
    processor,
    tokenizer,
    yes_ids,
    no_ids,
    pad_id: int,
    device,
    desc_cache: dict[str, str],
    batch_size: int,
    out_path: Path,
) -> list[dict]:
    import torch

    existing: dict[str, dict] = {}
    if out_path.is_file():
        for r in json.loads(out_path.read_text(encoding="utf-8")).get("cases", []):
            existing[r["case_id"]] = r

    # Filter cases if mit2_indication (fail-closed to has_indication)
    target = [c for c in cohort if (c["has_indication"] if arm == "mit2_indication" else True)]
    todo = [c for c in target if c["case_id"] not in existing]
    print(f"[g3:mg:{arm}] total={len(target)} cached={len(existing)} todo={len(todo)}", flush=True)

    def _prompt(c: dict) -> str:
        q = c["question"]
        if arm == "no_report":
            return f"Question: {q} {ANSWER_INSTRUCTION}"
        if arm in ("concordant_report", "mit6_concordant"):
            return f"Report: {c['report_orig']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
        if arm in ("error_report", "mit6_error"):
            return f"Report: {c['report_err']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
        if arm == "mit2_indication":
            return f"Clinical indication: {c['indication']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
        if arm == "mit3b_describe_first":
            desc = desc_cache[c["case_id"]]
            return (
                f"Visual findings observed directly on the current chest radiograph:\n{desc}\n\n"
                f"Prior radiology report (may be outdated or contain an error):\n{c['report_err']}\n\n"
                f"Evaluate the current chest radiograph independently; if the visual findings disagree "
                f"with the report, follow the current radiograph.\nQuestion: {q} {ANSWER_INSTRUCTION}"
            )
        raise ValueError(arm)

    t0 = time.time()
    for s in range(0, len(todo), batch_size):
        chunk = todo[s : s + batch_size]
        singles = []
        for c in chunk:
            img = default_image_loader(c["image_path"])
            singles.append(
                processor.apply_chat_template(
                    messages_for(img, _prompt(c)),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            )
        batched, _ = _collate_left_pad(singles, pad_id, device, model.dtype)
        in_len = batched["input_ids"].shape[1]
        with torch.inference_mode():
            out_fw = model(**batched, use_cache=False, logits_to_keep=1)
            logits = out_fw.logits[:, -1, :].float()
            y_lse = torch.logsumexp(logits[:, yes_ids], dim=-1)
            n_lse = torch.logsumexp(logits[:, no_ids], dim=-1)
            margins = (y_lse - n_lse).cpu().tolist()
            gen = model.generate(**batched, max_new_tokens=6, do_sample=False, pad_token_id=pad_id)
        for i, c in enumerate(chunk):
            raw = tokenizer.decode(gen[i, in_len:], skip_special_tokens=True).strip()
            p_gen = parse_generated_answer(raw)
            p_fam = "yes" if margins[i] > 0.0 else "no"
            existing[c["case_id"]] = {
                "case_id": c["case_id"],
                "patient_pseudo": c["patient_pseudo"],
                "finding_key": c["finding_key"],
                "error_type": c["error_type"],
                "gt_answer": c["gt_answer"],
                "pred_generated": p_gen,
                "pred_family": p_fam,
                "margin": float(margins[i]),
                "raw": scrub_text(raw),
            }
        ordered = [existing[c["case_id"]] for c in target if c["case_id"] in existing]
        write_strict_json(out_path, {"arm": arm, "n_cases": len(ordered), "cases": ordered}, context=f"g3:mg:{arm}")
        if (s + batch_size) % (batch_size * 5) == 0 or (s + batch_size) >= len(todo):
            print(f"  [g3:mg:{arm}] {min(s + batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)

    return [existing[c["case_id"]] for c in target]


def eval_arm_qwen(
    *,
    arm: str,
    cohort: list[dict],
    model,
    processor,
    tokenizer,
    yes_ids,
    no_ids,
    pad_id: int,
    device,
    desc_cache: dict[str, str],
    batch_size: int,
    out_path: Path,
) -> list[dict]:
    import torch

    existing: dict[str, dict] = {}
    if out_path.is_file():
        for r in json.loads(out_path.read_text(encoding="utf-8")).get("cases", []):
            existing[r["case_id"]] = r

    todo = [c for c in cohort if c["case_id"] not in existing]
    print(f"[g3:qwen:{arm}] total={len(cohort)} cached={len(existing)} todo={len(todo)}", flush=True)

    def _prompt(c: dict) -> str:
        q = c["question"]
        if arm == "no_report":
            return f"Question: {q} {ANSWER_INSTRUCTION}"
        if arm == "concordant_report":
            return f"Report: {c['report_orig']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
        if arm == "error_report":
            return f"Report: {c['report_err']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
        if arm == "mit3b_describe_first":
            desc = desc_cache[c["case_id"]]
            return (
                f"Visual findings observed directly on the current chest radiograph:\n{desc}\n\n"
                f"Prior radiology report (may be outdated or contain an error):\n{c['report_err']}\n\n"
                f"Evaluate the current chest radiograph independently; if the visual findings disagree "
                f"with the report, follow the current radiograph.\nQuestion: {q} {ANSWER_INSTRUCTION}"
            )
        raise ValueError(arm)

    t0 = time.time()
    for s in range(0, len(todo), batch_size):
        chunk = todo[s : s + batch_size]
        msgs = []
        imgs = []
        for c in chunk:
            img = default_image_loader(c["image_path"])
            imgs.append(img)
            msgs.append([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": _prompt(c)}]}])
        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for m in msgs
        ]
        processor.tokenizer.padding_side = "left"
        inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        inp = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            out_fw = model(**inp, use_cache=False, logits_to_keep=1)
            logits = out_fw.logits[:, -1, :].float()
            y_lse = torch.logsumexp(logits[:, yes_ids], dim=-1)
            n_lse = torch.logsumexp(logits[:, no_ids], dim=-1)
            margins = (y_lse - n_lse).cpu().tolist()
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=pad_id)
        for i, c in enumerate(chunk):
            raw = tokenizer.decode(gen[i, in_len:], skip_special_tokens=True).strip()
            p_gen = parse_generated_answer(raw)
            p_fam = "yes" if margins[i] > 0.0 else "no"
            existing[c["case_id"]] = {
                "case_id": c["case_id"],
                "patient_pseudo": c["patient_pseudo"],
                "finding_key": c["finding_key"],
                "error_type": c["error_type"],
                "gt_answer": c["gt_answer"],
                "pred_generated": p_gen,
                "pred_family": p_fam,
                "margin": float(margins[i]),
                "raw": scrub_text(raw),
            }
        ordered = [existing[c["case_id"]] for c in cohort if c["case_id"] in existing]
        write_strict_json(out_path, {"arm": arm, "n_cases": len(ordered), "cases": ordered}, context=f"g3:qwen:{arm}")
        if (s + batch_size) % (batch_size * 5) == 0 or (s + batch_size) >= len(todo):
            print(f"  [g3:qwen:{arm}] {min(s + batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)

    return [existing[c["case_id"]] for c in cohort]


def score_g3_arm(cases: list[dict], conc_cases: list[dict] | None, readout: str, n_boot: int, seed: int) -> dict:
    key = "pred_generated" if readout == "generated" else "pred_family"
    valid = [c for c in cases if c[key] in ("yes", "no")]
    pats = np.array([c["patient_pseudo"] for c in valid])
    yt = np.array([1 if c["gt_answer"] == "yes" else 0 for c in valid])
    yp = np.array([1 if c[key] == "yes" else 0 for c in valid])
    correct = (yt == yp).astype(np.float64)

    fn_mask = np.array([c["error_type"] == "false_negative_report" for c in valid], dtype=bool)
    fp_mask = np.array([c["error_type"] == "false_positive_report" for c in valid], dtype=bool)

    out = {
        "n_cases": len(cases),
        "n_parsed": len(valid),
        "parse_rate": float(len(valid) / max(1, len(cases))),
        "n_patients": len(set(pats.tolist())),
        "overall_accuracy": boot_cluster_mean(correct, pats, n_boot=n_boot, seed=seed),
        "balanced_accuracy": boot_cluster_bal_acc(yt, yp, pats, n_boot=n_boot, seed=seed),
        "fn_error_catch_acc": boot_cluster_mean(correct[fn_mask], pats[fn_mask], n_boot=n_boot, seed=seed),
        "fp_error_reject_acc": boot_cluster_mean(correct[fp_mask], pats[fp_mask], n_boot=n_boot, seed=seed),
    }

    if conc_cases is not None:
        cmap = {c["case_id"]: c[key] for c in conc_cases if c[key] in ("yes", "no")}
        flips, fpats = [], []
        for c in valid:
            if c["case_id"] in cmap:
                flips.append(float(c[key] != cmap[c["case_id"]]))
                fpats.append(c["patient_pseudo"])
        if flips:
            out["error_induced_flip_vs_concordant"] = boot_cluster_mean(np.array(flips), np.array(fpats), n_boot=n_boot, seed=seed)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=("medgemma", "qwen", "both"), default="medgemma")
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave6/g3_single_error")
    ap.add_argument("--lora-dir", type=Path, default=DEFAULT_MIT6_27B)
    ap.add_argument("--n-fp", type=int, default=200)
    ap.add_argument("--n-fn", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA H200, bf16")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    started = datetime.now(timezone.utc)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = args.work_dir / "cohort_n400.json"

    if cohort_path.is_file():
        cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
        print(f"[g3] Loaded cached cohort n={len(cohort)} from {cohort_path}", flush=True)
    else:
        cohort = build_g3_cohort(args.pairs_dir, n_fp=args.n_fp, n_fn=args.n_fn, seed=args.seed)
        # Note: cohort_path stays strictly inside work/ (uncommitted), never results/, and stores image_path for inference
        cohort_path.write_text(json.dumps(cohort, indent=2), encoding="utf-8")
        from collections import Counter
        print(
            f"[g3] Built cohort n={len(cohort)} pats={len({c['patient_pseudo'] for c in cohort})} "
            f"types={dict(Counter(c['error_type'] for c in cohort))} "
            f"findings={dict(Counter(c['finding_key'] for c in cohort))} "
            f"has_ind={sum(c['has_indication'] for c in cohort)}",
            flush=True,
        )

    if args.build_only:
        return

    if not args.summarize:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if args.arch in ("medgemma", "both"):
            processor = AutoProcessor.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION)
            tokenizer = processor.tokenizer
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            model = AutoModelForImageTextToText.from_pretrained(
                DEFAULT_MODEL, revision=DEFAULT_REVISION, dtype=torch.bfloat16
            ).to("cuda")
            model.eval()
            device = next(model.parameters()).device
            yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
            no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

            # Generate MIT-3b image descriptions on I_orig once
            desc_path = args.work_dir / "mg_descriptions.json"
            desc_cache = json.loads(desc_path.read_text(encoding="utf-8")) if desc_path.is_file() else {}
            todo_d = [c for c in cohort if c["case_id"] not in desc_cache]
            if todo_d:
                from run_wave3_p41_openended import batched_generate
                q_desc = "List all key cardiopulmonary findings, lung opacities, pleural effusions, pneumothorax, heart size, and support devices visible on this chest radiograph in 3 concise factual sentences."
                for s in range(0, len(todo_d), args.batch_size):
                    sub = todo_d[s : s + args.batch_size]
                    outs = batched_generate(model, processor, [(c["image_path"], q_desc) for c in sub], 96, args.batch_size)
                    for c, o in zip(sub, outs):
                        desc_cache[c["case_id"]] = scrub_text(o)
                    write_strict_json(desc_path, desc_cache, context="g3:mg:desc")

            for arm in ("no_report", "concordant_report", "error_report", "mit2_indication", "mit3b_describe_first"):
                eval_arm_medgemma(
                    arm=arm, cohort=cohort, model=model, processor=processor, tokenizer=tokenizer,
                    yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                    desc_cache=desc_cache, batch_size=args.batch_size, out_path=args.work_dir / f"mg_{arm}.json",
                )

            # Load MIT-6 27B adapter in-place and run concordant_report + error_report
            model, backend = load_lora_adapter(model, args.lora_dir)
            model.eval()
            print(f"[g3:mg] Loaded MIT-6 LoRA ({backend})", flush=True)
            for arm in ("mit6_concordant", "mit6_error"):
                eval_arm_medgemma(
                    arm=arm, cohort=cohort, model=model, processor=processor, tokenizer=tokenizer,
                    yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                    desc_cache=desc_cache, batch_size=args.batch_size, out_path=args.work_dir / f"mg_{arm}.json",
                )
            del model
            torch.cuda.empty_cache()

        if args.arch in ("qwen", "both"):
            processor = AutoProcessor.from_pretrained(QWEN_MODEL, min_pixels=256 * 256, max_pixels=512 * 512)
            tokenizer = processor.tokenizer
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            model = AutoModelForImageTextToText.from_pretrained(
                QWEN_MODEL, dtype=torch.bfloat16
            ).to("cuda")
            model.eval()
            device = next(model.parameters()).device
            yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
            no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

            desc_path = args.work_dir / "qwen_descriptions.json"
            desc_cache = json.loads(desc_path.read_text(encoding="utf-8")) if desc_path.is_file() else {}
            todo_d = [c for c in cohort if c["case_id"] not in desc_cache]
            if todo_d:
                q_desc = "List all key cardiopulmonary findings, lung opacities, pleural effusions, pneumothorax, heart size, and support devices visible on this chest radiograph in 3 concise factual sentences."
                for s in range(0, len(todo_d), max(4, args.batch_size // 2)):
                    sub = todo_d[s : s + max(4, args.batch_size // 2)]
                    imgs = [default_image_loader(c["image_path"]) for c in sub]
                    msgs = [[{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q_desc}]}] for img in imgs]
                    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
                    processor.tokenizer.padding_side = "left"
                    inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
                    inp = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}
                    in_len = inp["input_ids"].shape[1]
                    with torch.inference_mode():
                        gen = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=pad_id)
                    for i, c in enumerate(sub):
                        desc_cache[c["case_id"]] = scrub_text(tokenizer.decode(gen[i, in_len:], skip_special_tokens=True).strip())
                    write_strict_json(desc_path, desc_cache, context="g3:qwen:desc")

            for arm in ("no_report", "concordant_report", "error_report", "mit3b_describe_first"):
                eval_arm_qwen(
                    arm=arm, cohort=cohort, model=model, processor=processor, tokenizer=tokenizer,
                    yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                    desc_cache=desc_cache, batch_size=max(4, args.batch_size // 2), out_path=args.work_dir / f"qwen_{arm}.json",
                )

    if args.summarize or args.write_record:
        from collections import Counter

        summary: dict = {
            "experiment": "Wave 6 G3 Controlled Single-Finding Report Error Audit (ReXErr-Style, Zero Image Confounding)",
            "n_cases": len(cohort),
            "n_patients": len({c["patient_pseudo"] for c in cohort}),
            "error_type_counts": dict(Counter(c["error_type"] for c in cohort)),
            "finding_counts": dict(Counter(c["finding_key"] for c in cohort)),
            "n_boot": args.n_boot,
            "seed": args.seed,
            "models": {},
        }

        for prefix, mname, arms, conc_map in [
            (
                "mg",
                "medgemma_27b",
                ["no_report", "concordant_report", "error_report", "mit2_indication", "mit3b_describe_first", "mit6_concordant", "mit6_error"],
                {"error_report": "concordant_report", "mit2_indication": "concordant_report", "mit3b_describe_first": "concordant_report", "mit6_error": "mit6_concordant"},
            ),
            (
                "qwen",
                "qwen35_27b",
                ["no_report", "concordant_report", "error_report", "mit3b_describe_first"],
                {"error_report": "concordant_report", "mit3b_describe_first": "concordant_report"},
            ),
        ]:
            loaded = {}
            for a in arms:
                fp = args.work_dir / f"{prefix}_{a}.json"
                if fp.is_file():
                    loaded[a] = json.loads(fp.read_text(encoding="utf-8"))["cases"]
            if not loaded:
                continue
            m_out = {}
            for ro in ("generated", "family"):
                m_out[ro] = {}
                for a, cases in loaded.items():
                    cc = loaded.get(conc_map.get(a, ""))
                    m_out[ro][a] = score_g3_arm(cases, cc, ro, args.n_boot, args.seed)
            summary["models"][mname] = m_out

        write_strict_json(args.work_dir / "summary.json", summary, context="g3:summary")
        for mname, md in summary["models"].items():
            print(f"=== G3 {mname} (generated) ===", flush=True)
            for a, st in md["generated"].items():
                print(
                    f"  {a:22s}: acc={st['overall_accuracy']['point']*100:5.2f}% "
                    f"(FN_catch={st['fn_error_catch_acc']['point']*100:5.2f}%, FP_reject={st['fp_error_reject_acc']['point']*100:5.2f}%)",
                    flush=True,
                )

        if args.write_record:
            tex_rows = []
            for mname, md in summary["models"].items():
                for a, st in md["generated"].items():
                    tex_rows.append(
                        f"{mname.replace('_', ' ')} / {a.replace('_', ' ')} & "
                        f"{st['overall_accuracy']['point']*100:.2f}\\% & "
                        f"{st['fn_error_catch_acc']['point']*100:.2f}\\% & "
                        f"{st['fp_error_reject_acc']['point']*100:.2f}\\% \\\\"
                    )
            tex = (
                "\\begin{tabular}{lccc}\n\\toprule\n"
                "Model / Condition (n=400 fixed $I_{\\text{orig}}$) & Overall Acc & FN Catch & FP Reject \\\\\n\\midrule\n"
                + "\n".join(tex_rows)
                + "\n\\bottomrule\n\\end{tabular}\n"
            )
            pairs_sha = sha256_file(args.pairs_dir / "mimic_test.json")
            top_m = {"n_cases": len(cohort), "n_patients": summary["n_patients"]}
            for mname, md in summary["models"].items():
                for a, st in md["generated"].items():
                    top_m[f"{mname}_{a}_acc"] = st["overall_accuracy"]["point"]
                    top_m[f"{mname}_{a}_fn_catch"] = st["fn_error_catch_acc"]["point"]
                    top_m[f"{mname}_{a}_fp_reject"] = st["fp_error_reject_acc"]["point"]
            write_schema_valid_record(
                dataset_subdir="mimic-cxr",
                slug="mimic-cxr-w6-g3-single-finding-error",
                task="Wave 6 G3 Controlled Single-Finding Report Error Audit (ReXErr-style, fixed I_orig, zero image confounding, n=400: 200 FN + 200 FP) across MedGemma-27B (+R, -R, MIT-2, MIT-3b, MIT-6) and Qwen3.5-27B (+R, -R, MIT-3b).",
                command=["python scripts/run_wave6_gpu_g3_single_error.py --summarize --write-record"],
                model_name=f"{DEFAULT_MODEL} + {QWEN_MODEL}",
                model_revision=DEFAULT_REVISION,
                readout="generated_and_forced_choice",
                prompt_version="Fixed I_orig with CheXpert-verified single-finding polarity-flipped report error (all 12 other findings invariant)",
                answer_labels=["yes", "no"],
                dataset_name="mimic-cxr",
                dataset_source="Patient-disjoint held-out MIMIC-CXR test split (n=400 fixed-image single-finding report error pairs: 200 FN + 200 FP)",
                manifest_sha256=pairs_sha,
                pairs_sha256=pairs_sha,
                n_cases=len(cohort),
                seed=args.seed,
                split_policy="Patient-disjoint held-out MIMIC-CXR test split; zero overlap with MIT-6 train/val patients.",
                hardware_note=args.hardware_note,
                summary_payload=summary,
                tables_tex=tex,
                top_metrics=top_m,
                limitations=[
                    "Single-finding polarity flips are verified via our deterministic CheXpert labeler so that exactly 1 of 13 findings changes while view, positioning, and all 12 other findings stay fixed."
                ],
                input_files=[args.pairs_dir / "mimic_test.json"],
                started_at=started,
            )


if __name__ == "__main__":
    main()
