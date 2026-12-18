#!/usr/bin/env python3
"""Wave 7 G11: Multi-Task Replay MIT-6 Counterfactual Contrastive LoRA.

Interleaves 20% strictly image-disjoint multi-organ VQA replay (250 VQA-RAD train + 250 SLAKE
English train; 0 test-image overlap) into the 2,000-pair counterfactual contrastive MIT-6 LoRA
recipe on MedGemma-4B and MedGemma-27B, then evaluates on:
  1. Held-out MIMIC-CXR 6f (n=3,618, 62 patients, 0 patient overlap)
  2. Zero-shot external IU X-Ray (n=3,900)
  3. Held-out VQA-RAD test (n=451) & SLAKE English test (n=1,061) vs Base & zero-replay MIT-6
  4. Zero-shot non-binary CXR: P4.1 open-ended (n=400) & P4.2a 4-way laterality (n=400)

The swapped image's label, for training and evaluation, is the asked finding's label of the
swapped study (modalens.datasets.mimic_cxr.substitute_asked_label, through
scripts/asked_label.py). ``--swap-target pair-flag`` trains on the value stored in the pairs
files instead, a pair-level change flag in files built before 2026-12-09; it exists only to
reproduce the committed adapters. See scripts/run_wave5a_mit6_lora.py.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from modalens.render import default_image_loader, messages_for
from modalens.schema import Pair
from scripts.run_mit3_prior_prompt import _collate_left_pad
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
)
from scripts.run_report_knockout_sweep import stratified_subsample
from scripts.asked_label import (
    DEFAULT_SWAP_TARGET,
    SWAP_TARGETS,
    asked_labels_by_row,
    load_pairs,
    manifest_beside,
)
from scripts.run_second_family import patient_of, pseudonymize_id
from scripts.run_wave3_p22_chexagent import PatientBoot, _boot_metrics
from scripts.run_wave3_p22_qwen import FINDINGS_6, select_patient_complete_subset
from scripts.run_wave3_p41_chexpert_labeler import FINDINGS_13
from scripts.run_wave3_p41_openended import STUDY_RE
from scripts.run_wave5a_mit6_lora import (
    LORA_TARGET_MODULES,
    PreemptGuard,
    _eval_val_pairs,
    _summarize_iuxray,
    apply_lora_adapter,
    assert_patient_disjoint,
    build_balanced_counterfactual_pairs,
    counterfactual_contrastive_loss,
    eval_pair_set,
    load_base_medgemma,
    load_lora_adapter,
    load_multifinding_train_pairs,
    resolve_model_spec,
    save_lora_adapter,
    split_train_val_patients,
    write_safe_json,
)
from scripts.run_wave6_gpu_g1_antiforgetting import (
    CHEXPERT_CSV_GZ,
    SLAKE_IMG_DIR,
    SLAKE_JSON,
    VQARAD_IMG_DIR,
    VQARAD_JSON,
    load_slake_en_test,
    load_vqarad_test,
    run_p41_arms,
    run_p42_tasks,
    run_vqa_dataset,
    score_p41_cases,
    score_p42a_cases,
    score_p42b_cases,
    score_vqa_pair,
    vqa_prompt,
)
from scripts.wave6_gpu_common import sha256_file, write_schema_valid_record, write_strict_json

ROOT = Path(__file__).resolve().parents[1]
SLAKE_TRAIN_JSON = Path("/orcd/pool/006/lceli_shared/data/slake/train.json")


def load_strict_disjoint_vqa_replay(
    *,
    n_vqarad: int = 250,
    n_slake: int = 250,
    seed: int = 0,
    vqarad_json: Path = VQARAD_JSON,
    vqarad_img_dir: Path = VQARAD_IMG_DIR,
    slake_train_json: Path = SLAKE_TRAIN_JSON,
    slake_test_json: Path = SLAKE_JSON,
    slake_img_dir: Path = SLAKE_IMG_DIR,
) -> tuple[list[dict], dict]:
    """Build strictly image-disjoint VQA-RAD + SLAKE English replay pool with hard assertions."""
    rng = random.Random(seed)

    vr_raw = json.loads(vqarad_json.read_text(encoding="utf-8"))
    vr_test_imgs = {
        r["image_name"]
        for r in vr_raw
        if r.get("phrase_type") in ("test_freeform", "test_para")
    }
    vr_closed: list[dict] = []
    vr_open: list[dict] = []
    for r in vr_raw:
        if r.get("phrase_type") in ("test_freeform", "test_para"):
            continue
        if r["image_name"] in vr_test_imgs:
            continue
        img_path = vqarad_img_dir / r["image_name"]
        if not img_path.is_file():
            continue
        ans = str(r.get("answer", "")).strip()
        q = str(r.get("question", "")).strip()
        if not ans or not q:
            continue
        atype = str(r.get("answer_type", "")).strip().upper()
        item = {
            "source": "vqarad",
            "qid": str(r["qid"]),
            "image_id": r["image_name"],
            "image_path": str(img_path),
            "question": q,
            "answer": ans,
            "answer_type": atype,
        }
        (vr_closed if atype == "CLOSED" else vr_open).append(item)

    rng.shuffle(vr_closed)
    rng.shuffle(vr_open)
    n_vr_closed = min(len(vr_closed), n_vqarad // 2)
    n_vr_open = min(len(vr_open), n_vqarad - n_vr_closed)
    vr_selected = vr_closed[:n_vr_closed] + vr_open[:n_vr_open]
    if len(vr_selected) < n_vqarad:
        rem = vr_closed[n_vr_closed:] + vr_open[n_vr_open:]
        vr_selected.extend(rem[: n_vqarad - len(vr_selected)])

    sl_test_raw = json.loads(slake_test_json.read_text(encoding="utf-8"))
    sl_test_imgs = {r["img_name"] for r in sl_test_raw if r.get("q_lang") == "en"}
    sl_train_raw = json.loads(slake_train_json.read_text(encoding="utf-8"))
    sl_closed: list[dict] = []
    sl_open: list[dict] = []
    for r in sl_train_raw:
        if r.get("q_lang") != "en":
            continue
        if r["img_name"] in sl_test_imgs:
            continue
        img_path = slake_img_dir / r["img_name"]
        if not img_path.is_file():
            continue
        ans = str(r.get("answer", "")).strip()
        q = str(r.get("question", "")).strip()
        if not ans or not q:
            continue
        atype = str(r.get("answer_type", "")).strip().upper()
        item = {
            "source": "slake",
            "qid": str(r.get("qid", "")),
            "image_id": r["img_name"],
            "image_path": str(img_path),
            "question": q,
            "answer": ans,
            "answer_type": atype,
        }
        (sl_closed if atype == "CLOSED" else sl_open).append(item)

    rng.shuffle(sl_closed)
    rng.shuffle(sl_open)
    n_sl_closed = min(len(sl_closed), n_slake // 2)
    n_sl_open = min(len(sl_open), n_slake - n_sl_closed)
    sl_selected = sl_closed[:n_sl_closed] + sl_open[:n_sl_open]
    if len(sl_selected) < n_slake:
        rem = sl_closed[n_sl_closed:] + sl_open[n_sl_open:]
        sl_selected.extend(rem[: n_slake - len(sl_selected)])

    sel_vr_imgs = {x["image_id"] for x in vr_selected}
    sel_sl_imgs = {x["image_id"] for x in sl_selected}
    vr_overlap = len(sel_vr_imgs & vr_test_imgs)
    sl_overlap = len(sel_sl_imgs & sl_test_imgs)
    if vr_overlap != 0 or sl_overlap != 0:
        raise AssertionError(
            f"Replay test-image leakage detected: vqarad={vr_overlap}, slake={sl_overlap}"
        )

    pool = vr_selected + sl_selected
    rng.shuffle(pool)
    audit = {
        "vqarad_test_images": len(vr_test_imgs),
        "vqarad_replay_items": len(vr_selected),
        "vqarad_replay_images": len(sel_vr_imgs),
        "vqarad_train_test_image_overlap": vr_overlap,
        "vqarad_replay_closed": sum(1 for x in vr_selected if x["answer_type"] == "CLOSED"),
        "vqarad_replay_open": sum(1 for x in vr_selected if x["answer_type"] != "CLOSED"),
        "slake_test_images": len(sl_test_imgs),
        "slake_replay_items": len(sl_selected),
        "slake_replay_images": len(sel_sl_imgs),
        "slake_train_test_image_overlap": sl_overlap,
        "slake_replay_closed": sum(1 for x in sl_selected if x["answer_type"] == "CLOSED"),
        "slake_replay_open": sum(1 for x in sl_selected if x["answer_type"] != "CLOSED"),
        "total_replay_items": len(pool),
    }
    return pool, audit


def replay_sft_loss(model, processor, item: dict, pad_id: int, device):
    """Compute causal-LM cross-entropy loss strictly on assistant answer tokens."""
    import torch

    img = Image.open(item["image_path"]).convert("RGB")
    prompt_text, _ = vqa_prompt(item)
    answer_text = str(item["answer"]).strip()

    msgs_prompt = [
        {
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_text}],
        }
    ]
    msgs_full = msgs_prompt + [
        {"role": "assistant", "content": [{"type": "text", "text": answer_text}]}
    ]

    in_prompt = processor.apply_chat_template(
        msgs_prompt,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    in_full = processor.apply_chat_template(
        msgs_full,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_len = int(in_prompt["input_ids"].shape[1])
    full_ids = in_full["input_ids"]
    if full_ids.shape[1] <= prompt_len:
        return None

    labels = full_ids.clone()
    labels[:, :prompt_len] = -100
    labels[labels == pad_id] = -100
    if int((labels != -100).sum().item()) == 0:
        return None

    batch = {}
    for k, v in in_full.items():
        if torch.is_tensor(v):
            if v.is_floating_point():
                batch[k] = v.to(device=device, dtype=model.dtype)
            else:
                batch[k] = v.to(device=device)
        else:
            batch[k] = v
    batch["labels"] = labels.to(device=device)
    out = model(**batch)
    return out.loss


def train_replay_mit6(args: argparse.Namespace, guard: PreemptGuard) -> tuple[Path, dict, dict]:
    """Train MIT-6 + 20% strictly disjoint multi-organ VQA replay LoRA."""
    import torch

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    model_id, revision = resolve_model_spec(args.model)
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    train_pairs_all = load_multifinding_train_pairs(
        args.pairs_dir, args.train_pairs, swap_target=args.swap_target
    )
    test_pairs_all = [Pair(**r) for r in json.loads(args.test_pairs.read_text(encoding="utf-8"))]
    test_patients = {patient_of(p) for p in test_pairs_all}
    sub_all = [Pair(**r) for r in json.loads(args.subset_test_pairs.read_text(encoding="utf-8"))]
    sub_idx = select_patient_complete_subset(sub_all, args.target_n, seed=args.seed)
    subset_test_patients = {patient_of(sub_all[i]) for i in sub_idx}

    train_pairs_filtered = [p for p in train_pairs_all if patient_of(p) not in test_patients]
    if len(train_pairs_filtered) != len(train_pairs_all):
        raise AssertionError("Raw train pairs file contains held-out MIMIC-CXR test patients!")

    train_split, val_split, train_pats, val_pats = split_train_val_patients(
        train_pairs_filtered, val_fraction=args.val_fraction, seed=args.seed
    )
    mimic_audit = assert_patient_disjoint(
        train_pats,
        test_patients,
        val_pats,
        subset_test_patients=subset_test_patients,
    )
    replay_pool, replay_audit = load_strict_disjoint_vqa_replay(
        n_vqarad=args.n_replay_vqarad,
        n_slake=args.n_replay_slake,
        seed=args.seed,
    )
    print(f"[g11:train] MIMIC disjoint PASS: {mimic_audit}", flush=True)
    print(f"[g11:train] VQA replay disjoint PASS: {replay_audit}", flush=True)

    done_flag = save_dir / ".train_done"
    final_dir = save_dir / "adapter_final"
    if done_flag.is_file() and final_dir.is_dir() and not args.overwrite:
        print(f"[g11:train] {done_flag} exists, skipping training", flush=True)
        return final_dir, mimic_audit, replay_audit

    cf_pairs = build_balanced_counterfactual_pairs(
        train_split,
        max_pairs=args.max_train_pairs,
        changed_ratio=0.5,
        seed=args.seed,
        same_patient_only=True,
    )
    val_cf = (
        build_balanced_counterfactual_pairs(
            val_split,
            max_pairs=args.val_eval_n,
            changed_ratio=0.5,
            seed=args.seed + 1,
            same_patient_only=True,
        )
        if val_split
        else []
    )

    model, processor, tokenizer, pad_id, _, device = load_base_medgemma(
        model_id, revision, "none"
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    ckpt_dir = save_dir / "checkpoint_latest"
    state_path = save_dir / "train_state.json"
    start_step = 0
    history: list[dict] = []

    if ckpt_dir.is_dir() and state_path.is_file() and not args.overwrite:
        st = json.loads(state_path.read_text(encoding="utf-8"))
        start_step = int(st.get("completed_steps", 0))
        history = list(st.get("history", []))
        model, backend = load_lora_adapter(model, ckpt_dir)
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)
        print(f"[g11:train] Resumed from step {start_step} (backend={backend})", flush=True)
    else:
        model, backend = apply_lora_adapter(
            model,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            prefer_peft=True,
        )
        print(f"[g11:train] Fresh LoRA initialized (backend={backend})", flush=True)

    yes_fam = family_token_ids(tokenizer, YES_FAMILY)
    no_fam = family_token_ids(tokenizer, NO_FAMILY)
    yes_ids = torch.tensor(list(yes_fam.values()), device=device)
    no_ids = torch.tensor(list(no_fam.values()), device=device)
    yes_tok_id = int(yes_fam.get("Yes", next(iter(yes_fam.values()))))
    no_tok_id = int(no_fam.get("No", next(iter(no_fam.values()))))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_steps = len(cf_pairs)
    replay_every = max(1, total_steps // max(1, len(replay_pool)))

    val_history: list[dict] = []
    if val_cf and start_step == 0:
        base_val = _eval_val_pairs(model, processor, val_cf, yes_ids, no_ids, pad_id, device)
        base_val["step"] = 0
        val_history.append(base_val)
        print(f"[g11:val:base] {base_val}", flush=True)

    adapter_meta = {
        "model": model_id,
        "revision": revision,
        "backend": backend,
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "target_modules": list(LORA_TARGET_MODULES),
        "disjoint_audit": mimic_audit,
        "replay_audit": replay_audit,
        "n_train_cf_pairs": len(cf_pairs),
        "replay_weight": args.replay_weight,
        "replay_every": replay_every,
        "seed": args.seed,
        "swap_target": args.swap_target,
    }

    rng_ep = random.Random(args.seed)
    order = list(range(len(cf_pairs)))
    rng_ep.shuffle(order)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    replay_idx = 0

    for step_idx, pair_idx in enumerate(order, start=1):
        if step_idx <= start_step:
            if step_idx % replay_every == 0:
                replay_idx += 1
            continue

        rec = cf_pairs[pair_idx]
        img_c = default_image_loader(rec["concordant_image_id"])
        img_d = default_image_loader(rec["discordant_image_id"])
        q_text = f"Report: {rec['report']}\n\nQuestion: {rec['question']} {ANSWER_INSTRUCTION}"

        in_c = processor.apply_chat_template(
            messages_for(img_c, q_text),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        in_d = processor.apply_chat_template(
            messages_for(img_d, q_text),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        batched, _ = _collate_left_pad([in_c, in_d], pad_id, device, model.dtype)
        out = model(**batched)
        last_logits = out.logits[:, -1, :]
        y_c = torch.tensor([1 if rec["answer"] == "yes" else 0], device=device)
        y_d = torch.tensor([1 if rec["discordant_answer"] == "yes" else 0], device=device)

        loss, sft_l, ctr_l = counterfactual_contrastive_loss(
            last_logits[0:1],
            last_logits[1:2],
            y_c,
            y_d,
            yes_ids,
            no_ids,
            contrastive_weight=args.contrastive_weight,
            margin_target=args.margin_target,
            conflict_sft_weight=args.conflict_sft_weight,
            yes_tok_id=yes_tok_id,
            no_tok_id=no_tok_id,
        )
        (loss / max(1, args.grad_accum)).backward()

        rep_val = None
        if step_idx % replay_every == 0 and replay_pool:
            r_item = replay_pool[replay_idx % len(replay_pool)]
            replay_idx += 1
            r_loss = replay_sft_loss(model, processor, r_item, pad_id, device)
            if r_loss is not None and torch.isfinite(r_loss):
                (args.replay_weight * r_loss / max(1, args.grad_accum)).backward()
                rep_val = float(r_loss.detach().item())

        if step_idx % args.grad_accum == 0 or step_idx == total_steps:
            opt_step = step_idx / max(1, args.grad_accum)
            opt_total = max(1.0, total_steps / max(1, args.grad_accum))
            warmup = max(1.0, 0.05 * opt_total)
            if opt_step <= warmup:
                lr_scale = opt_step / warmup
            else:
                prog = min(1.0, (opt_step - warmup) / max(1.0, opt_total - warmup))
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * lr_scale
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        history.append(
            {
                "step": step_idx,
                "loss": float(loss.detach().item()),
                "sft_loss": float(sft_l.item()),
                "contrast_loss": float(ctr_l.item()),
                "replay_loss": rep_val,
            }
        )

        if step_idx % args.checkpoint_every == 0 or step_idx == total_steps or guard.triggered:
            if val_cf and step_idx % 500 == 0 and step_idx < total_steps:
                mid_val = _eval_val_pairs(model, processor, val_cf, yes_ids, no_ids, pad_id, device)
                mid_val["step"] = step_idx
                val_history.append(mid_val)
                print(f"[g11:val:step{step_idx}] {mid_val}", flush=True)
            save_lora_adapter(model, backend, ckpt_dir, adapter_meta)
            write_safe_json(
                state_path,
                {
                    "completed_steps": step_idx,
                    "total_steps": total_steps,
                    "replay_steps": replay_idx,
                    "elapsed_seconds": time.time() - t0,
                    "disjoint_audit": mimic_audit,
                    "replay_audit": replay_audit,
                    "val_history": val_history,
                    "history": history[-200:],
                },
                context="g11:train_state",
            )
            recent_rep = [h["replay_loss"] for h in history[-40:] if h["replay_loss"] is not None]
            rep_mean = sum(recent_rep) / len(recent_rep) if recent_rep else 0.0
            print(
                f"  [g11:train] step={step_idx}/{total_steps} loss={history[-1]['loss']:.4f} "
                f"replay_avg={rep_mean:.4f} (replay_steps={replay_idx})",
                flush=True,
            )
            if guard.triggered:
                print("[g11:train] Exiting cleanly on SIGUSR1 after checkpoint", flush=True)
                raise SystemExit(0)

    if val_cf:
        val_summary = _eval_val_pairs(model, processor, val_cf, yes_ids, no_ids, pad_id, device)
        val_summary["step"] = total_steps
        val_summary["history"] = val_history + [dict(val_summary)]
        write_safe_json(save_dir / "val_metrics.json", val_summary, context="g11:val_metrics")

    save_lora_adapter(model, backend, final_dir, adapter_meta)
    done_flag.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    print(f"[g11:train] Saved final adapter -> {final_dir}", flush=True)
    del model
    torch.cuda.empty_cache()
    return final_dir, mimic_audit, replay_audit



def _sanitize_finite(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_finite(v) for v in obj]
    return obj


def summarize_mimic_arms(
    full_rows: list[dict],
    nr_rows: list[dict],
    *,
    swapped_labels: list[str],
    n_boot: int,
    seed: int,
) -> dict:
    """Patient-cluster bootstrap summary matching Wave 5A MIT-6 schema.

    ``swapped_labels`` is the label of the swapped image for each row of ``full_rows``: the
    asked finding's label of the swapped study (``asked_labels_by_row``). The
    ``discordant_answer`` stored on the rows is not read.
    """
    if len(swapped_labels) != len(full_rows):
        raise ValueError("swapped_labels must have one entry per row of full_rows")
    pats = np.array([r["patient"] for r in full_rows])
    ac = np.array([r["answer"] for r in full_rows], dtype=object)
    ad = np.array(swapped_labels, dtype=object)
    boot = PatientBoot(pats, n_boot, seed)
    out: dict = {
        "n_trials": len(full_rows),
        "n_patients": int(len(np.unique(pats))),
        "readouts": {},
    }
    for readout in ("generated", "family"):
        fc = np.array([r["concordant"][readout] for r in full_rows], dtype=object)
        fd = np.array([r["discordant"][readout] for r in full_rows], dtype=object)
        nc = np.array([r["concordant"][readout] for r in nr_rows], dtype=object)
        nd = np.array([r["discordant"][readout] for r in nr_rows], dtype=object)
        ff = (fc != fd) & np.not_equal(fc, None) & np.not_equal(fd, None)
        nf = (nc != nd) & np.not_equal(nc, None) & np.not_equal(nd, None)
        out["readouts"][readout] = {
            "full": _boot_metrics(boot, fc, fd, ac, ad, ff, nf),
            "no_report": _boot_metrics(boot, nc, nd, ac, ad, ff, nf),
        }
    return _sanitize_finite(out)


def evaluate_replay_mit6(
    args: argparse.Namespace,
    lora_dir: Path,
    mimic_audit: dict,
    replay_audit: dict,
    guard: PreemptGuard,
) -> dict:
    """Evaluate MIT-6-Replay across MIMIC 6f, IU X-Ray, VQA-RAD, SLAKE, P4.1, and P4.2a."""
    import torch

    model_id, revision = resolve_model_spec(args.model)
    eval_dir = args.save_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    model, processor, tokenizer, pad_id, eos_ids, device = load_base_medgemma(
        model_id, revision, "none"
    )
    model, _ = load_lora_adapter(model, lora_dir)
    model.eval()

    yes_fam = family_token_ids(tokenizer, YES_FAMILY)
    no_fam = family_token_ids(tokenizer, NO_FAMILY)
    yes_ids = torch.tensor(list(yes_fam.values()), device=device)
    no_ids = torch.tensor(list(no_fam.values()), device=device)

    # 1. Held-out MIMIC-CXR 6f (3,618 trials, 62 patients)
    mimic_dir = eval_dir / "mimic_6f"
    mimic_dir.mkdir(parents=True, exist_ok=True)
    sub_all = [Pair(**r) for r in json.loads(args.subset_test_pairs.read_text(encoding="utf-8"))]
    sub_idx = select_patient_complete_subset(sub_all, args.target_n, seed=args.seed)
    sub_case_ids = {sub_all[i].case_id for i in sub_idx}

    mimic_arm_records: dict[str, list[dict]] = {"full": [], "no_report": []}
    for f in FINDINGS_6:
        fp = args.pairs_dir / f"mimic_test_{f}.json"
        pairs_f = load_pairs(fp, f, manifest_beside(args.pairs_dir, "test"))
        idx_f = [i for i, p in enumerate(pairs_f) if p.case_id in sub_case_ids]
        for arm in ("full", "no_report"):
            out_f = mimic_dir / f"{f}_{arm}.json"
            eval_pair_set(
                pairs_f,
                idx_f,
                arm,
                f"g11_{args.model}_{f}_{arm}",
                out_f,
                model,
                processor,
                tokenizer,
                yes_ids,
                no_ids,
                eos_ids,
                pad_id,
                device,
                model_id=model_id,
                revision=revision,
                batch_size=args.pair_batch_size,
                max_new_tokens=6,
                checkpoint_every=64,
                overwrite=args.overwrite,
                guard=guard,
                finding_name=f,
                is_iuxray=False,
            )
            mimic_arm_records[arm].extend(json.loads(out_f.read_text(encoding="utf-8"))["per_case"])

    mimic_summary = summarize_mimic_arms(
        mimic_arm_records["full"],
        mimic_arm_records["no_report"],
        swapped_labels=asked_labels_by_row(mimic_arm_records["full"], args.pairs_dir),
        n_boot=args.n_boot,
        seed=args.seed,
    )

    # 2. Zero-shot IU X-Ray (3,900 trials)
    iu_dir = eval_dir / "iuxray"
    iu_dir.mkdir(parents=True, exist_ok=True)
    iu_pairs = [Pair(**r) for r in json.loads(args.iuxray_pairs.read_text(encoding="utf-8"))]
    iu_idx = list(range(len(iu_pairs)))
    for arm in ("full", "no_report"):
        eval_pair_set(
            iu_pairs,
            iu_idx,
            arm,
            f"g11_{args.model}_iuxray_{arm}",
            iu_dir / f"{arm}.json",
            model,
            processor,
            tokenizer,
            yes_ids,
            no_ids,
            eos_ids,
            pad_id,
            device,
            model_id=model_id,
            revision=revision,
            batch_size=args.pair_batch_size,
            max_new_tokens=6,
            checkpoint_every=128,
            overwrite=args.overwrite,
            guard=guard,
            finding_name="iuxray",
            is_iuxray=True,
        )
    iu_summary = _summarize_iuxray(iu_dir, n_boot=args.n_boot, seed=args.seed)

    # 3. Held-out VQA-RAD test (n=451) & SLAKE English test (n=1,061)
    g1_cache_dir = ROOT / f"work/modalens-runs/wave6/g1_antiforgetting_{args.model}"
    vr_items = load_vqarad_test()
    sl_items = load_slake_en_test()

    vr_rep = run_vqa_dataset(
        name="vqarad",
        tag=f"replay_{args.model}",
        items=vr_items,
        model=model,
        processor=processor,
        batch_size=args.vqa_batch_size,
        out_path=eval_dir / "vqarad_replay.json",
    )
    sl_rep = run_vqa_dataset(
        name="slake",
        tag=f"replay_{args.model}",
        items=sl_items,
        model=model,
        processor=processor,
        batch_size=args.vqa_batch_size,
        out_path=eval_dir / "slake_replay.json",
    )

    vr_base = json.loads((g1_cache_dir / "vqarad_base.json").read_text(encoding="utf-8"))["items"]
    sl_base = json.loads((g1_cache_dir / "slake_base.json").read_text(encoding="utf-8"))["items"]
    vr_zero = json.loads((g1_cache_dir / "vqarad_mit6.json").read_text(encoding="utf-8"))["items"]
    sl_zero = json.loads((g1_cache_dir / "slake_mit6.json").read_text(encoding="utf-8"))["items"]

    vqa_summary = {
        "vqarad_vs_base": score_vqa_pair(vr_base, vr_rep, n_boot=args.n_boot, seed=args.seed),
        "vqarad_vs_zero_replay_mit6": score_vqa_pair(
            vr_zero, vr_rep, n_boot=args.n_boot, seed=args.seed
        ),
        "slake_en_vs_base": score_vqa_pair(sl_base, sl_rep, n_boot=args.n_boot, seed=args.seed),
        "slake_en_vs_zero_replay_mit6": score_vqa_pair(
            sl_zero, sl_rep, n_boot=args.n_boot, seed=args.seed
        ),
    }

    # 4. Zero-shot Non-Binary CXR: P4.1 Open-Ended (n=400) & P4.2a 4-Way Laterality (n=400)
    all_test_pairs = [Pair(**r) for r in json.loads(args.test_pairs.read_text(encoding="utf-8"))]
    p41_pairs, _ = stratified_subsample(all_test_pairs, 400, args.seed, 0.75)

    p41_res = run_p41_arms(
        tag="replay",
        pairs=p41_pairs,
        arms=["prior_report", "no_report"],
        model=model,
        processor=processor,
        batch_size=args.p41_batch_size,
        out_dir=eval_dir,
    )
    chex: dict[tuple[str, str], dict[str, int]] = {}
    need_keys = set()
    pair_keys: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
    for p in p41_pairs:
        mo = STUDY_RE.search(p.concordant_image_id).group(1).split("/")
        ms = STUDY_RE.search(p.discordant_image_id).group(1).split("/")
        ko = (mo[1][1:], mo[2][1:])
        ks = (ms[1][1:], ms[2][1:])
        need_keys.update([ko, ks])
        pair_keys[pseudonymize_id(p.case_id, "case")] = (ko, ks)
    with gzip.open(CHEXPERT_CSV_GZ, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            k = (row["subject_id"], row["study_id"])
            if k in need_keys:
                chex[k] = {fn: (1 if row[fn] == "1.0" else 0) for fn in FINDINGS_13}
    p41_summary = {
        arm: score_p41_cases(p41_res[arm], pair_keys, chex, n_boot=args.n_boot, seed=args.seed)
        for arm in ("prior_report", "no_report")
    }

    p42a_res, p42b_res = run_p42_tasks(
        tag="replay",
        model=model,
        processor=processor,
        batch_size=args.vqa_batch_size,
        out_dir=eval_dir,
        limit=None,
    )
    p42a_summary = {
        arm: score_p42a_cases(p42a_res[arm], n_boot=args.n_boot, seed=args.seed)
        for arm in p42a_res
    }
    p42b_summary = score_p42b_cases(p42b_res, n_boot=args.n_boot, seed=args.seed)

    summary = {
        "model_key": args.model,
        "model_id": model_id,
        "revision": revision,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "disjoint_audit": mimic_audit,
        "replay_audit": replay_audit,
        "replay_config": {
            "n_cf_pairs": args.max_train_pairs,
            "n_replay_vqarad": args.n_replay_vqarad,
            "n_replay_slake": args.n_replay_slake,
            "replay_weight": args.replay_weight,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lr": args.lr,
        },
        "mimic_6f": mimic_summary,
        "iuxray_3900": iu_summary,
        "general_vqa_retention": vqa_summary,
        "nonbinary_p41_openended": p41_summary,
        "nonbinary_p42a_laterality": p42a_summary,
        "nonbinary_p42b_contradiction": p42b_summary,
    }
    write_strict_json(eval_dir / "summary.json", summary, context="g11:eval_summary")
    return summary


def extract_top_metrics(summary: dict) -> dict[str, float | None]:
    m_full = summary["mimic_6f"]["readouts"]["generated"]["full"]
    m_nr = summary["mimic_6f"]["readouts"]["generated"]["no_report"]
    iu_gen = summary["iuxray_3900"]["generated"]
    vr = summary["general_vqa_retention"]["vqarad_vs_base"]
    sl = summary["general_vqa_retention"]["slake_en_vs_base"]
    return {
        "mimic_6f_full_flip": m_full["flip_rate"]["point"],
        "mimic_6f_full_chg_disc_acc": m_full["changed_label_discordant_accuracy"]["point"],
        "mimic_6f_full_conc_bal_acc": m_full["concordant_balanced_accuracy"]["point"],
        "mimic_6f_noreport_flip": m_nr["flip_rate"]["point"],
        "iuxray_full_flip": iu_gen["full_flip_rate"]["point"],
        "iuxray_noreport_flip": iu_gen["no_report_flip_rate"]["point"],
        "vqarad_closed_acc": vr["closed_accuracy"]["mit6"]["point"],
        "vqarad_open_f1": vr["open_token_f1"]["mit6"]["point"],
        "slake_closed_acc": sl["closed_accuracy"]["mit6"]["point"],
        "slake_open_f1": sl["open_token_f1"]["mit6"]["point"],
    }


def format_tables_tex(summary: dict) -> str:
    m_full = summary["mimic_6f"]["readouts"]["generated"]["full"]
    m_nr = summary["mimic_6f"]["readouts"]["generated"]["no_report"]
    iu = summary["iuxray_3900"]["generated"]
    vr = summary["general_vqa_retention"]["vqarad_vs_base"]
    sl = summary["general_vqa_retention"]["slake_en_vs_base"]
    return (
        "% Wave 7 G11 Multi-Task Replay MIT-6 LoRA summary\n"
        f"% Model: {summary['model_id']} (replay={summary['replay_audit']['total_replay_items']})\n"
        f"% MIMIC 6f +R flip={100*m_full['flip_rate']['point']:.2f}% "
        f"chg_disc={100*m_full['changed_label_discordant_accuracy']['point']:.2f}% "
        f"conc_bal={100*m_full['concordant_balanced_accuracy']['point']:.2f}%\n"
        f"% MIMIC 6f -R flip={100*m_nr['flip_rate']['point']:.2f}%\n"
        f"% IU X-Ray +R={100*iu['full_flip_rate']['point']:.2f}% "
        f"-R={100*iu['no_report_flip_rate']['point']:.2f}%\n"
        f"% VQA-RAD closed={100*vr['closed_accuracy']['mit6']['point']:.2f}% "
        f"(base={100*vr['closed_accuracy']['base']['point']:.2f}%) "
        f"open_f1={100*vr['open_token_f1']['mit6']['point']:.2f}%\n"
        f"% SLAKE-en closed={100*sl['closed_accuracy']['mit6']['point']:.2f}% "
        f"(base={100*sl['closed_accuracy']['base']['point']:.2f}%) "
        f"open_f1={100*sl['open_token_f1']['mit6']['point']:.2f}%\n"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["4b", "27b"], required=True)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--train-pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_train.json")
    ap.add_argument("--test-pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument("--subset-test-pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument("--iuxray-pairs", type=Path, default=ROOT / "work/modalens-runs/iu-xray/pairs/iuxray.json")
    ap.add_argument("--target-n", type=int, default=603)
    ap.add_argument(
        "--swap-target", choices=SWAP_TARGETS, default=DEFAULT_SWAP_TARGET,
        help="training target for the swapped image: asked-finding (default) or pair-flag, the "
             "value stored in the pairs files (reproduces adapters trained before 2026-12-09)",
    )
    ap.add_argument("--max-train-pairs", type=int, default=2000)
    ap.add_argument("--n-replay-vqarad", type=int, default=250)
    ap.add_argument("--n-replay-slake", type=int, default=250)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--val-eval-n", type=int, default=60)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--contrastive-weight", type=float, default=1.0)
    ap.add_argument("--conflict-sft-weight", type=float, default=2.0)
    ap.add_argument("--margin-target", type=float, default=2.0)
    ap.add_argument("--checkpoint-every", type=int, default=200)
    ap.add_argument("--pair-batch-size", type=int, default=16)
    ap.add_argument("--vqa-batch-size", type=int, default=16)
    ap.add_argument("--p41-batch-size", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD GPU, bf16")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--record-tag", type=str, default=None)
    args = ap.parse_args(argv)

    started = datetime.now(timezone.utc)
    guard = PreemptGuard()
    lora_dir, mimic_audit, replay_audit = train_replay_mit6(args, guard)
    summary = evaluate_replay_mit6(args, lora_dir, mimic_audit, replay_audit, guard)

    tag = args.record_tag or f"w7-g11-replay-mit6-mg{args.model}"
    model_id, revision = resolve_model_spec(args.model)
    rec_dir = write_schema_valid_record(
        dataset_subdir="mimic-cxr",
        slug=tag,
        task="wave7_g11_replay_mit6",
        command=["python", "scripts/run_wave7_g11_replay_mit6.py", *sys.argv[1:]],
        model_name=model_id,
        model_revision=revision,
        readout="generated_explicit_yesno_and_vqa",
        prompt_version="mit6_v1_plus_20pct_disjoint_vqa_replay",
        answer_labels=["yes", "no"],
        dataset_name="mimic-cxr+iuxray+vqarad+slake",
        dataset_source="ORCD shared MIMIC-CXR, Open-i IU X-Ray, VQA-RAD, SLAKE",
        manifest_sha256=sha256_file(args.test_pairs),
        pairs_sha256=sha256_file(args.test_pairs),
        n_cases=3618,
        seed=args.seed,
        split_policy="patient_disjoint_mimic_and_image_disjoint_vqarad_slake",
        hardware_note=args.hardware_note,
        summary_payload=summary,
        tables_tex=format_tables_tex(summary),
        top_metrics=extract_top_metrics(summary),
        limitations=[
            "Replay pool strictly excludes all 203 VQA-RAD test images and 96 SLAKE test images.",
            "Report-derived CheXpert labels bound clinical correctness claims.",
        ],
        started_at=started,
    )
    print(f"[g11] Committed schema-valid record -> {rec_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
