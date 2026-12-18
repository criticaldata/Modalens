#!/usr/bin/env python3
"""Wave 6 G2: MIT-6 Training Ablations, Unseen-Finding Transfer, and Multi-Seed on MedGemma-4B.

All arms enforce the exact 4,643 train / 516 val / 293 test patient-disjoint split (0 overlap)
and identical LoRA hyperparameters (r=16, alpha=32, lr=1e-4, grad_accum=8, 2,000 pairs, 1 epoch):
  (a) concordant_only    : 2,000 matched concordant pairs only (SFT, no discordant conflicts)
  (b) report_dropout     : 2,000 matched concordant pairs with 50% report dropout (no conflicts)
  (c) leave_findings_out : full MIT-6 trained on 7 findings, tested zero-shot on 6 unseen findings
  (d) seed1, seed2       : full MIT-6 multi-seed stability (alongside Wave 5A seed0)

The swapped image's label, for training and evaluation, is the asked finding's label of the
swapped study (modalens.datasets.mimic_cxr.substitute_asked_label, through
scripts/asked_label.py). ``--swap-target pair-flag`` trains on the value stored in the pairs
files instead, a pair-level change flag in files built before 2026-12-09; it exists only to
reproduce the committed arms. See scripts/run_wave5a_mit6_lora.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.render import default_image_loader, messages_for
from modalens.schema import Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_modality_ablation import (
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    finding_of,
)
from scripts.asked_label import (
    DEFAULT_SWAP_TARGET,
    SWAP_TARGETS,
    asked_labels_by_row,
    load_pairs,
    manifest_beside,
)
from scripts.run_wave3_p22_chexagent import _boot_metrics
from scripts.run_wave3_p22_qwen import FINDINGS_6, select_patient_complete_subset
from scripts.run_wave5a_mit6_lora import (
    ANSWER_INSTRUCTION,
    LORA_TARGET_MODULES,
    PreemptGuard,
    _collate_left_pad,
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
)
from scripts.summarize_asked_finding_rescoring import PatientBoot
from scripts.wave6_gpu_common import (
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

ALL_ARMS = ("concordant_only", "report_dropout", "leave_findings_out", "seed1", "seed2")
HELD_OUT_6 = set(FINDINGS_6)  # atelectasis, cardiomegaly, edema, lung_opacity, pleural_effusion, support_devices
TRAIN_7_FINDINGS = [
    "consolidation",
    "enlarged_cardiomediastinum",
    "fracture",
    "lung_lesion",
    "pleural_other",
    "pneumonia",
    "pneumothorax",
]
WAVE5_SEED0_SUMMARY = (
    ROOT
    / "results/mimic-cxr/20261203T131516Z-mimic-cxr-w5a-mit6-mg4b-4297642e-seed0/metrics/summary.json"
)


def _norm_finding(p: Pair) -> str:
    return finding_of(p).strip().lower().replace(" ", "_")


def build_concordant_only_pairs(train_split: list[Pair], max_pairs: int, seed: int) -> list[dict]:
    eligible = [
        p
        for p in train_split
        if p.answer in ("yes", "no")
        and p.question
        and "any acute cardiopulmonary" not in (p.question or "").lower()
        and p.swap_source == "same_patient"
    ]
    rng = random.Random(seed)
    pos = [p for p in eligible if p.answer == "yes"]
    neg = [p for p in eligible if p.answer == "no"]
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = max_pairs // 2
    sel = pos[:half] + neg[: max_pairs - half]
    rng.shuffle(sel)
    return [
        {
            "case_id": p.case_id,
            "report": p.report,
            "question": p.question,
            "concordant_image_id": p.concordant_image_id,
            "answer": p.answer,
        }
        for p in sel
    ]


def train_and_eval_arm(
    *,
    arm: str,
    train_split: list[Pair],
    disjoint_audit: dict,
    pairs_dir: Path,
    iuxray_pairs_path: Path,
    work_dir: Path,
    guard: PreemptGuard,
    limit: int | None = None,
    swap_target: str = DEFAULT_SWAP_TARGET,
) -> Path:
    import torch
    import torch.nn.functional as F

    arm_dir = work_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    eval_done = arm_dir / ".eval_done"
    if eval_done.is_file():
        print(f"[g2:{arm}] Already complete (.eval_done exists), skipping", flush=True)
        return arm_dir

    train_seed = 1 if arm == "seed1" else (2 if arm == "seed2" else 0)
    random.seed(train_seed)
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)

    model_id, revision = resolve_model_spec("4b")
    model, processor, tokenizer, pad_id, eos_ids, device = load_base_medgemma(model_id, revision, "cuda")
    yes_fam = family_token_ids(tokenizer, YES_FAMILY)
    no_fam = family_token_ids(tokenizer, NO_FAMILY)
    yes_ids = torch.tensor(list(yes_fam.values()), device=device)
    no_ids = torch.tensor(list(no_fam.values()), device=device)
    yes_tok_id = int(yes_fam.get("Yes", next(iter(yes_fam.values()))))
    no_tok_id = int(no_fam.get("No", next(iter(no_fam.values()))))

    adapter_dir = arm_dir / "adapter_final"
    train_done = arm_dir / ".train_done"

    if not train_done.is_file():
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        ckpt_dir = arm_dir / "checkpoint_latest"
        state_path = arm_dir / "train_state.json"
        start_step = 0
        if ckpt_dir.is_dir() and state_path.is_file():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            start_step = int(st.get("completed_steps", 0))
            model, backend = load_lora_adapter(model, ckpt_dir)
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.requires_grad_(True)
            print(f"[g2:{arm}] Resumed from step {start_step}", flush=True)
        else:
            model, backend = apply_lora_adapter(
                model, r=16, alpha=32, dropout=0.05, target_modules=LORA_TARGET_MODULES, prefer_peft=True
            )
            print(f"[g2:{arm}] Initialized fresh LoRA (backend={backend}, seed={train_seed})", flush=True)

        max_pairs = 2000 if limit is None else min(limit, 2000)
        grad_accum = 8
        lr = 1e-4

        if arm in ("concordant_only", "report_dropout"):
            train_items = build_concordant_only_pairs(train_split, max_pairs=max_pairs, seed=train_seed)
            extra_meta = {"mode": arm, "n_train_items": len(train_items), "report_dropout_p": 0.5 if arm == "report_dropout" else 0.0}
        elif arm == "leave_findings_out":
            train7 = [p for p in train_split if _norm_finding(p) not in HELD_OUT_6]
            seen_findings = sorted({_norm_finding(p) for p in train7})
            overlap_f = set(seen_findings) & HELD_OUT_6
            if overlap_f:
                raise AssertionError(f"Leave-findings-out leakage: {overlap_f}")
            train_items = build_balanced_counterfactual_pairs(
                train7, max_pairs=max_pairs, changed_ratio=0.5, seed=train_seed, same_patient_only=True
            )
            extra_meta = {
                "mode": arm,
                "train_findings": seen_findings,
                "unseen_eval_findings": list(FINDINGS_6),
                "n_train_cf_pairs": len(train_items),
            }
        else:
            train_items = build_balanced_counterfactual_pairs(
                train_split, max_pairs=max_pairs, changed_ratio=0.5, seed=train_seed, same_patient_only=True
            )
            extra_meta = {"mode": arm, "n_train_cf_pairs": len(train_items)}

        adapter_meta = {
            "arm": arm,
            "model": model_id,
            "revision": revision,
            "backend": backend,
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": list(LORA_TARGET_MODULES),
            "disjoint_audit": disjoint_audit,
            "train_seed": train_seed,
            "swap_target": swap_target,
            **extra_meta,
        }

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        total_steps = len(train_items)
        rng_ep = random.Random(train_seed)
        order = list(range(total_steps))
        rng_ep.shuffle(order)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        loss_acc = 0.0

        for step_idx, idx in enumerate(order, start=1):
            if step_idx <= start_step:
                continue
            rec = train_items[idx]
            if arm in ("concordant_only", "report_dropout"):
                img_c = default_image_loader(rec["concordant_image_id"])
                drop_r = (arm == "report_dropout") and (rng_ep.random() < 0.5)
                q_text = (
                    f"Question: {rec['question']} {ANSWER_INSTRUCTION}"
                    if drop_r
                    else f"Report: {rec['report']}\n\nQuestion: {rec['question']} {ANSWER_INSTRUCTION}"
                )
                in_c = processor.apply_chat_template(
                    messages_for(img_c, q_text),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                batched, _ = _collate_left_pad([in_c], pad_id, device, model.dtype)
                out = model(**batched)
                last_logits = out.logits[:, -1, :].float()
                target_tok = torch.tensor(
                    [yes_tok_id if rec["answer"] == "yes" else no_tok_id], device=device, dtype=torch.long
                )
                loss = F.cross_entropy(last_logits, target_tok)
            else:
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
                loss, _, _ = counterfactual_contrastive_loss(
                    last_logits[0:1],
                    last_logits[1:2],
                    y_c,
                    y_d,
                    yes_ids,
                    no_ids,
                    contrastive_weight=1.5,
                    margin_target=2.5,
                    conflict_sft_weight=2.5,
                    yes_tok_id=yes_tok_id,
                    no_tok_id=no_tok_id,
                )

            (loss / grad_accum).backward()
            loss_acc += float(loss.detach().cpu())

            if step_idx % grad_accum == 0 or step_idx == total_steps:
                opt_step = step_idx / grad_accum
                opt_total = max(1.0, total_steps / grad_accum)
                warmup = max(1.0, 0.05 * opt_total)
                if opt_step < warmup:
                    cur_lr = lr * (opt_step / warmup)
                else:
                    prog = min(1.0, (opt_step - warmup) / max(1.0, opt_total - warmup))
                    cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step_idx % 200 == 0 or step_idx == total_steps or guard.triggered:
                save_lora_adapter(model, backend, ckpt_dir, adapter_meta)
                write_strict_json(
                    state_path,
                    {"completed_steps": step_idx, "total_steps": total_steps, "avg_loss": loss_acc / max(1, step_idx - start_step)},
                    context=f"g2:{arm}:state",
                )
                print(
                    f"[g2:{arm}] step {step_idx}/{total_steps} avg_loss={loss_acc / max(1, step_idx - start_step):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
                if guard.triggered:
                    raise SystemExit(0)

        save_lora_adapter(model, backend, adapter_dir, adapter_meta)
        train_done.write_text("done\n", encoding="utf-8")
        print(f"[g2:{arm}] Training complete -> {adapter_dir}", flush=True)
    else:
        model, backend = load_lora_adapter(model, adapter_dir)
        print(f"[g2:{arm}] Loaded trained adapter ({backend}) from {adapter_dir}", flush=True)

    # Evaluate on exact 6f held-out MIMIC-CXR (3,618 trials, 62 patients) + IU X-Ray (3,900 trials)
    model.eval()
    model.config.use_cache = True
    eval_mimic_dir = arm_dir / "eval_mimic"
    ref_all = [Pair(**r) for r in json.loads((pairs_dir / f"mimic_test_{FINDINGS_6[0]}.json").read_text(encoding="utf-8"))]
    sub_idx = list(range(min(limit, len(ref_all)))) if limit is not None else select_patient_complete_subset(ref_all, 600, seed=0)
    for fn in FINDINGS_6:
        pf = pairs_dir / f"mimic_test_{fn}.json"
        all_p = load_pairs(pf, fn, manifest_beside(pairs_dir, "test"))
        for ev_arm in ("full", "no_report"):
            eval_pair_set(
                all_p,
                sub_idx,
                ev_arm,
                f"g2_{arm}_{fn}",
                eval_mimic_dir / fn / f"{ev_arm}.json",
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
                batch_size=12,
                max_new_tokens=6,
                checkpoint_every=32,
                overwrite=False,
                guard=guard,
                finding_name=fn,
                is_iuxray=False,
            )

    if iuxray_pairs_path.is_file():
        iu_pairs = [Pair(**r) for r in json.loads(iuxray_pairs_path.read_text(encoding="utf-8"))]
        iu_idx = list(range(min(limit, len(iu_pairs)))) if limit is not None else list(range(len(iu_pairs)))
        for ev_arm in ("full", "no_report"):
            eval_pair_set(
                iu_pairs,
                iu_idx,
                ev_arm,
                f"g2_{arm}_iuxray",
                arm_dir / "eval_iuxray" / f"{ev_arm}.json",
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
                batch_size=12,
                max_new_tokens=6,
                checkpoint_every=32,
                overwrite=False,
                guard=guard,
                finding_name="iuxray",
                is_iuxray=True,
            )

    eval_done.write_text("done\n", encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return arm_dir


def summarize_g2(
    work_dir: Path, arms: list[str], n_boot: int, seed: int, hardware_note: str, write_record: bool,
    pairs_dir: Path,
) -> None:
    started = datetime.now(timezone.utc)
    arm_summaries = {}
    for arm in arms:
        arm_dir = work_dir / arm
        meta_path = arm_dir / "adapter_final/mit6_adapter_meta.json"
        if not meta_path.is_file() or not (arm_dir / ".eval_done").is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pooled_by_arm = {}
        for ev_arm in ("full", "no_report"):
            rows = []
            for fn in FINDINGS_6:
                p = arm_dir / "eval_mimic" / fn / f"{ev_arm}.json"
                if p.is_file():
                    rows.extend(json.loads(p.read_text(encoding="utf-8")).get("per_case", []))
            pooled_by_arm[ev_arm] = rows
        if not pooled_by_arm["full"]:
            continue

        full_rows = pooled_by_arm["full"]
        nr_rows = pooled_by_arm.get("no_report") or full_rows
        pats = np.array([r["patient"] for r in full_rows])
        ac = np.array([r["answer"] for r in full_rows], dtype=object)
        # asked-finding label of the swapped study; the stored discordant_answer is not read
        ad = np.array(asked_labels_by_row(full_rows, pairs_dir), dtype=object)
        boot = PatientBoot(pats, n_boot, seed)

        mimic_summary = {}
        for ro in ("generated", "family"):
            fc = np.array([r["concordant"][ro] for r in full_rows], dtype=object)
            fd = np.array([r["discordant"][ro] for r in full_rows], dtype=object)
            nc = np.array([r["concordant"][ro] for r in nr_rows], dtype=object)
            nd = np.array([r["discordant"][ro] for r in nr_rows], dtype=object)
            ff = (fc != fd) & np.not_equal(fc, None) & np.not_equal(fd, None)
            nf = (nc != nd) & np.not_equal(nc, None) & np.not_equal(nd, None)
            mimic_summary[ro] = {
                "mit6_full": _boot_metrics(boot, fc, fd, ac, ad, ff, nf),
                "mit6_no_report": _boot_metrics(boot, nc, nd, ac, ad, ff, nf),
            }

        iu = _summarize_iuxray(arm_dir / "eval_iuxray", n_boot=n_boot, seed=seed)
        arm_summaries[arm] = {
            "adapter_meta": meta,
            "n_trials": len(full_rows),
            "n_patients": len(np.unique(pats)),
            "readouts": mimic_summary,
            "iuxray_zero_shot": iu,
        }

    # Include Wave 5A seed0 reference for multi-seed mean/SD calculation
    seed0_ref = None
    if WAVE5_SEED0_SUMMARY.is_file():
        s0 = json.loads(WAVE5_SEED0_SUMMARY.read_text(encoding="utf-8"))
        seed0_ref = {
            "source_record": WAVE5_SEED0_SUMMARY.parent.parent.name,
            "full_flip": s0["readouts"]["generated"]["mit6_full"]["flip_rate"]["point"],
            "full_conc_bal_acc": s0["readouts"]["generated"]["mit6_full"]["concordant_balanced_accuracy"]["point"],
            "full_chg_disc_acc": s0["readouts"]["generated"]["mit6_full"]["changed_label_discordant_accuracy"]["point"],
            "iuxray_full_flip": s0["iuxray_zero_shot"]["generated"]["full_flip_rate"]["point"],
        }

    multi_seed_stats = None
    if seed0_ref and "seed1" in arm_summaries and "seed2" in arm_summaries:
        s_rows = [seed0_ref]
        for sk in ("seed1", "seed2"):
            g = arm_summaries[sk]["readouts"]["generated"]["mit6_full"]
            iu_g = arm_summaries[sk]["iuxray_zero_shot"]["generated"] if arm_summaries[sk]["iuxray_zero_shot"] else None
            s_rows.append(
                {
                    "source": sk,
                    "full_flip": g["flip_rate"]["point"],
                    "full_conc_bal_acc": g["concordant_balanced_accuracy"]["point"],
                    "full_chg_disc_acc": g["changed_label_discordant_accuracy"]["point"],
                    "iuxray_full_flip": iu_g["full_flip_rate"]["point"] if iu_g else None,
                }
            )
        multi_seed_stats = {}
        for k in ("full_flip", "full_conc_bal_acc", "full_chg_disc_acc", "iuxray_full_flip"):
            vals = [r[k] for r in s_rows if r[k] is not None]
            if vals:
                multi_seed_stats[k] = {
                    "values": vals,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }

    summary = {
        "experiment": "Wave 6 G2 MIT-6 Training Ablations, Unseen-Finding Transfer, and Multi-Seed (MedGemma-4B)",
        "model": resolve_model_spec("4b")[0],
        "revision": resolve_model_spec("4b")[1],
        "n_boot": n_boot,
        "seed": seed,
        "seed0_reference": seed0_ref,
        "arms": arm_summaries,
        "multi_seed_3x_summary": multi_seed_stats,
    }
    write_strict_json(work_dir / "summary.json", summary, context="g2:summary")

    for arm, d in arm_summaries.items():
        g = d["readouts"]["generated"]["mit6_full"]
        iu_f = d["iuxray_zero_shot"]["generated"]["full_flip_rate"]["point"] if d["iuxray_zero_shot"] else float("nan")
        print(
            f"[g2] {arm:20s}: flip={g['flip_rate']['point']*100:5.2f}% | "
            f"chg_disc={g['changed_label_discordant_accuracy']['point']*100:5.2f}% | "
            f"conc_bal={g['concordant_balanced_accuracy']['point']*100:5.2f}% | "
            f"iu_flip={iu_f*100:5.2f}%",
            flush=True,
        )

    if write_record:
        tex_rows = []
        for arm in arms:
            if arm not in arm_summaries:
                continue
            g = arm_summaries[arm]["readouts"]["generated"]["mit6_full"]
            iu_f = arm_summaries[arm]["iuxray_zero_shot"]["generated"]["full_flip_rate"]["point"] if arm_summaries[arm]["iuxray_zero_shot"] else None
            iu_s = f"{iu_f*100:.2f}\\%" if iu_f is not None else "n/a"
            tex_rows.append(
                f"{arm.replace('_', ' ')} & {g['flip_rate']['point']*100:.2f}\\% & "
                f"{g['changed_label_discordant_accuracy']['point']*100:.2f}\\% & "
                f"{g['concordant_balanced_accuracy']['point']*100:.2f}\\% & {iu_s} \\\\"
            )
        tex = (
            "\\begin{tabular}{lcccc}\n\\toprule\n"
            "MedGemma-4B Training Variant & +R Flip & Chg. Disc. Acc & Conc. Bal. Acc & IU X-Ray +R Flip \\\\\n\\midrule\n"
            + "\n".join(tex_rows)
            + "\n\\bottomrule\n\\end{tabular}\n"
        )
        pairs_sha = sha256_file(ROOT / "work/modalens-runs/pairs/mimic_test.json")
        top_m = {"n_arms": len(arm_summaries)}
        for arm, d in arm_summaries.items():
            g = d["readouts"]["generated"]["mit6_full"]
            top_m[f"{arm}_full_flip"] = g["flip_rate"]["point"]
            top_m[f"{arm}_chg_disc_acc"] = g["changed_label_discordant_accuracy"]["point"]
            top_m[f"{arm}_conc_bal_acc"] = g["concordant_balanced_accuracy"]["point"]
        if multi_seed_stats:
            top_m["multi_seed_mean_flip"] = multi_seed_stats["full_flip"]["mean"]
            top_m["multi_seed_sd_flip"] = multi_seed_stats["full_flip"]["sd"]
            top_m["multi_seed_mean_chg_disc"] = multi_seed_stats["full_chg_disc_acc"]["mean"]
            top_m["multi_seed_sd_chg_disc"] = multi_seed_stats["full_chg_disc_acc"]["sd"]

        model_id, revision = resolve_model_spec("4b")
        write_schema_valid_record(
            dataset_subdir="mimic-cxr",
            slug="mimic-cxr-w6-g2-mit6-ablations-mg4b",
            task="Wave 6 G2 MIT-6 Training Ablations (concordant-only SFT, 50% report-dropout SFT, 7->6 leave-findings-out zero-shot transfer, and 3-seed stability) on MedGemma-4B using exact 4,643/516/293 patient-disjoint split.",
            command=["python scripts/run_wave6_gpu_g2_ablations.py --summarize --write-record"],
            model_name=model_id,
            model_revision=revision,
            readout="forced_choice_argmax",
            prompt_version="MIT-6 ablation suite (bf16 LoRA r=16 alpha=32) evaluated on 6f MIMIC-CXR (3,618 trials) + zero-shot IU X-Ray (3,900 trials)",
            answer_labels=["yes", "no"],
            dataset_name="mimic-cxr+iu-xray",
            dataset_source="Patient-disjoint MIMIC-CXR train (4,643 pats) / val (516 pats) / test (293 pats; 6f 3,618 trials) + IU X-Ray (3,900 trials)",
            manifest_sha256=pairs_sha,
            pairs_sha256=pairs_sha,
            n_cases=603,
            seed=seed,
            split_policy="Hard-asserted 0 patient overlap across 4,643 train / 516 val / 293 test patients; leave_findings_out additionally asserts 0 finding overlap between 7 train and 6 test findings.",
            hardware_note=hardware_note,
            summary_payload=summary,
            tables_tex=tex,
            top_metrics=top_m,
            limitations=[
                "Ablations run on MedGemma-4B with identical LoRA rank, sample budget (2,000), and patient-disjoint split to isolate the contribution of counterfactual conflict supervision."
            ],
            input_files=[ROOT / "work/modalens-runs/pairs/mimic_test.json"],
            started_at=started,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ALL_ARMS))
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--iuxray-pairs", type=Path, default=ROOT / "work/modalens-runs/iu-xray/iuxray_pairs.json")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave6/g2_mit6_ablations_4b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA H200 (mit_preemptable), bf16 LoRA r=16 alpha=32")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument(
        "--swap-target", choices=SWAP_TARGETS, default=DEFAULT_SWAP_TARGET,
        help="training target for the swapped image: asked-finding (default) or pair-flag, the "
             "value stored in the pairs files (reproduces arms trained before 2026-12-09)",
    )
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    guard = PreemptGuard()
    guard.install()

    if not args.summarize:
        train_all = load_multifinding_train_pairs(
            args.pairs_dir, args.pairs_dir / "mimic_train.json", swap_target=args.swap_target
        )
        test_all = [Pair(**r) for r in json.loads((args.pairs_dir / "mimic_test.json").read_text(encoding="utf-8"))]
        test_pats = {patient_of(p) for p in test_all}
        train_filt = [p for p in train_all if patient_of(p) not in test_pats]
        if len(train_filt) != len(train_all):
            raise AssertionError("Test patient leaked into train pairs!")
        # Always split_seed=0 for exact 4,643 / 516 / 293 patient-disjoint split!
        train_split, _val_split, train_pats, val_pats = split_train_val_patients(train_filt, val_fraction=0.1, seed=0)
        sub_all = [Pair(**r) for r in json.loads((args.pairs_dir / "mimic_test_atelectasis.json").read_text(encoding="utf-8"))]
        sub_idx = select_patient_complete_subset(sub_all, 600, seed=0)
        sub_pats = {patient_of(sub_all[i]) for i in sub_idx}
        disjoint_audit = assert_patient_disjoint(train_pats, test_pats, val_pats, subset_test_patients=sub_pats)
        print(f"[g2] HARD patient-disjoint audit PASSED: {disjoint_audit}", flush=True)

        for arm in args.arms:
            train_and_eval_arm(
                arm=arm,
                train_split=train_split,
                disjoint_audit=disjoint_audit,
                pairs_dir=args.pairs_dir,
                iuxray_pairs_path=args.iuxray_pairs,
                work_dir=args.work_dir,
                guard=guard,
                limit=args.limit,
                swap_target=args.swap_target,
            )

    if args.summarize or args.write_record:
        summarize_g2(
            args.work_dir, list(ALL_ARMS), args.n_boot, args.seed, args.hardware_note,
            args.write_record, args.pairs_dir,
        )


if __name__ == "__main__":
    main()
