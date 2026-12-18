#!/usr/bin/env python3
"""Wave 6 G7: Cross-Architecture MIT-6 Counterfactual Contrastive LoRA on Qwen3.5-9B (Hopper ONLY).

Trains a bf16 LoRA (r=16, alpha=32) on Qwen/Qwen3.5-9B using the exact 4,643 train / 516 val / 293 test
patient-disjoint MIMIC-CXR split (hard-asserted 0 overlap) and 2,000 4-quadrant balanced counterfactual
pairs (enable_thinking=False), and evaluates Base vs MIT-6 on held-out MIMIC-CXR 6f (3,618 trials,
62 patients) + zero-shot external IU X-Ray (3,900 trials, 300 reports).

The swapped image's label, for training and evaluation, is the asked finding's label of the
swapped study (modalens.datasets.mimic_cxr.substitute_asked_label, through
scripts/asked_label.py). ``--swap-target pair-flag`` trains on the value stored in the pairs
files instead, a pair-level change flag in files built before 2026-12-09; it exists only to
reproduce the committed adapter. See scripts/run_wave5a_mit6_lora.py.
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

from modalens.render import default_image_loader
from modalens.schema import Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
)
from scripts.asked_label import (
    DEFAULT_SWAP_TARGET,
    SWAP_TARGETS,
    asked_labels,
    load_pairs,
    manifest_beside,
    read_pair_rows,
)
from scripts.run_second_family import pseudonymize_id
from scripts.run_wave3_p22_chexagent import _boot_metrics
from scripts.run_wave3_p22_qwen import FINDINGS_6, select_patient_complete_subset
from scripts.run_wave5a_mit6_lora import (
    PreemptGuard,
    _summarize_iuxray,
    apply_lora_adapter,
    assert_patient_disjoint,
    build_balanced_counterfactual_pairs,
    counterfactual_contrastive_loss,
    load_lora_adapter,
    load_multifinding_train_pairs,
    save_lora_adapter,
    split_train_val_patients,
)
from scripts.summarize_asked_finding_rescoring import PatientBoot
from scripts.wave6_gpu_common import (
    scrub_text,
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

QWEN9B_MODEL = "Qwen/Qwen3.5-9B"
QWEN_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _qwen_batch_inputs(processor, imgs: list, prompts: list[str], device):
    msgs = [
        [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": pr}]}]
        for img, pr in zip(imgs, prompts)
    ]
    texts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for m in msgs
    ]
    processor.tokenizer.padding_side = "left"
    inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inp.items()}


def eval_qwen_pair_set(
    *,
    model,
    processor,
    tokenizer,
    yes_ids,
    no_ids,
    pad_id: int,
    device,
    pairs: list[Pair],
    arm: str,
    out_dir: Path,
    pair_batch_size: int,
    guard: PreemptGuard,
    label: str,
) -> Path:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{arm}.json"
    existing: dict[str, dict] = {}
    if out_path.is_file():
        for r in json.loads(out_path.read_text(encoding="utf-8")).get("per_case", []):
            existing[r["case_id"]] = r

    todo = [p for p in pairs if pseudonymize_id(p.case_id, "img") not in existing]
    print(f"[g7:eval:{label}:{arm}] total={len(pairs)} cached={len(existing)} todo={len(todo)}", flush=True)
    if not todo:
        return out_path

    t0 = time.time()
    for s in range(0, len(todo), pair_batch_size):
        chunk = todo[s : s + pair_batch_size]
        imgs = []
        prompts = []
        for p in chunk:
            q_txt = (
                f"Question: {p.question} {ANSWER_INSTRUCTION}"
                if arm == "no_report"
                else f"Report: {p.report}\n\nQuestion: {p.question} {ANSWER_INSTRUCTION}"
            )
            imgs.append(default_image_loader(p.concordant_image_id))
            prompts.append(q_txt)
            imgs.append(default_image_loader(p.discordant_image_id))
            prompts.append(q_txt)

        inp = _qwen_batch_inputs(processor, imgs, prompts, device)
        in_len = inp["input_ids"].shape[1]
        with torch.inference_mode():
            fw = model(**inp, use_cache=False, logits_to_keep=1)
            logits = fw.logits[:, -1, :].float()
            margins = (torch.logsumexp(logits[:, yes_ids], dim=-1) - torch.logsumexp(logits[:, no_ids], dim=-1)).cpu().tolist()
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=pad_id)

        for i, p in enumerate(chunk):
            rc = tokenizer.decode(gen[2 * i, in_len:], skip_special_tokens=True).strip()
            rd = tokenizer.decode(gen[2 * i + 1, in_len:], skip_special_tokens=True).strip()
            cid = pseudonymize_id(p.case_id, "img")
            existing[cid] = {
                "case_id": cid,
                "patient": pseudonymize_id(patient_of(p), "p"),
                "answer": p.answer,
                "discordant_answer": p.discordant_answer,
                "concordant": {
                    "generated": parse_generated_answer(rc),
                    "family": "yes" if margins[2 * i] > 0.0 else "no",
                    "margin": float(margins[2 * i]),
                    "raw": scrub_text(rc),
                },
                "discordant": {
                    "generated": parse_generated_answer(rd),
                    "family": "yes" if margins[2 * i + 1] > 0.0 else "no",
                    "margin": float(margins[2 * i + 1]),
                    "raw": scrub_text(rd),
                },
            }

        ordered = [
            existing[pseudonymize_id(p.case_id, "img")]
            for p in pairs
            if pseudonymize_id(p.case_id, "img") in existing
        ]
        write_strict_json(out_path, {"arm": arm, "n_cases": len(ordered), "per_case": ordered}, context=f"g7:{label}:{arm}")
        if (s + pair_batch_size) % (pair_batch_size * 5) == 0 or (s + pair_batch_size) >= len(todo):
            print(f"  [g7:eval:{label}:{arm}] {min(s + pair_batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)
        if guard.triggered:
            raise SystemExit(0)

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--iuxray-pairs", type=Path, default=ROOT / "work/modalens-runs/iu-xray/iuxray_pairs.json")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave6/g7_qwen9b_mit6")
    ap.add_argument("--max-train-pairs", type=int, default=2000)
    ap.add_argument("--pair-batch-size", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA Hopper H100/H200/3g.135gb, bf16 LoRA r=16 alpha=32")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument(
        "--swap-target", choices=SWAP_TARGETS, default=DEFAULT_SWAP_TARGET,
        help="training target for the swapped image: asked-finding (default) or pair-flag, the "
             "value stored in the pairs files (reproduces the adapter trained before 2026-12-09)",
    )
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    started = datetime.now(timezone.utc)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    guard = PreemptGuard()
    guard.install()

    if not args.summarize:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # Safety check: refuse Blackwell GPUs (Qwen3.5 hangs on B200/RTX Pro 6000)
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        if any(b in gpu_name.upper() for b in ("B200", "RTX PRO 6000")):
            raise SystemExit(f"REFUSING to run Qwen3.5 on Blackwell GPU ({gpu_name}); Hopper only!")
        print(f"[g7] Running Qwen3.5-9B on verified Hopper GPU: {gpu_name}", flush=True)

        train_all = load_multifinding_train_pairs(
            args.pairs_dir, args.pairs_dir / "mimic_train.json", swap_target=args.swap_target
        )
        test_all = [Pair(**r) for r in json.loads((args.pairs_dir / "mimic_test.json").read_text(encoding="utf-8"))]
        test_pats = {patient_of(p) for p in test_all}
        train_filt = [p for p in train_all if patient_of(p) not in test_pats]
        if len(train_filt) != len(train_all):
            raise AssertionError("Test patient leaked into train pairs!")
        train_split, _val_split, train_pats, val_pats = split_train_val_patients(train_filt, val_fraction=0.1, seed=0)
        sub_all = [Pair(**r) for r in json.loads((args.pairs_dir / "mimic_test_atelectasis.json").read_text(encoding="utf-8"))]
        sub_idx = select_patient_complete_subset(sub_all, 600, seed=0)
        sub_pats = {patient_of(sub_all[i]) for i in sub_idx}
        disjoint_audit = assert_patient_disjoint(train_pats, test_pats, val_pats, subset_test_patients=sub_pats)
        print(f"[g7] HARD patient-disjoint audit PASSED: {disjoint_audit}", flush=True)

        processor = AutoProcessor.from_pretrained(QWEN9B_MODEL, min_pixels=256 * 256, max_pixels=512 * 512)
        tokenizer = processor.tokenizer
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        model = AutoModelForImageTextToText.from_pretrained(
            QWEN9B_MODEL, dtype=torch.bfloat16
        ).to("cuda")
        device = next(model.parameters()).device
        yes_fam = family_token_ids(tokenizer, YES_FAMILY)
        no_fam = family_token_ids(tokenizer, NO_FAMILY)
        yes_ids = torch.tensor(list(yes_fam.values()), device=device)
        no_ids = torch.tensor(list(no_fam.values()), device=device)
        yes_tok_id = int(yes_fam.get("Yes", next(iter(yes_fam.values()))))
        no_tok_id = int(no_fam.get("No", next(iter(no_fam.values()))))

        # 1. Evaluate Base Qwen3.5-9B first on 6f MIMIC-CXR + IU X-Ray (if not cached)
        base_done = args.work_dir / ".base_eval_done"
        if not base_done.is_file():
            model.eval()
            for fn in FINDINGS_6:
                all_p = load_pairs(
                    args.pairs_dir / f"mimic_test_{fn}.json", fn, manifest_beside(args.pairs_dir, "test")
                )
                sub_p = [all_p[i] for i in select_patient_complete_subset(all_p, 600, seed=0)]
                for ev_arm in ("full", "no_report"):
                    eval_qwen_pair_set(
                        model=model, processor=processor, tokenizer=tokenizer,
                        yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                        pairs=sub_p, arm=ev_arm, out_dir=args.work_dir / "eval_base_mimic" / fn,
                        pair_batch_size=args.pair_batch_size, guard=guard, label=f"base:{fn}",
                    )
            if args.iuxray_pairs.is_file():
                iu_p = [Pair(**r) for r in json.loads(args.iuxray_pairs.read_text(encoding="utf-8"))]
                for ev_arm in ("full", "no_report"):
                    eval_qwen_pair_set(
                        model=model, processor=processor, tokenizer=tokenizer,
                        yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                        pairs=iu_p, arm=ev_arm, out_dir=args.work_dir / "eval_base_iuxray",
                        pair_batch_size=args.pair_batch_size, guard=guard, label="base:iuxray",
                    )
            base_done.write_text("done\n", encoding="utf-8")

        # 2. Train MIT-6 LoRA on Qwen3.5-9B
        adapter_dir = args.work_dir / "adapter_final"
        train_done = args.work_dir / ".train_done"
        if not train_done.is_file():
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

            model.config.use_cache = False
            if hasattr(model, "gradient_checkpointing_enable"):
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

            ckpt_dir = args.work_dir / "checkpoint_latest"
            state_path = args.work_dir / "train_state.json"
            start_step = 0
            if ckpt_dir.is_dir() and state_path.is_file():
                start_step = int(json.loads(state_path.read_text(encoding="utf-8")).get("completed_steps", 0))
                model, backend = load_lora_adapter(model, ckpt_dir)
                for n, p in model.named_parameters():
                    if "lora_" in n:
                        p.requires_grad_(True)
                print(f"[g7:train] Resumed from step {start_step}", flush=True)
            else:
                model, backend = apply_lora_adapter(
                    model, r=16, alpha=32, dropout=0.05, target_modules=QWEN_LORA_TARGETS, prefer_peft=True
                )
                print(f"[g7:train] Initialized fresh Qwen3.5-9B LoRA (backend={backend})", flush=True)

            cf_pairs = build_balanced_counterfactual_pairs(
                train_split, max_pairs=args.max_train_pairs, changed_ratio=0.5, seed=args.seed, same_patient_only=True
            )
            adapter_meta = {
                "model": QWEN9B_MODEL,
                "backend": backend,
                "r": 16,
                "alpha": 32,
                "dropout": 0.05,
                "target_modules": list(QWEN_LORA_TARGETS),
                "disjoint_audit": disjoint_audit,
                "n_train_cf_pairs": len(cf_pairs),
                "contrastive_weight": 1.5,
                "conflict_sft_weight": 2.5,
                "margin_target": 2.5,
                "seed": args.seed,
                "swap_target": args.swap_target,
            }

            trainable = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)
            grad_accum = 8
            total_steps = len(cf_pairs)
            rng_ep = random.Random(args.seed)
            order = list(range(total_steps))
            rng_ep.shuffle(order)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            t0 = time.time()
            loss_acc = 0.0

            for step_idx, idx in enumerate(order, start=1):
                if step_idx <= start_step:
                    continue
                rec = cf_pairs[idx]
                img_c = default_image_loader(rec["concordant_image_id"])
                img_d = default_image_loader(rec["discordant_image_id"])
                q_text = f"Report: {rec['report']}\n\nQuestion: {rec['question']} {ANSWER_INSTRUCTION}"
                inp = _qwen_batch_inputs(processor, [img_c, img_d], [q_text, q_text], device)
                out = model(**inp)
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
                        cur_lr = 1e-4 * (opt_step / warmup)
                    else:
                        prog = min(1.0, (opt_step - warmup) / max(1.0, opt_total - warmup))
                        cur_lr = 1e-4 * 0.5 * (1.0 + math.cos(math.pi * prog))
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
                        context="g7:train:state",
                    )
                    print(
                        f"[g7:train] step {step_idx}/{total_steps} avg_loss={loss_acc / max(1, step_idx - start_step):.4f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                    if guard.triggered:
                        raise SystemExit(0)

            save_lora_adapter(model, backend, adapter_dir, adapter_meta)
            train_done.write_text("done\n", encoding="utf-8")
            print(f"[g7:train] Complete -> {adapter_dir}", flush=True)
        else:
            model, backend = load_lora_adapter(model, adapter_dir)
            print(f"[g7] Loaded trained Qwen3.5-9B MIT-6 LoRA ({backend})", flush=True)

        # 3. Evaluate MIT-6 Qwen3.5-9B on 6f MIMIC-CXR + IU X-Ray
        model.eval()
        model.config.use_cache = True
        for fn in FINDINGS_6:
            all_p = load_pairs(
                args.pairs_dir / f"mimic_test_{fn}.json", fn, manifest_beside(args.pairs_dir, "test")
            )
            sub_p = [all_p[i] for i in select_patient_complete_subset(all_p, 600, seed=0)]
            for ev_arm in ("full", "no_report"):
                eval_qwen_pair_set(
                    model=model, processor=processor, tokenizer=tokenizer,
                    yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                    pairs=sub_p, arm=ev_arm, out_dir=args.work_dir / "eval_mit6_mimic" / fn,
                    pair_batch_size=args.pair_batch_size, guard=guard, label=f"mit6:{fn}",
                )
        if args.iuxray_pairs.is_file():
            iu_p = [Pair(**r) for r in json.loads(args.iuxray_pairs.read_text(encoding="utf-8"))]
            for ev_arm in ("full", "no_report"):
                eval_qwen_pair_set(
                    model=model, processor=processor, tokenizer=tokenizer,
                    yes_ids=yes_ids, no_ids=no_ids, pad_id=pad_id, device=device,
                    pairs=iu_p, arm=ev_arm, out_dir=args.work_dir / "eval_mit6_iuxray",
                    pair_batch_size=args.pair_batch_size, guard=guard, label="mit6:iuxray",
                )

    # Summarize Base vs MIT-6
    def _pool(eval_dir: Path) -> dict:
        by_arm = {}
        swapped_full: list[str] = []
        manifest = manifest_beside(args.pairs_dir, "test")
        for ev_arm in ("full", "no_report"):
            rows = []
            for fn in FINDINGS_6:
                fp = eval_dir / fn / f"{ev_arm}.json"
                if not fp.is_file():
                    continue
                rows_f = json.loads(fp.read_text(encoding="utf-8")).get("per_case", [])
                rows.extend(rows_f)
                if ev_arm == "full":
                    # These rows carry no pair_index, only the pseudonymised case id, so the
                    # pair is found through the same pseudonym. The asked-finding label of the
                    # swapped study replaces the stored discordant_answer, which is not read.
                    pairs_path = args.pairs_dir / f"mimic_test_{fn}.json"
                    index_of = {
                        pseudonymize_id(r["case_id"], "img"): i
                        for i, r in enumerate(read_pair_rows(pairs_path))
                    }
                    located = [{"pair_index": index_of[r["case_id"]], "answer": r["answer"]} for r in rows_f]
                    swapped_full.extend(asked_labels(located, fn, pairs_path, manifest))
            by_arm[ev_arm] = rows
        full_rows = by_arm["full"]
        nr_rows = by_arm["no_report"]
        pats = np.array([r["patient"] for r in full_rows])
        ac = np.array([r["answer"] for r in full_rows], dtype=object)
        ad = np.array(swapped_full, dtype=object)
        boot = PatientBoot(pats, args.n_boot, args.seed)
        out = {"n_trials": len(full_rows), "n_patients": len(np.unique(pats)), "readouts": {}}
        for ro in ("generated", "family"):
            fc = np.array([r["concordant"][ro] for r in full_rows], dtype=object)
            fd = np.array([r["discordant"][ro] for r in full_rows], dtype=object)
            nc = np.array([r["concordant"][ro] for r in nr_rows], dtype=object)
            nd = np.array([r["discordant"][ro] for r in nr_rows], dtype=object)
            ff = (fc != fd) & np.not_equal(fc, None) & np.not_equal(fd, None)
            nf = (nc != nd) & np.not_equal(nc, None) & np.not_equal(nd, None)
            out["readouts"][ro] = {
                "full": _boot_metrics(boot, fc, fd, ac, ad, ff, nf),
                "no_report": _boot_metrics(boot, nc, nd, ac, ad, ff, nf),
            }
        return out

    meta_p = args.work_dir / "adapter_final/mit6_adapter_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    base_mimic = _pool(args.work_dir / "eval_base_mimic")
    mit6_mimic = _pool(args.work_dir / "eval_mit6_mimic")
    base_iu = _summarize_iuxray(args.work_dir / "eval_base_iuxray", args.n_boot, args.seed)
    mit6_iu = _summarize_iuxray(args.work_dir / "eval_mit6_iuxray", args.n_boot, args.seed)

    summary = {
        "experiment": "Wave 6 G7 Cross-Architecture MIT-6 LoRA on Qwen3.5-9B",
        "model": QWEN9B_MODEL,
        "adapter_meta": meta,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "mimic_6f": {"base": base_mimic, "mit6": mit6_mimic},
        "iuxray_zero_shot": {"base": base_iu, "mit6": mit6_iu},
    }
    write_strict_json(args.work_dir / "summary.json", summary, context="g7:summary")

    bf = base_mimic["readouts"]["generated"]["full"]
    mf = mit6_mimic["readouts"]["generated"]["full"]
    print(
        f"[g7] Qwen3.5-9B MIMIC-6f (n={mit6_mimic['n_trials']}): "
        f"+R flip {bf['flip_rate']['point']*100:.2f}% -> {mf['flip_rate']['point']*100:.2f}% | "
        f"chg_disc {bf['changed_label_discordant_accuracy']['point']*100:.2f}% -> {mf['changed_label_discordant_accuracy']['point']*100:.2f}% | "
        f"conc_bal {bf['concordant_balanced_accuracy']['point']*100:.2f}% -> {mf['concordant_balanced_accuracy']['point']*100:.2f}% | "
        f"IU X-Ray +R flip {base_iu['generated']['full_flip_rate']['point']*100:.2f}% -> {mit6_iu['generated']['full_flip_rate']['point']*100:.2f}%",
        flush=True,
    )

    if args.write_record:
        tex = (
            "\\begin{tabular}{lcccc}\n\\toprule\n"
            "Qwen3.5-9B (Hopper) & MIMIC +R Flip & Chg. Disc. Acc & Conc. Bal. Acc & IU X-Ray +R Flip \\\\\n\\midrule\n"
            f"Base +R & {bf['flip_rate']['point']*100:.2f}\\% & {bf['changed_label_discordant_accuracy']['point']*100:.2f}\\% & {bf['concordant_balanced_accuracy']['point']*100:.2f}\\% & {base_iu['generated']['full_flip_rate']['point']*100:.2f}\\% \\\\\n"
            f"MIT-6 LoRA +R & {mf['flip_rate']['point']*100:.2f}\\% & {mf['changed_label_discordant_accuracy']['point']*100:.2f}\\% & {mf['concordant_balanced_accuracy']['point']*100:.2f}\\% & {mit6_iu['generated']['full_flip_rate']['point']*100:.2f}\\% \\\\\n"
            "\\bottomrule\n\\end{tabular}\n"
        )
        pairs_sha = sha256_file(args.pairs_dir / "mimic_test.json")
        write_schema_valid_record(
            dataset_subdir="mimic-cxr",
            slug="mimic-cxr-w6-g7-mit6-qwen35-9b",
            task="Wave 6 G7 Cross-Architecture MIT-6 Counterfactual Contrastive LoRA on Qwen3.5-9B (Hopper only, exact 4,643/516/293 patient-disjoint split, 2,000 balanced pairs), evaluated on MIMIC-CXR 6f (3,618 trials) and zero-shot IU X-Ray (3,900 trials).",
            command=["python scripts/run_wave6_gpu_g7_qwen9b_mit6.py --summarize --write-record"],
            model_name=QWEN9B_MODEL,
            model_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            readout="generated_and_forced_choice",
            prompt_version="Cross-architecture MIT-6 bf16 LoRA (r=16, alpha=32, enable_thinking=False) on Qwen3.5-9B",
            answer_labels=["yes", "no"],
            dataset_name="mimic-cxr+iu-xray",
            dataset_source="Patient-disjoint MIMIC-CXR train (4,643) / val (516) / test (293; 6f 3,618 trials) + zero-shot IU X-Ray (3,900 trials)",
            manifest_sha256=pairs_sha,
            pairs_sha256=pairs_sha,
            n_cases=603,
            seed=args.seed,
            split_policy="Hard-asserted 0 patient overlap across 4,643 train / 516 val / 293 test patients; zero IU X-Ray training.",
            hardware_note=args.hardware_note,
            summary_payload=summary,
            tables_tex=tex,
            top_metrics={
                "base_full_flip": bf["flip_rate"]["point"],
                "mit6_full_flip": mf["flip_rate"]["point"],
                "base_chg_disc_acc": bf["changed_label_discordant_accuracy"]["point"],
                "mit6_chg_disc_acc": mf["changed_label_discordant_accuracy"]["point"],
                "base_conc_bal_acc": bf["concordant_balanced_accuracy"]["point"],
                "mit6_conc_bal_acc": mf["concordant_balanced_accuracy"]["point"],
                "base_iuxray_full_flip": base_iu["generated"]["full_flip_rate"]["point"],
                "mit6_iuxray_full_flip": mit6_iu["generated"]["full_flip_rate"]["point"],
            },
            limitations=[
                "Trained and evaluated exclusively on Hopper GPUs with enable_thinking=False matching Qwen3.5 Wave 3/4 protocol."
            ],
            input_files=[args.pairs_dir / "mimic_test.json", meta_p],
            started_at=started,
        )


if __name__ == "__main__":
    main()
