#!/usr/bin/env python3
"""Wave 5A (MIT-6): Counterfactual Contrastive LoRA for MedGemma-4B and MedGemma-27B.

Enforces a HARD assertion of zero patient overlap between train/val and the held-out
MIMIC-CXR test cohort (293 full test patients / 62 subset patients). Builds balanced
same-patient counterfactual training pairs (concordant + discordant views sharing
identical report and question), trains a bf16 LoRA (r=16, alpha=32 across attention
and MLP projections via peft with pure-PyTorch manual LoRA fallback), checkpoints
every 16 steps with automatic resume and clean SIGUSR1 handling, and evaluates
single-pass LoRA under +R and -R on held-out MIMIC-CXR test patients (6-finding or
13-question protocol) plus zero-shot external transfer on IU X-Ray (300 x 13).

Label of the swapped image. Every MIMIC per-finding pairs file is loaded through
scripts/asked_label.py, which sets the swapped image's label with
modalens.datasets.mimic_cxr.substitute_asked_label: the swapped study's own label for the
asked finding. That is the evaluation label and, by default, the training target
(``--swap-target asked-finding``).

``--swap-target pair-flag`` trains on the ``discordant_answer`` value stored in the pairs
files instead. In the per-finding files built before 2026-12-09 that value is the
one-question file's, copied to every finding: a pair-level change flag, not the label of the
asked finding. The adapters behind the committed Wave 5 to Wave 7 records were trained on it,
so the option exists only to reproduce them. Evaluation always uses the asked-finding label.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.probe import patient_grouped_split
from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Pair
from scripts.asked_label import (
    DEFAULT_SWAP_TARGET,
    SWAP_TARGETS,
    asked_labels,
    load_pairs,
    manifest_beside,
)
from scripts.run_mit2_indication import FINDINGS_13, finding_slug
from scripts.run_mit3_prior_prompt import _collate_left_pad
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
)
from scripts.run_second_family import (
    assert_no_raw_mimic_ids,
    patient_of,
    pseudonymize_id,
)
from scripts.run_wave3_p22_chexagent import _boot_metrics
from scripts.run_wave3_p22_qwen import (
    FINDINGS_6,
    select_patient_complete_subset,
)
from scripts.runrecord import schema_errors
from scripts.summarize_asked_finding_rescoring import PatientBoot, ratio, stat

ROOT = Path(__file__).resolve().parents[1]

MG4B_MODEL = "google/medgemma-4b-it"
MG4B_REV = "290cda5eeccbee130f987c4ad74a59ae6f196408"
MG27B_MODEL = DEFAULT_MODEL
MG27B_REV = DEFAULT_REVISION

LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
FINDINGS_13_SLUGS = tuple(finding_slug(f) for f in FINDINGS_13)


class PreemptGuard:
    """Tracks SIGUSR1 so training and evaluation loops flush checkpoints and exit cleanly."""

    def __init__(self) -> None:
        self.triggered = False

    def _handler(self, _signum, _frame) -> None:
        self.triggered = True
        print("[mit6] SIGUSR1 received; finishing current unit and saving checkpoint", flush=True)

    def install(self) -> None:
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._handler)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def assert_patient_disjoint(
    train_patients: set[str],
    test_patients: set[str],
    val_patients: set[str] | None = None,
    *,
    subset_test_patients: set[str] | None = None,
) -> dict[str, int]:
    """HARD assertion enforcing zero patient overlap across train/val and held-out test cohorts."""
    train_set = set(train_patients)
    test_set = set(test_patients)
    val_set = set(val_patients) if val_patients is not None else set()
    sub_set = set(subset_test_patients) if subset_test_patients is not None else set()

    if not train_set:
        raise AssertionError("train_patients must be non-empty")
    if not test_set:
        raise AssertionError("test_patients must be non-empty")

    overlap_train_test = train_set & test_set
    if overlap_train_test:
        raise AssertionError(
            f"PATIENT LEAKAGE DETECTED: {len(overlap_train_test)} patients overlap "
            "between train and held-out MIMIC-CXR test cohort"
        )
    overlap_val_test = val_set & test_set
    if overlap_val_test:
        raise AssertionError(
            f"PATIENT LEAKAGE DETECTED: {len(overlap_val_test)} patients overlap "
            "between val and held-out MIMIC-CXR test cohort"
        )
    overlap_train_val = train_set & val_set
    if overlap_train_val:
        raise AssertionError(
            f"PATIENT LEAKAGE DETECTED: {len(overlap_train_val)} patients overlap "
            "between train and val splits"
        )
    if sub_set:
        overlap_train_sub = train_set & sub_set
        overlap_val_sub = val_set & sub_set
        if overlap_train_sub or overlap_val_sub:
            raise AssertionError(
                f"PATIENT LEAKAGE DETECTED: {len(overlap_train_sub)} train and "
                f"{len(overlap_val_sub)} val patients overlap the held-out 603-case test subset"
            )

    return {
        "n_train_patients": len(train_set),
        "n_val_patients": len(val_set),
        "n_test_patients": len(test_set),
        "n_subset_test_patients": len(sub_set),
        "n_overlap_train_test": 0,
        "n_overlap_val_test": 0,
        "n_overlap_train_val": 0,
    }


def split_train_val_patients(
    pairs: list[Pair],
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[list[Pair], list[Pair], set[str], set[str]]:
    """Split pairs into patient-disjoint train and val partitions."""
    pids = [patient_of(p) for p in pairs]
    if val_fraction <= 0.0:
        return list(pairs), [], set(pids), set()
    train_idx, val_idx = patient_grouped_split(pids, test_fraction=val_fraction, seed=seed)
    train_pairs = [pairs[int(i)] for i in train_idx]
    val_pairs = [pairs[int(i)] for i in val_idx]
    train_pats = {patient_of(p) for p in train_pairs}
    val_pats = {patient_of(p) for p in val_pairs}
    if train_pats & val_pats:
        raise AssertionError("Train/val patient split is not disjoint")
    return train_pairs, val_pairs, train_pats, val_pats


def build_balanced_counterfactual_pairs(
    train_pairs: list[Pair],
    *,
    max_pairs: int | None = None,
    changed_ratio: float = 0.5,
    seed: int = 0,
    same_patient_only: bool = True,
) -> list[dict]:
    """Build balanced counterfactual training pairs from MIMIC-CXR train pairs.

    Prioritizes same-patient longitudinal pairs and balances label-changed discordant
    pairs (answer != discordant_answer) against unchanged concordant pairs so that
    every pair supplies matched (I_c, R, Q) -> answer and (I_d, R, Q) -> discordant_answer
    supervision with identical report and question text.

    ``discordant_answer`` here is whatever the loader put on the pairs:
    ``load_multifinding_train_pairs`` sets it to the swapped study's label for the asked
    finding unless it is called with ``swap_target="pair-flag"``.
    """
    if not (0.0 <= changed_ratio <= 1.0):
        raise ValueError(f"changed_ratio must be in [0, 1], got {changed_ratio}")

    eligible = [
        p
        for p in train_pairs
        if p.answer in ("yes", "no")
        and p.discordant_answer in ("yes", "no")
        and p.question
        and (not same_patient_only or p.swap_source == "same_patient")
    ]
    non_composite = [
        p for p in eligible if "any acute cardiopulmonary" not in (p.question or "").lower()
    ]
    if non_composite:
        eligible = non_composite
    if same_patient_only and not eligible:
        raise ValueError("No same-patient pairs with binary concordant/discordant answers found")

    rng = random.Random(seed)
    q_yn = [p for p in eligible if p.answer == "yes" and p.discordant_answer == "no"]
    q_ny = [p for p in eligible if p.answer == "no" and p.discordant_answer == "yes"]
    q_yy = [p for p in eligible if p.answer == "yes" and p.discordant_answer == "yes"]
    q_nn = [p for p in eligible if p.answer == "no" and p.discordant_answer == "no"]
    for bucket in (q_yn, q_ny, q_yy, q_nn):
        rng.shuffle(bucket)

    def _interleave_balanced(a: list[Pair], b: list[Pair]) -> list[Pair]:
        out: list[Pair] = []
        n_min = min(len(a), len(b))
        for i in range(n_min):
            out.append(a[i])
            out.append(b[i])
        out.extend(a[n_min:])
        out.extend(b[n_min:])
        return out

    changed = _interleave_balanced(q_yn, q_ny)
    unchanged = _interleave_balanced(q_yy, q_nn)

    if max_pairs is not None and max_pairs > 0:
        n_changed_target = round(max_pairs * changed_ratio)
        n_unchanged_target = max_pairs - n_changed_target
        n_changed = min(len(changed), n_changed_target)
        n_unchanged = min(len(unchanged), n_unchanged_target)
        rem = max_pairs - (n_changed + n_unchanged)
        if rem > 0:
            extra_c = min(len(changed) - n_changed, rem)
            n_changed += extra_c
            rem -= extra_c
            extra_u = min(len(unchanged) - n_unchanged, rem)
            n_unchanged += extra_u
    else:
        if changed_ratio == 0.5:
            cap = min(len(changed), len(unchanged))
            n_changed = cap if cap > 0 else len(changed)
            n_unchanged = cap if cap > 0 else len(unchanged)
        else:
            n_changed = len(changed)
            n_unchanged = len(unchanged)

    selected = changed[:n_changed] + unchanged[:n_unchanged]
    rng.shuffle(selected)

    records: list[dict] = []
    for p in selected:
        records.append(
            {
                "case_id": p.case_id,
                "patient_raw": patient_of(p),
                "report": p.report,
                "question": p.question,
                "concordant_image_id": p.concordant_image_id,
                "discordant_image_id": p.discordant_image_id,
                "answer": p.answer,
                "discordant_answer": p.discordant_answer,
                "label_changed": bool(p.answer != p.discordant_answer),
                "swap_source": p.swap_source,
            }
        )
    return records


def counterfactual_contrastive_loss(
    logits_c,
    logits_d,
    y_c,
    y_d,
    yes_ids,
    no_ids,
    *,
    contrastive_weight: float = 1.5,
    margin_target: float = 2.5,
    conflict_sft_weight: float = 2.5,
    yes_tok_id: int | None = None,
    no_tok_id: int | None = None,
):
    """Combined binary answer SFT loss + counterfactual visual-sensitivity margin loss.

    Weights report-conflicting discordant views by ``conflict_sft_weight`` so balanced
    concordant + discordant pairs do not collapse to 3:1 report-following.
    """
    import torch
    import torch.nn.functional as F

    logp_c = torch.log_softmax(logits_c.float(), dim=-1)
    logp_d = torch.log_softmax(logits_d.float(), dim=-1)

    m_c = torch.logsumexp(logp_c[:, yes_ids], dim=-1) - torch.logsumexp(logp_c[:, no_ids], dim=-1)
    m_d = torch.logsumexp(logp_d[:, yes_ids], dim=-1) - torch.logsumexp(logp_d[:, no_ids], dim=-1)

    yc_f = y_c.float()
    yd_f = y_d.float()
    changed_mask = yc_f != yd_f
    w_d = torch.where(changed_mask, float(conflict_sft_weight), 1.0)
    bce_c = F.binary_cross_entropy_with_logits(m_c, yc_f, reduction="none")
    bce_d = F.binary_cross_entropy_with_logits(m_d, yd_f, reduction="none")
    sft_loss = ((bce_c + w_d * bce_d) / (1.0 + w_d)).mean()

    if yes_tok_id is not None and no_tok_id is not None:
        tok_c = torch.where(yc_f > 0.5, int(yes_tok_id), int(no_tok_id))
        tok_d = torch.where(yd_f > 0.5, int(yes_tok_id), int(no_tok_id))
        ce_c = F.cross_entropy(logits_c.float(), tok_c, reduction="none")
        ce_d = F.cross_entropy(logits_d.float(), tok_d, reduction="none")
        sft_loss = sft_loss + 0.25 * ((ce_c + w_d * ce_d) / (1.0 + w_d)).mean()

    if bool(changed_mask.any()) and contrastive_weight > 0.0:
        # sign = +1 when y_c=1, y_d=0 (want m_c > m_d); -1 when y_c=0, y_d=1 (want m_d > m_c)
        sign = torch.where(yc_f[changed_mask] > yd_f[changed_mask], 1.0, -1.0)
        diff = m_c[changed_mask] - m_d[changed_mask]
        contrast_loss = F.softplus(margin_target - sign * diff).mean()
    else:
        contrast_loss = torch.zeros((), device=logits_c.device, dtype=torch.float32)

    total_loss = sft_loss + contrastive_weight * contrast_loss
    return total_loss, sft_loss.detach(), contrast_loss.detach()


def build_manual_lora_linear_class():
    """Construct pure-PyTorch bf16 LoRA linear wrapper when peft is unavailable."""
    import torch
    from torch import nn

    class ManualLoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.r = int(r)
            self.alpha = int(alpha)
            self.scaling = float(alpha) / float(r)
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
            device = base.weight.device
            # Keep LoRA adapter master weights in fp32 so AdamW updates never underflow bf16.
            self.lora_A = nn.Parameter(
                torch.empty((self.r, base.in_features), device=device, dtype=torch.float32)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((base.out_features, self.r), device=device, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            dx = self.dropout(x)
            delta = (dx @ self.lora_A.to(dtype=dx.dtype).t()) @ self.lora_B.to(dtype=dx.dtype).t()
            return out + delta * self.scaling

    return ManualLoRALinear


def apply_lora_adapter(
    model,
    *,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: tuple[str, ...] = LORA_TARGET_MODULES,
    prefer_peft: bool = True,
):
    """Wrap model linear projections with LoRA using peft or pure-PyTorch manual fallback."""
    if prefer_peft and importlib.util.find_spec("peft") is not None:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=list(target_modules),
            lora_dropout=dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        wrapped = get_peft_model(model, cfg)
        return wrapped, "peft"

    from torch import nn

    ManualLoRALinear = build_manual_lora_linear_class()
    for p in model.parameters():
        p.requires_grad_(False)

    all_named = list(model.named_modules())
    has_lm = any("language_model" in n for n, _ in all_named)
    replaced = 0
    targets = set(target_modules)
    for name, module in all_named:
        if has_lm and "language_model" not in name:
            continue
        leaf = name.split(".")[-1]
        if leaf in targets and isinstance(module, nn.Linear):
            parent_name = ".".join(name.split(".")[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, ManualLoRALinear(module, r=r, alpha=alpha, dropout=dropout))
            replaced += 1
    if replaced == 0:
        raise RuntimeError(f"Manual LoRA matched 0 Linear modules for targets={target_modules}")
    return model, "manual"


def save_lora_adapter(model, backend: str, save_dir: Path, meta: dict) -> None:
    """Save LoRA adapter weights and metadata for either peft or manual fallback."""
    import torch

    save_dir.mkdir(parents=True, exist_ok=True)
    write_safe_json(save_dir / "mit6_adapter_meta.json", meta, context="mit6:adapter_meta")
    if backend == "peft":
        model.save_pretrained(str(save_dir))
    else:
        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if "lora_A" in k or "lora_B" in k
        }
        torch.save(state, save_dir / "manual_lora_weights.pt")


def load_lora_adapter(model, lora_dir: Path):
    """Load a saved MIT-6 LoRA adapter (peft or manual fallback) onto a base model."""
    import torch

    meta_path = lora_dir / "mit6_adapter_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    backend = meta.get("backend", "peft")

    if backend == "peft" and (lora_dir / "adapter_config.json").is_file():
        if importlib.util.find_spec("peft") is None:
            raise SystemExit(f"peft is required to load peft adapter at {lora_dir}")
        from peft import PeftModel

        return PeftModel.from_pretrained(model, str(lora_dir)), "peft"

    weights_path = lora_dir / "manual_lora_weights.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"No LoRA weights found in {lora_dir}")
    r = int(meta.get("r", 16))
    alpha = int(meta.get("alpha", 32))
    targets = tuple(meta.get("target_modules", LORA_TARGET_MODULES))
    model, _ = apply_lora_adapter(
        model,
        r=r,
        alpha=alpha,
        dropout=0.0,
        target_modules=targets,
        prefer_peft=False,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    lora_missing = [k for k in missing if "lora_A" in k or "lora_B" in k]
    if lora_missing or unexpected:
        raise RuntimeError(
            f"Manual LoRA load mismatch: missing={lora_missing[:5]}, unexpected={unexpected[:5]}"
        )
    return model, "manual"


def resolve_model_spec(model_key: str) -> tuple[str, str]:
    if model_key in ("4b", "medgemma-4b", MG4B_MODEL):
        return MG4B_MODEL, MG4B_REV
    if model_key in ("27b", "medgemma-27b", MG27B_MODEL):
        return MG27B_MODEL, MG27B_REV
    raise ValueError(f"Unsupported model key: {model_key}")


def load_base_medgemma(model_id: str, revision: str, device_map: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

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
            device_map=device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
        ).to("cuda")
    device = next(model.parameters()).device
    return model, processor, tokenizer, pad_id, eos_ids, device


def load_multifinding_train_pairs(
    pairs_dir: Path,
    fallback_train_pairs: Path,
    *,
    swap_target: str = DEFAULT_SWAP_TARGET,
    manifest: Path | None = None,
) -> list[Pair]:
    """Pool MIMIC-CXR per-finding train pairs across all 13 findings for 4-quadrant balance.

    ``swap_target`` chooses what ``Pair.discordant_answer``, the training target for the
    swapped image, holds. ``asked-finding`` (default): the swapped study's own label for the
    finding the file asks, set by ``substitute_asked_label`` from ``manifest`` (default
    ``manifests/mimic_train.csv`` beside ``pairs_dir``). ``pair-flag``: the value stored in the
    file, which in files built before 2026-12-09 is a pair-level change flag shared by all 13
    findings; kept so adapters trained before that date can be reproduced.

    Falls back to ``fallback_train_pairs`` when per-finding files are absent (e.g. unit tests).
    That file is the one-question design, where the stored field already is the asked
    question's label, so it is loaded as it is.
    """
    per_finding_paths = [pairs_dir / f"mimic_train_{slug}.json" for slug in FINDINGS_13_SLUGS]
    if all(p.is_file() for p in per_finding_paths):
        manifest = manifest or manifest_beside(pairs_dir, "train")
        pooled: list[Pair] = []
        for slug, p in zip(FINDINGS_13_SLUGS, per_finding_paths, strict=True):
            pooled.extend(load_pairs(p, slug, manifest, swap_target))
        return pooled
    return [Pair(**r) for r in json.loads(fallback_train_pairs.read_text(encoding="utf-8"))]


def _eval_val_pairs(
    model,
    processor,
    val_cf: list[dict],
    yes_ids,
    no_ids,
    pad_id: int,
    device,
) -> dict:
    import torch

    was_training = model.training
    model.eval()
    tp_c = tn_c = pos_c = neg_c = 0
    n_ok_d = n_flip = n_chg = n_chg_ok_d = 0
    with torch.inference_mode():
        for rec in val_cf:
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
            batched_v, _ = _collate_left_pad([in_c, in_d], pad_id, device, model.dtype)
            out_v = model(**batched_v)
            lp_v = torch.log_softmax(out_v.logits[:, -1, :].float(), dim=-1)
            pc = (
                "yes"
                if torch.logsumexp(lp_v[0, yes_ids], dim=0)
                >= torch.logsumexp(lp_v[0, no_ids], dim=0)
                else "no"
            )
            pd = (
                "yes"
                if torch.logsumexp(lp_v[1, yes_ids], dim=0)
                >= torch.logsumexp(lp_v[1, no_ids], dim=0)
                else "no"
            )
            if rec["answer"] == "yes":
                pos_c += 1
                tp_c += int(pc == "yes")
            else:
                neg_c += 1
                tn_c += int(pc == "no")
            n_ok_d += int(pd == rec["discordant_answer"])
            n_flip += int(pc != pd)
            if rec["label_changed"]:
                n_chg += 1
                n_chg_ok_d += int(pd == rec["discordant_answer"])
    if was_training:
        model.train()
    sens = tp_c / pos_c if pos_c else float("nan")
    spec = tn_c / neg_c if neg_c else float("nan")
    bal_acc = 0.5 * (sens + spec) if (pos_c and neg_c) else ((tp_c + tn_c) / max(len(val_cf), 1))
    return {
        "n_val_pairs": len(val_cf),
        "n_val_changed": n_chg,
        "val_concordant_bal_acc": bal_acc,
        "val_concordant_sens": sens,
        "val_concordant_spec": spec,
        "val_discordant_acc": n_ok_d / max(len(val_cf), 1),
        "val_flip_rate": n_flip / max(len(val_cf), 1),
        "val_changed_discordant_acc": (n_chg_ok_d / n_chg) if n_chg else float("nan"),
    }


def train_mit6_lora(args: argparse.Namespace, guard: PreemptGuard) -> Path:
    """Train MIT-6 counterfactual contrastive LoRA with hard patient-disjoint checks."""
    import torch

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    model_id, revision = resolve_model_spec(args.model)
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    done_flag = save_dir / ".train_done"
    if done_flag.is_file() and not args.overwrite:
        print(f"[mit6:train] {done_flag} exists, skipping training", flush=True)
        return save_dir / "adapter_final"

    train_pairs_all = load_multifinding_train_pairs(
        args.pairs_dir, args.train_pairs,
        swap_target=args.swap_target, manifest=args.train_manifest,
    )
    print(f"[mit6:train] swapped-image training target: {args.swap_target}", flush=True)
    test_pairs_all = [Pair(**r) for r in json.loads(args.test_pairs.read_text())]
    test_patients = {patient_of(p) for p in test_pairs_all}

    subset_test_patients: set[str] | None = None
    if args.subset_test_pairs is not None and args.subset_test_pairs.is_file():
        sub_all = [Pair(**r) for r in json.loads(args.subset_test_pairs.read_text())]
        sub_idx = select_patient_complete_subset(sub_all, args.target_n, seed=args.seed)
        subset_test_patients = {patient_of(sub_all[i]) for i in sub_idx}

    # Filter out any accidental test patient before split, then HARD-ASSERT disjointness.
    train_pairs_filtered = [p for p in train_pairs_all if patient_of(p) not in test_patients]
    if len(train_pairs_filtered) != len(train_pairs_all):
        raise AssertionError(
            "Raw train pairs file contains held-out MIMIC-CXR test patients! "
            "Refusing to proceed."
        )

    train_split, val_split, train_pats, val_pats = split_train_val_patients(
        train_pairs_filtered, val_fraction=args.val_fraction, seed=args.seed
    )
    disjoint_audit = assert_patient_disjoint(
        train_pats,
        test_patients,
        val_pats,
        subset_test_patients=subset_test_patients,
    )
    print(f"[mit6:train] HARD patient-disjoint audit PASSED: {disjoint_audit}", flush=True)

    cf_pairs = build_balanced_counterfactual_pairs(
        train_split,
        max_pairs=args.max_train_pairs,
        changed_ratio=args.changed_ratio,
        seed=args.seed,
        same_patient_only=not args.allow_cross_patient_train,
    )
    if args.limit is not None:
        cf_pairs = cf_pairs[: args.limit]
    val_cf = (
        build_balanced_counterfactual_pairs(
            val_split,
            max_pairs=min(args.limit, 20) if args.limit is not None else args.val_eval_n,
            changed_ratio=0.5,
            seed=args.seed + 1,
            same_patient_only=not args.allow_cross_patient_train,
        )
        if val_split
        else []
    )
    print(
        f"[mit6:train] counterfactual pairs={len(cf_pairs)} "
        f"(changed={sum(r['label_changed'] for r in cf_pairs)}) val_cf={len(val_cf)}",
        flush=True,
    )

    model, processor, tokenizer, pad_id, _, device = load_base_medgemma(
        model_id, revision, args.device_map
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
        print(f"[mit6:train] Resumed from step {start_step} (backend={backend})", flush=True)
    else:
        model, backend = apply_lora_adapter(
            model,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            prefer_peft=not args.force_manual_lora,
        )
        print(f"[mit6:train] Initialized fresh LoRA (backend={backend})", flush=True)

    yes_fam = family_token_ids(tokenizer, YES_FAMILY)
    no_fam = family_token_ids(tokenizer, NO_FAMILY)
    yes_ids = torch.tensor(list(yes_fam.values()), device=device)
    no_ids = torch.tensor(list(no_fam.values()), device=device)
    yes_tok_id = int(yes_fam.get("Yes", next(iter(yes_fam.values()))))
    no_tok_id = int(no_fam.get("No", next(iter(no_fam.values()))))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.epochs * len(cf_pairs)
    val_history: list[dict] = []
    if val_cf and start_step == 0:
        base_val = _eval_val_pairs(model, processor, val_cf, yes_ids, no_ids, pad_id, device)
        base_val["step"] = 0
        val_history.append(base_val)
        print(f"[mit6:val:base] {base_val}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()

    adapter_meta = {
        "model": model_id,
        "revision": revision,
        "backend": backend,
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "target_modules": list(LORA_TARGET_MODULES),
        "disjoint_audit": disjoint_audit,
        "n_train_cf_pairs": len(cf_pairs),
        "contrastive_weight": args.contrastive_weight,
        "conflict_sft_weight": args.conflict_sft_weight,
        "margin_target": args.margin_target,
        "seed": args.seed,
        "swap_target": args.swap_target,
    }

    step = 0
    for epoch in range(args.epochs):
        rng_ep = random.Random(args.seed + epoch)
        order = list(range(len(cf_pairs)))
        rng_ep.shuffle(order)
        for idx in order:
            step += 1
            if step <= start_step:
                continue
            rec = cf_pairs[idx]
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

            if step % args.grad_accum == 0 or step == total_steps:
                # Linear warmup (5%) + cosine LR decay
                opt_step = step / max(1, args.grad_accum)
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
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach().item()),
                    "sft_loss": float(sft_l.item()),
                    "contrast_loss": float(ctr_l.item()),
                    "label_changed": bool(rec["label_changed"]),
                }
            )

            if step % args.checkpoint_every == 0 or step == total_steps or guard.triggered:
                if val_cf and step % 400 == 0 and step < total_steps:
                    mid_val = _eval_val_pairs(
                        model, processor, val_cf, yes_ids, no_ids, pad_id, device
                    )
                    mid_val["step"] = step
                    val_history.append(mid_val)
                    print(f"[mit6:val:step{step}] {mid_val}", flush=True)
                save_lora_adapter(model, backend, ckpt_dir, adapter_meta)
                write_safe_json(
                    state_path,
                    {
                        "completed_steps": step,
                        "total_steps": total_steps,
                        "elapsed_seconds": time.time() - t0,
                        "disjoint_audit": disjoint_audit,
                        "val_history": val_history,
                        "history": history[-200:],
                    },
                    context="mit6:train_state",
                )
                print(
                    f"  [mit6:train] step={step}/{total_steps} loss={history[-1]['loss']:.4f} "
                    f"sft={history[-1]['sft_loss']:.4f} ctr={history[-1]['contrast_loss']:.4f}",
                    flush=True,
                )
                if guard.triggered:
                    print("[mit6:train] Exiting cleanly on SIGUSR1 after checkpoint", flush=True)
                    raise SystemExit(0)

    final_dir = save_dir / "adapter_final"
    if val_cf:
        val_summary = _eval_val_pairs(model, processor, val_cf, yes_ids, no_ids, pad_id, device)
        val_summary["step"] = total_steps
        val_history.append(dict(val_summary))
        val_summary["history"] = list(val_history)
        write_safe_json(save_dir / "val_metrics.json", val_summary, context="mit6:val_metrics")
        print(f"[mit6:val:final] {val_summary}", flush=True)

    save_lora_adapter(model, backend, final_dir, adapter_meta)
    done_flag.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    print(f"[mit6:train] Saved final adapter -> {final_dir}", flush=True)
    return final_dir


def eval_pair_set(
    pairs: list[Pair],
    subset_indices: list[int],
    arm: str,
    tag: str,
    out_path: Path,
    model,
    processor,
    tokenizer,
    yes_ids,
    no_ids,
    eos_ids: list[int],
    pad_id: int,
    device,
    *,
    model_id: str,
    revision: str,
    batch_size: int,
    max_new_tokens: int,
    checkpoint_every: int,
    overwrite: bool,
    guard: PreemptGuard,
    finding_name: str,
    is_iuxray: bool = False,
) -> None:
    """Evaluate single-pass LoRA under +R (full) or -R (no_report) with 16-case checkpointing."""
    import torch

    existing_by_idx: dict[int, dict] = {}
    if out_path.is_file() and not overwrite:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for row in prev.get("per_case", []):
            existing_by_idx[int(row["pair_index"])] = row
        if len(existing_by_idx) >= len(subset_indices):
            print(f"[mit6:eval:{tag}:{arm}] complete ({len(existing_by_idx)}), skipping", flush=True)
            return

    todo = [i for i in subset_indices if i not in existing_by_idx]
    started = datetime.now(timezone.utc)
    t0 = time.time()
    pbs = max(1, int(batch_size))

    def _load_pair(orig_idx: int):
        p = pairs[orig_idx]
        return (
            default_image_loader(p.concordant_image_id),
            default_image_loader(p.discordant_image_id),
        )

    def _flush() -> None:
        ordered = [existing_by_idx[i] for i in subset_indices if i in existing_by_idx]
        payload = {
            "experiment": "Wave 5A MIT-6 Counterfactual Contrastive LoRA Evaluation",
            "tag": tag,
            "finding": finding_name,
            "arm": arm,
            "model": model_id,
            "revision": revision,
            "answer_instruction": ANSWER_INSTRUCTION,
            "n_pairs_target": len(subset_indices),
            "n_pairs_done": len(ordered),
            "n_patients": len({r["patient"] for r in ordered}),
            "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "per_case": ordered,
        }
        write_safe_json(out_path, payload, context=f"mit6:eval:{tag}:{arm}")

    with ThreadPoolExecutor(max_workers=8) as img_pool:
        prefetch = max(16, pbs * 2)
        futs = [img_pool.submit(_load_pair, idx) for idx in todo[:prefetch]]
        nxt = min(prefetch, len(todo))
        since_ckpt = 0

        for start in range(0, len(todo), pbs):
            chunk = todo[start : start + pbs]
            batch_inputs = []
            for orig_idx in chunk:
                img_c, img_d = futs.pop(0).result()
                if nxt < len(todo):
                    futs.append(img_pool.submit(_load_pair, todo[nxt]))
                    nxt += 1
                pair = pairs[orig_idx]
                q_with_instr = f"{pair.question} {ANSWER_INSTRUCTION}"
                if arm == "full":
                    q_pair = dataclasses.replace(pair, question=q_with_instr)
                    text = question_for(q_pair)
                elif arm == "no_report":
                    text = f"Question: {q_with_instr}"
                else:
                    raise ValueError(f"Unsupported eval arm: {arm}")

                for img in (img_c, img_d):
                    batch_inputs.append(
                        processor.apply_chat_template(
                            messages_for(img, text),
                            add_generation_prompt=True,
                            tokenize=True,
                            return_dict=True,
                            return_tensors="pt",
                        )
                    )

            batched, n_prompt = _collate_left_pad(batch_inputs, pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **batched,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            logp = torch.log_softmax(g.logits[0].float(), dim=-1)
            new_seqs = g.sequences[:, n_prompt:]

            for b_i, orig_idx in enumerate(chunk):
                pair = pairs[orig_idx]
                sides: dict[str, dict] = {}
                for s_off, side in enumerate(("concordant", "discordant")):
                    bi = 2 * b_i + s_off
                    lp_yes = float(torch.logsumexp(logp[bi, yes_ids], dim=0).item())
                    lp_no = float(torch.logsumexp(logp[bi, no_ids], dim=0).item())
                    dec_txt = tokenizer.decode(new_seqs[bi].tolist(), skip_special_tokens=True)
                    sides[side] = {
                        "family": "yes" if lp_yes >= lp_no else "no",
                        "generated": parse_generated_answer(dec_txt),
                        "gen_text": dec_txt.replace("\u2014", " - "),
                        "logp_yes": lp_yes,
                        "logp_no": lp_no,
                        "margin": lp_yes - lp_no,
                    }
                pat_id = (
                    pair.case_id.split("__")[0]
                    if is_iuxray
                    else pseudonymize_id(patient_of(pair), "p")
                )
                case_pseudo = (
                    pair.case_id if is_iuxray else pseudonymize_id(pair.case_id, "img")
                )
                existing_by_idx[orig_idx] = {
                    "pair_index": orig_idx,
                    "case_id": case_pseudo,
                    "patient": pat_id,
                    "finding": finding_name,
                    "answer": pair.answer,
                    "discordant_answer": pair.discordant_answer,
                    "concordant": sides["concordant"],
                    "discordant": sides["discordant"],
                }

            since_ckpt += len(chunk)
            if (
                since_ckpt >= checkpoint_every
                or start + len(chunk) >= len(todo)
                or guard.triggered
            ):
                _flush()
                since_ckpt = 0
                print(
                    f"  [mit6:eval:{tag}:{arm}] {len(existing_by_idx)}/{len(subset_indices)} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )
                if guard.triggered:
                    print("[mit6:eval] Exiting cleanly on SIGUSR1 after checkpoint", flush=True)
                    raise SystemExit(0)


def run_eval_worker(args: argparse.Namespace, guard: PreemptGuard, lora_dir: Path) -> None:
    import torch

    model_id, revision = resolve_model_spec(args.model)
    model, processor, tokenizer, pad_id, eos_ids, device = load_base_medgemma(
        model_id, revision, args.device_map
    )
    model, backend = load_lora_adapter(model, lora_dir)
    model.eval()
    print(f"[mit6:eval] Loaded LoRA ({backend}) from {lora_dir}", flush=True)

    yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
    no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

    findings = list(FINDINGS_6) if args.eval_protocol == "6f" else list(FINDINGS_13_SLUGS)
    if args.findings:
        findings = list(args.findings)

    test_manifest = args.manifest or manifest_beside(args.pairs_dir, "test")
    pairs_by_f = {
        f: load_pairs(args.pairs_dir / f"mimic_test_{f}.json", f, test_manifest) for f in findings
    }
    ref_pairs = pairs_by_f[findings[0]]
    if args.limit is not None:
        subset_indices = list(range(min(args.limit, len(ref_pairs))))
    elif args.eval_protocol == "6f":
        subset_indices = select_patient_complete_subset(ref_pairs, args.target_n, seed=args.seed)
    else:
        subset_indices = list(range(len(ref_pairs)))

    eval_dir = args.save_dir / "eval_mimic"
    for arm in args.eval_arms:
        for f in findings:
            eval_pair_set(
                pairs_by_f[f],
                subset_indices,
                arm,
                f"mimic_{f}",
                eval_dir / f / f"{arm}.json",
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
                max_new_tokens=args.generate,
                checkpoint_every=args.checkpoint_every,
                overwrite=args.overwrite,
                guard=guard,
                finding_name=f,
                is_iuxray=False,
            )

    if args.iuxray_pairs is not None and args.iuxray_pairs.is_file():
        iu_pairs = [Pair(**r) for r in json.loads(args.iuxray_pairs.read_text())]
        iu_indices = (
            list(range(min(args.limit, len(iu_pairs))))
            if args.limit is not None
            else list(range(len(iu_pairs)))
        )
        iu_dir = args.save_dir / "eval_iuxray"
        for arm in args.eval_arms:
            eval_pair_set(
                iu_pairs,
                iu_indices,
                arm,
                "iuxray",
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
                max_new_tokens=args.generate,
                checkpoint_every=args.checkpoint_every,
                overwrite=args.overwrite,
                guard=guard,
                finding_name="iuxray_13q",
                is_iuxray=True,
            )


def _summarize_iuxray(iu_dir: Path, n_boot: int, seed: int) -> dict | None:
    full_p = iu_dir / "full.json"
    nr_p = iu_dir / "no_report.json"
    if not full_p.is_file():
        return None
    full_rows = json.loads(full_p.read_text(encoding="utf-8"))["per_case"]
    nr_rows = (
        json.loads(nr_p.read_text(encoding="utf-8"))["per_case"] if nr_p.is_file() else full_rows
    )
    pats = np.array([r["patient"] for r in full_rows])
    boot = PatientBoot(pats, n_boot, seed)
    out: dict[str, dict] = {"n_trials": len(full_rows), "n_reports": len(np.unique(pats))}
    for readout in ("generated", "family"):
        fc = np.array([r["concordant"][readout] for r in full_rows], dtype=object)
        fd = np.array([r["discordant"][readout] for r in full_rows], dtype=object)
        nc = np.array([r["concordant"][readout] for r in nr_rows], dtype=object)
        nd = np.array([r["discordant"][readout] for r in nr_rows], dtype=object)
        valid_f = np.not_equal(fc, None) & np.not_equal(fd, None)
        valid_n = np.not_equal(nc, None) & np.not_equal(nd, None)
        fp, fb = ratio(boot, (fc != fd) & valid_f, valid_f)
        np_, nb = ratio(boot, (nc != nd) & valid_n, valid_n)
        out[readout] = {
            "full_flip_rate": stat(fp, fb),
            "no_report_flip_rate": stat(np_, nb),
            "delta_full_minus_noreport": stat(fp - np_, fb - nb),
        }
    return out


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    model_id, revision = resolve_model_spec(args.model)
    findings = list(FINDINGS_6) if args.eval_protocol == "6f" else list(FINDINGS_13_SLUGS)
    if args.findings:
        findings = list(args.findings)

    eval_dir = args.save_dir / "eval_mimic"
    input_paths: list[Path] = []
    rows_by_arm: dict[str, list[dict]] = {arm: [] for arm in args.eval_arms}
    test_manifest = args.manifest or manifest_beside(args.pairs_dir, "test")
    swapped_full: list[str] = []

    for arm in args.eval_arms:
        for f in findings:
            p = eval_dir / f / f"{arm}.json"
            if not p.is_file():
                raise SystemExit(f"Missing evaluation file: {p}")
            input_paths.append(p)
            rows = json.loads(p.read_text(encoding="utf-8"))["per_case"]
            rows_by_arm[arm].extend(rows)
            if arm == "full":
                # asked-finding label of the swapped study; the stored field is not read
                swapped_full.extend(
                    asked_labels(rows, f, args.pairs_dir / f"mimic_test_{f}.json", test_manifest)
                )

    full_rows = rows_by_arm["full"]
    nr_rows = rows_by_arm.get("no_report", full_rows)
    pats = np.array([r["patient"] for r in full_rows])
    ac = np.array([r["answer"] for r in full_rows], dtype=object)
    ad = np.array(swapped_full, dtype=object)
    boot = PatientBoot(pats, args.n_boot, args.seed)

    meta_path = args.save_dir / "adapter_final" / "mit6_adapter_meta.json"
    adapter_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    summary: dict = {
        "experiment": "Wave 5A MIT-6 Counterfactual Contrastive LoRA",
        "model": model_id,
        "revision": revision,
        "eval_protocol": args.eval_protocol,
        "findings": findings,
        "n_trials": len(full_rows),
        "n_patients": len(np.unique(pats)),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "adapter_meta": adapter_meta,
        "readouts": {},
    }

    for readout in ("generated", "family"):
        fc = np.array([r["concordant"][readout] for r in full_rows], dtype=object)
        fd = np.array([r["discordant"][readout] for r in full_rows], dtype=object)
        nc = np.array([r["concordant"][readout] for r in nr_rows], dtype=object)
        nd = np.array([r["discordant"][readout] for r in nr_rows], dtype=object)
        ff = (fc != fd) & np.not_equal(fc, None) & np.not_equal(fd, None)
        nf = (nc != nd) & np.not_equal(nc, None) & np.not_equal(nd, None)
        summary["readouts"][readout] = {
            "mit6_full": _boot_metrics(boot, fc, fd, ac, ad, ff, nf),
            "mit6_no_report": _boot_metrics(boot, nc, nd, ac, ad, ff, nf),
        }

    iu_summary = _summarize_iuxray(args.save_dir / "eval_iuxray", args.n_boot, args.seed)
    if iu_summary is not None:
        summary["iuxray_zero_shot"] = iu_summary

    write_safe_json(args.save_dir / "summary.json", summary, context="mit6:summary")
    g = summary["readouts"]["generated"]
    print(
        f"[mit6:summary] +R flip={100*g['mit6_full']['flip_rate']['point']:.2f}%, "
        f"disc_acc={100*g['mit6_full']['changed_label_discordant_accuracy']['point']:.2f}%, "
        f"conc_bal={100*g['mit6_full']['concordant_balanced_accuracy']['point']:.2f}%",
        flush=True,
    )

    if not args.write_record:
        return

    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    slug = "mg4b" if model_id == MG4B_MODEL else "mg27b"
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-w5a-mit6-{slug}-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="mit6:record_summary")

    tex_lines = [
        f"% Wave 5A MIT-6 Counterfactual Contrastive LoRA ({model_id})",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Arm & $n$ & Flip rate & Changed-label disc. acc. & Concordant bal. acc. \\",
        r"\midrule",
    ]
    for label_tex, key in (
        ("MIT-6 LoRA (+R)", "mit6_full"),
        ("MIT-6 LoRA (-R)", "mit6_no_report"),
    ):
        m = g[key]
        tex_lines.append(
            f"{label_tex} & {m['n_trials']:,} & "
            f"{100*m['flip_rate']['point']:.2f}\\% "
            f"[{100*m['flip_rate']['low']:.2f}, {100*m['flip_rate']['high']:.2f}] & "
            f"{100*m['changed_label_discordant_accuracy']['point']:.2f}\\% & "
            f"{100*m['concordant_balanced_accuracy']['point']:.2f}\\% "
            f"[{100*m['concordant_balanced_accuracy']['low']:.2f}, "
            f"{100*m['concordant_balanced_accuracy']['high']:.2f}] \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (od / "metrics" / "tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    in_lines = [f"{sha256_file(p)}  {p.resolve().relative_to(ROOT)}" for p in input_paths]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n", encoding="utf-8")

    env_lines = [
        "# generated by scripts/run_wave5a_mit6_lora.py --summarize --write-record",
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
        "n_trials": len(full_rows),
        "n_patients": len(np.unique(pats)),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "mit6_full_flip": g["mit6_full"]["flip_rate"]["point"],
        "mit6_full_flip_ci95_low": g["mit6_full"]["flip_rate"]["low"],
        "mit6_full_flip_ci95_high": g["mit6_full"]["flip_rate"]["high"],
        "mit6_full_conc_bal_acc": g["mit6_full"]["concordant_balanced_accuracy"]["point"],
        "mit6_full_chg_disc_acc": g["mit6_full"]["changed_label_discordant_accuracy"]["point"],
        "mit6_no_report_flip": g["mit6_no_report"]["flip_rate"]["point"],
    }
    if iu_summary is not None:
        flat_metrics["iuxray_full_flip"] = iu_summary["generated"]["full_flip_rate"]["point"]
        flat_metrics["iuxray_no_report_flip"] = iu_summary["generated"]["no_report_flip_rate"][
            "point"
        ]

    ref_pairs_file = args.pairs_dir / f"mimic_test_{findings[0]}.json"
    ref_sha = (
        sha256_file(ref_pairs_file)
        if ref_pairs_file.is_file()
        else sha256_file(input_paths[0])
    )
    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            f"Wave 5A MIT-6 Counterfactual Contrastive LoRA ({model_id}) trained on strictly "
            "patient-disjoint MIMIC-CXR train pairs and evaluated single-pass on held-out "
            "MIMIC-CXR test patients and zero-shot IU X-Ray."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": [
            f"python scripts/run_wave5a_mit6_lora.py --model {args.model} --summarize --write-record",
        ],
        "model": {"name": model_id, "revision": revision},
        "method": {
            "readout": "forced_choice_argmax",
            "prompt_version": (
                f"MIT-6 bf16 LoRA (r={args.lora_r}, alpha={args.lora_alpha}, SFT + counterfactual "
                "margin contrast) evaluated single-pass under 'Answer with exactly Yes or No.'"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "Patient-disjoint MIMIC-CXR train -> held-out test (+ optional IU X-Ray zero-shot)",
            "manifest_sha256": ref_sha,
            "pairs_sha256": ref_sha,
            "n_cases": len(full_rows) // max(len(findings), 1),
            "seed": args.seed,
            "split_policy": (
                "Hard-asserted zero patient overlap between train/val and held-out MIMIC-CXR "
                "test patients (293 full test / 55 subset)"
            ),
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
            "Single-pass LoRA evaluated on held-out MIMIC-CXR test patients strictly disjoint from training patients; zero-shot external transfer evaluated on IU X-Ray without any IU X-Ray adaptation.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="mit6:run.json")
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
    print(f"[mit6] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="4b", help="4b | 27b | HF model ID")
    ap.add_argument(
        "--train-pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_train.json",
    )
    ap.add_argument(
        "--test-pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test.json",
    )
    ap.add_argument(
        "--subset-test-pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test_atelectasis.json",
    )
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument(
        "--manifest", type=Path, default=None,
        help="MIMIC test manifest whose label column gives each image's positive findings "
             "(default: manifests/mimic_test.csv beside --pairs-dir)",
    )
    ap.add_argument(
        "--train-manifest", type=Path, default=None,
        help="MIMIC train manifest, same role for the training pairs "
             "(default: manifests/mimic_train.csv beside --pairs-dir)",
    )
    ap.add_argument(
        "--swap-target", choices=SWAP_TARGETS, default=DEFAULT_SWAP_TARGET,
        help="training target for the swapped image. asked-finding (default): the swapped "
             "study's own label for the asked finding. pair-flag: the discordant_answer value "
             "stored in the per-finding pairs files, which in files built before 2026-12-09 "
             "is one pair-level change flag shared by all 13 findings; use it only to "
             "reproduce adapters trained before that date. Evaluation is always scored on the "
             "asked-finding label.",
    )
    ap.add_argument(
        "--iuxray-pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/iu-xray/pairs/iuxray.json",
    )
    ap.add_argument(
        "--save-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/wave5/mit6_lora_4b",
    )
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--force-manual-lora", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-train-pairs", type=int, default=2000)
    ap.add_argument("--changed-ratio", type=float, default=0.5)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--val-eval-n", type=int, default=120)
    ap.add_argument("--contrastive-weight", type=float, default=1.5)
    ap.add_argument("--conflict-sft-weight", type=float, default=2.5)
    ap.add_argument("--margin-target", type=float, default=2.5)
    ap.add_argument("--allow-cross-patient-train", action="store_true")
    ap.add_argument("--eval-protocol", choices=("6f", "13q"), default="6f")
    ap.add_argument("--findings", nargs="+", default=None)
    ap.add_argument("--eval-arms", nargs="+", default=["full", "no_report"])
    ap.add_argument("--target-n", type=int, default=600)
    ap.add_argument("--pair-batch-size", type=int, default=8)
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--checkpoint-every", type=int, default=16)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA H200 (mit_normal_gpu, 1x GPU), bfloat16"
    )
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--lora-path", type=Path, default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    guard = PreemptGuard()
    guard.install()
    if args.summarize:
        summarize(args)
        return
    lora_dir = args.lora_path or (args.save_dir / "adapter_final")
    if not args.eval_only:
        lora_dir = train_mit6_lora(args, guard)
    if not args.train_only:
        run_eval_worker(args, guard, lora_dir)


if __name__ == "__main__":
    main()
