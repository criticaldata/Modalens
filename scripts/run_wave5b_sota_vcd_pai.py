#!/usr/bin/env python3
"""Wave 5B: Empirical head-to-head SOTA decoding baselines (VCD and PAI) on MedGemma-27B.

Evaluates on the 400-case stratified MIMIC-CXR MedGemma-27B cohort (282 patients, 300 decisive;
identical subsample to 20260906T125323Z-mimic-report-knockout-6d151be2-seed0):
  1. Baselines: +R (full) and -R (no_report).
  2. VCD (Leng et al., CVPR 2024): Visual Contrastive Decoding with Gaussian-noised image
     contrast under +R for alpha in {0.5, 1.0}.
  3. PAI (Liu et al., ECCV 2024): Pay Attention to Image via image-token attention
     amplification gamma in {1.5, 2.0, 3.0} across decoder layers plus pure-text logit
     subtraction (text-only R, Q contrast).

Checkpoints every 16 cases with automatic resume and clean SIGUSR1 handling. Reports
2,000-rep patient-clustered 95% CIs (seed 0) and writes schema-valid run records.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.lens import TunedLensReadout
from modalens.render import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Condition, Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
)
from scripts.run_report_knockout_sweep import (
    image_token_positions_row,
    stratified_subsample,
)
from scripts.run_second_family import assert_no_raw_mimic_ids, pseudonymize_id
from scripts.runrecord import schema_errors
from scripts.summarize_asked_finding_rescoring import PatientBoot, ratio, stat

ROOT = Path(__file__).resolve().parents[1]

VCD_ALPHAS = (0.5, 1.0)
PAI_GAMMAS = (1.5, 2.0, 3.0)
PAI_TEXT_ALPHAS = (0.0, 1.0)


class PreemptGuard:
    def __init__(self) -> None:
        self.triggered = False

    def _handler(self, _signum, _frame) -> None:
        self.triggered = True
        print("[w5b:vcd-pai] SIGUSR1 received; saving checkpoint and exiting", flush=True)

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


def add_gaussian_noise_ddpm(
    img_array: np.ndarray,
    *,
    noise_step: int = 500,
    num_steps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    """Apply deterministic DDPM Gaussian forward diffusion noise (Leng et al., CVPR 2024)."""
    if not (0 <= noise_step < num_steps):
        raise ValueError(f"noise_step must be in [0, {num_steps - 1}], got {noise_step}")
    betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bar = float(np.cumprod(alphas)[noise_step])

    x = np.asarray(img_array, dtype=np.float64)
    scale_255 = x.max() > 1.0 if x.size else False
    x_norm = (x / 127.5 - 1.0) if scale_255 else (x * 2.0 - 1.0)

    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(size=x_norm.shape)
    noisy = math.sqrt(alpha_bar) * x_norm + math.sqrt(1.0 - alpha_bar) * eps
    noisy = np.clip(noisy, -1.0, 1.0)
    if scale_255:
        return np.round((noisy + 1.0) * 127.5).astype(np.uint8)
    return ((noisy + 1.0) * 0.5).astype(np.float32)


def vcd_contrastive_logits(
    logits_clean: np.ndarray,
    logits_noised: np.ndarray,
    alpha: float,
    *,
    apc_beta: float = 0.0,
) -> np.ndarray:
    """Compute VCD contrastive logits (Leng et al., CVPR 2024 Eq. 4).

    logits_vcd = (1 + alpha) * logits_clean - alpha * logits_noised,
    with optional Adaptive Plausibility Constraint (APC) masking tokens with
    P_clean(y) < apc_beta * max(P_clean).
    """
    lc = np.asarray(logits_clean, dtype=np.float64)
    ln = np.asarray(logits_noised, dtype=np.float64)
    if lc.shape != ln.shape:
        raise ValueError(f"Shape mismatch: {lc.shape} vs {ln.shape}")
    out = (1.0 + float(alpha)) * lc - float(alpha) * ln
    if apc_beta > 0.0:
        shifted = lc - np.max(lc, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        cutoff = math.log(float(apc_beta)) + np.max(log_probs, axis=-1, keepdims=True)
        out = np.where(log_probs >= cutoff, out, -np.inf)
    return out


def vcd_margin(margin_clean: float, margin_noised: float, alpha: float) -> float:
    """Binary yes/no margin form of VCD contrastive decoding."""
    return float((1.0 + float(alpha)) * float(margin_clean) - float(alpha) * float(margin_noised))


def pai_attention_bias(gamma: float) -> float:
    """Pre-softmax additive bias +log(gamma) implementing multiplicative image attention scaling."""
    g = float(gamma)
    if g <= 0.0:
        raise ValueError(f"PAI gamma must be > 0, got {gamma}")
    return float(math.log(g))


def pai_contrastive_logits(
    logits_amplified: np.ndarray,
    logits_text_only: np.ndarray,
    alpha_text: float = 1.0,
) -> np.ndarray:
    """Compute PAI contrastive logits combining image-amplified and pure-text logits."""
    la = np.asarray(logits_amplified, dtype=np.float64)
    lt = np.asarray(logits_text_only, dtype=np.float64)
    if la.shape != lt.shape:
        raise ValueError(f"Shape mismatch: {la.shape} vs {lt.shape}")
    a = float(alpha_text)
    return (1.0 + a) * la - a * lt


def pai_margin(margin_amplified: float, margin_text_only: float, alpha_text: float = 1.0) -> float:
    """Binary yes/no margin form of PAI pure-text logit subtraction."""
    a = float(alpha_text)
    return float((1.0 + a) * float(margin_amplified) - a * float(margin_text_only))


class PAIImageAttnHook:
    """Forward pre-hook on self_attn applying additive +log(gamma) bias to image keys."""

    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.enabled = False
        self.gamma: float = 1.0
        self.image_positions: np.ndarray | None = None

    def __call__(self, module, args, kwargs):
        import torch

        mask = kwargs.get("attention_mask")
        if mask is None:
            raise RuntimeError(
                f"Layer {self.layer_index} received attention_mask=None; require eager attention"
            )
        if (
            not self.enabled
            or self.gamma == 1.0
            or self.image_positions is None
            or len(self.image_positions) == 0
        ):
            return None

        mask = mask.clone()
        neg = torch.finfo(mask.dtype).min
        img_k = torch.as_tensor(self.image_positions, device=mask.device, dtype=torch.long)
        bias = pai_attention_bias(self.gamma)
        sub = mask[..., :, img_k]
        unmasked = sub > (neg / 2)
        mask[..., :, img_k] = torch.where(unmasked, sub + bias, sub)
        kwargs["attention_mask"] = mask
        return args, kwargs


def _eval_margin_arm(
    boot: PatientBoot,
    mc: np.ndarray,
    md: np.ndarray,
    ac: np.ndarray,
    ad: np.ndarray,
) -> dict:
    pc = np.where(mc >= 0.0, "yes", "no")
    pd = np.where(md >= 0.0, "yes", "no")
    allm = np.ones(len(mc), dtype=bool)
    changed = (ac != ad) & np.not_equal(ac, None) & np.not_equal(ad, None)
    unchanged = (ac == ad) & np.not_equal(ac, None) & np.not_equal(ad, None)
    pos_c = ac == "yes"
    neg_c = ac == "no"

    fp, fb = ratio(boot, pc != pd, allm)
    cfp, cfb = ratio(boot, (pc != pd) & changed, changed)
    ufp, ufb = ratio(boot, (pc != pd) & unchanged, unchanged)
    da_p, da_b = ratio(boot, (pd == ad) & changed, changed)
    sens_p, sens_b = ratio(boot, (pc == "yes") & pos_c, pos_c)
    spec_p, spec_b = ratio(boot, (pc == "no") & neg_c, neg_c)
    return {
        "n_cases": len(mc),
        "flip_rate": stat(fp, fb),
        "changed_label_flip_rate": stat(cfp, cfb),
        "unnecessary_flip_rate": stat(ufp, ufb),
        "changed_label_discordant_accuracy": stat(da_p, da_b),
        "concordant_balanced_accuracy": stat(0.5 * (sens_p + spec_p), 0.5 * (sens_b + spec_b)),
    }


def run_worker(args: argparse.Namespace, guard: PreemptGuard) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, strata = stratified_subsample(all_pairs, args.limit, args.seed, args.decisive_share)
    if args.smoke_limit is not None:
        pairs = pairs[: args.smoke_limit]

    out_path = args.out_raw
    existing_by_idx: dict[int, dict] = {}
    if out_path.is_file() and not args.overwrite:
        for row in json.loads(out_path.read_text(encoding="utf-8")).get("cases", []):
            existing_by_idx[int(row["index"])] = row
        if len(existing_by_idx) >= len(pairs):
            print(f"[w5b:vcd-pai] complete ({len(existing_by_idx)}), skipping", flush=True)
            return

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            device_map=args.device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        ).to("cuda")
    model.eval()
    device = next(model.parameters()).device
    yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
    no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

    decoder = TunedLensReadout.unwrap_text_decoder(model)
    decoder_core = getattr(decoder, "model", decoder)
    layers = decoder_core.layers
    hooks = [PAIImageAttnHook(i) for i in range(len(layers))]
    handles = [
        layers[i].self_attn.register_forward_pre_hook(hooks[i], with_kwargs=True)
        for i in range(len(layers))
    ]

    def _clear_hooks() -> None:
        for h in hooks:
            h.enabled = False
            h.gamma = 1.0
            h.image_positions = None

    def _to_device(inp: dict) -> dict:
        return {
            k: (
                v.to(device=device, dtype=model.dtype)
                if hasattr(v, "to") and torch.is_floating_point(v)
                else (v.to(device=device) if hasattr(v, "to") else v)
            )
            for k, v in inp.items()
        }

    def _forward_margin(inp: dict) -> tuple[float, float, float]:
        with torch.inference_mode():
            out = model(**_to_device(inp))
        lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        lp_y = float(torch.logsumexp(lp[yes_ids], dim=0).item())
        lp_n = float(torch.logsumexp(lp[no_ids], dim=0).item())
        return lp_y - lp_n, lp_y, lp_n

    t0 = time.time()
    todo = [i for i in range(len(pairs)) if i not in existing_by_idx]
    since_ckpt = 0

    try:
        for pos, i in enumerate(todo):
            p = pairs[i]
            img_c = default_image_loader(p.image_for(Condition.CONCORDANT))
            img_d = default_image_loader(p.image_for(Condition.DISCORDANT))

            q_full = f"{question_for(p)} {ANSWER_INSTRUCTION}"
            q_norep = f"Question: {p.question} {ANSWER_INSTRUCTION}"

            # Pure-text (+R without image) for PAI text subtraction
            _clear_hooks()
            text_only_msgs = [{"role": "user", "content": [{"type": "text", "text": q_full}]}]
            in_txt = processor.apply_chat_template(
                text_only_msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            m_text_only, _, _ = _forward_margin(in_txt)

            side_data: dict[str, dict] = {}
            for side_name, img in (("concordant", img_c), ("discordant", img_d)):
                _clear_hooks()
                in_full = processor.apply_chat_template(
                    messages_for(img, q_full),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                in_nr = processor.apply_chat_template(
                    messages_for(img, q_norep),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                m_full, _, _ = _forward_margin(in_full)
                m_nr, _, _ = _forward_margin(in_nr)

                # VCD Gaussian-noised image pass under +R
                noisy_arr = add_gaussian_noise_ddpm(
                    np.asarray(img.convert("RGB")),
                    noise_step=args.vcd_noise_step,
                    seed=args.seed * 10000 + i * 2 + (0 if side_name == "concordant" else 1),
                )
                noisy_img = Image.fromarray(noisy_arr)
                in_noisy = processor.apply_chat_template(
                    messages_for(noisy_img, q_full),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                m_noisy, _, _ = _forward_margin(in_noisy)

                # PAI image-token attention amplification passes
                img_pos = image_token_positions_row(
                    in_full["input_ids"][0].cpu().numpy(),
                    in_full["token_type_ids"][0].cpu().numpy()
                    if "token_type_ids" in in_full
                    else None,
                )
                pai_raw: dict[str, float] = {}
                for gamma in args.pai_gammas:
                    for h in hooks:
                        h.enabled = True
                        h.gamma = float(gamma)
                        h.image_positions = img_pos
                    m_amp, _, _ = _forward_margin(in_full)
                    pai_raw[f"gamma_{gamma:g}"] = m_amp
                _clear_hooks()

                side_data[side_name] = {
                    "margin_full": m_full,
                    "margin_no_report": m_nr,
                    "margin_vcd_noised": m_noisy,
                    "margin_text_only": m_text_only,
                    "pai_amplified": pai_raw,
                }

            existing_by_idx[i] = {
                "index": i,
                "case_id": pseudonymize_id(p.case_id, "img"),
                "patient": pseudonymize_id(patient_of(p), "p"),
                "answer": p.answer,
                "discordant_answer": p.discordant_answer,
                "concordant": side_data["concordant"],
                "discordant": side_data["discordant"],
            }
            since_ckpt += 1
            if since_ckpt >= args.checkpoint_every or pos == len(todo) - 1 or guard.triggered:
                ordered = [existing_by_idx[k] for k in sorted(existing_by_idx)]
                write_safe_json(
                    out_path,
                    {
                        "experiment": "Wave 5B SOTA Baselines: VCD and PAI on MedGemma-27B",
                        "model": args.model,
                        "revision": args.revision,
                        "vcd_noise_step": args.vcd_noise_step,
                        "vcd_alphas": list(args.vcd_alphas),
                        "pai_gammas": list(args.pai_gammas),
                        "strata": strata,
                        "n_target": len(pairs),
                        "n_done": len(ordered),
                        "cases": ordered,
                    },
                    context="w5b:vcd-pai:raw",
                )
                since_ckpt = 0
                print(
                    f"  [w5b:vcd-pai] {len(ordered)}/{len(pairs)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
                if guard.triggered:
                    raise SystemExit(0)
    finally:
        for handle in handles:
            handle.remove()


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    if not args.out_raw.is_file():
        raise SystemExit(f"Missing raw output: {args.out_raw}")
    raw = json.loads(args.out_raw.read_text(encoding="utf-8"))
    rows = raw["cases"]
    pats = np.array([r["patient"] for r in rows])
    ac = np.array([r["answer"] for r in rows], dtype=object)
    ad = np.array([r["discordant_answer"] for r in rows], dtype=object)
    boot = PatientBoot(pats, args.n_boot, args.seed)

    mc_full = np.array([r["concordant"]["margin_full"] for r in rows], dtype=float)
    md_full = np.array([r["discordant"]["margin_full"] for r in rows], dtype=float)
    mc_nr = np.array([r["concordant"]["margin_no_report"] for r in rows], dtype=float)
    md_nr = np.array([r["discordant"]["margin_no_report"] for r in rows], dtype=float)
    mc_noisy = np.array([r["concordant"]["margin_vcd_noised"] for r in rows], dtype=float)
    md_noisy = np.array([r["discordant"]["margin_vcd_noised"] for r in rows], dtype=float)
    mc_txt = np.array([r["concordant"]["margin_text_only"] for r in rows], dtype=float)
    md_txt = np.array([r["discordant"]["margin_text_only"] for r in rows], dtype=float)

    arms_summary: dict[str, dict] = {
        "full": _eval_margin_arm(boot, mc_full, md_full, ac, ad),
        "no_report": _eval_margin_arm(boot, mc_nr, md_nr, ac, ad),
    }

    for alpha in args.vcd_alphas:
        v_c = np.array([vcd_margin(a, b, alpha) for a, b in zip(mc_full, mc_noisy)])
        v_d = np.array([vcd_margin(a, b, alpha) for a, b in zip(md_full, md_noisy)])
        arms_summary[f"vcd_alpha_{alpha:g}"] = _eval_margin_arm(boot, v_c, v_d, ac, ad)

    for gamma in args.pai_gammas:
        gkey = f"gamma_{gamma:g}"
        amp_c = np.array([r["concordant"]["pai_amplified"][gkey] for r in rows], dtype=float)
        amp_d = np.array([r["discordant"]["pai_amplified"][gkey] for r in rows], dtype=float)
        for alpha_t in PAI_TEXT_ALPHAS:
            p_c = np.array([pai_margin(a, t, alpha_t) for a, t in zip(amp_c, mc_txt)])
            p_d = np.array([pai_margin(a, t, alpha_t) for a, t in zip(amp_d, md_txt)])
            arms_summary[f"pai_gamma_{gamma:g}_text_{alpha_t:g}"] = _eval_margin_arm(
                boot, p_c, p_d, ac, ad
            )

    summary = {
        "experiment": "Wave 5B SOTA Decoding Baselines: VCD and PAI on MedGemma-27B",
        "model": raw.get("model", args.model),
        "revision": raw.get("revision", args.revision),
        "n_cases": len(rows),
        "n_patients": len(np.unique(pats)),
        "vcd_noise_step": raw.get("vcd_noise_step", args.vcd_noise_step),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "arms": arms_summary,
    }
    write_safe_json(args.out_raw.parent / "summary.json", summary, context="w5b:vcd-pai:summary")
    print(json.dumps({k: v["flip_rate"] for k, v in arms_summary.items()}, indent=2), flush=True)

    if not args.write_record:
        return

    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-w5b-sota-vcd-pai-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="w5b:vcd-pai:record_summary")

    tex_lines = [
        "% Wave 5B VCD & PAI head-to-head on 400-case MedGemma-27B cohort",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & Flip rate & Chg. disc. acc. & Conc. bal. acc. \\",
        r"\midrule",
    ]
    for k, m in arms_summary.items():
        tex_lines.append(
            f"{k} & {100*m['flip_rate']['point']:.2f}\\% & "
            f"{100*m['changed_label_discordant_accuracy']['point']:.2f}\\% & "
            f"{100*m['concordant_balanced_accuracy']['point']:.2f}\\% \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (od / "metrics" / "tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    (od / "inputs.sha256").write_text(
        f"{sha256_file(args.out_raw)}  {args.out_raw.resolve().relative_to(ROOT)}\n",
        encoding="utf-8",
    )
    env_lines = [
        "# generated by scripts/run_wave5b_sota_vcd_pai.py --summarize --write-record",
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
        "n_cases": len(rows),
        "n_patients": len(np.unique(pats)),
        "n_boot": args.n_boot,
        "seed": args.seed,
    }
    for k, m in arms_summary.items():
        flat_metrics[f"{k}_flip"] = m["flip_rate"]["point"]
        flat_metrics[f"{k}_chg_disc_acc"] = m["changed_label_discordant_accuracy"]["point"]
        flat_metrics[f"{k}_conc_bal_acc"] = m["concordant_balanced_accuracy"]["point"]

    ref_sha = sha256_file(args.pairs) if args.pairs.is_file() else sha256_file(args.out_raw)
    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "Wave 5B empirical head-to-head comparison of VCD (Gaussian-noised image contrast, "
            "alpha in {0.5, 1.0}) and PAI (image-token attention amplification gamma in "
            "{1.5, 2.0, 3.0} + pure-text logit subtraction) on the 400-case MedGemma-27B cohort."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": ["python scripts/run_wave5b_sota_vcd_pai.py --summarize --write-record"],
        "model": {"name": raw.get("model", args.model), "revision": raw.get("revision", args.revision)},
        "method": {
            "readout": "forced_choice_family_sum_argmax",
            "prompt_version": (
                "VCD (DDPM noise_step=500, alpha in {0.5, 1.0}) and PAI (eager image-token "
                "attention amplification gamma in {1.5, 2.0, 3.0} + pure-text logit subtraction)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "400-case stratified MIMIC-CXR MedGemma-27B cohort",
            "manifest_sha256": ref_sha,
            "pairs_sha256": ref_sha,
            "n_cases": len(rows),
            "seed": args.seed,
            "split_policy": "Stratified 400-case subsample (seed=0, decisive_share=0.75), 2,000-rep patient-clustered CIs",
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
            "Evaluated on the 400-case stratified MedGemma-27B cohort under eager attention so PAI image-token attention amplification is exact.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="w5b:vcd-pai:run.json")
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
    print(f"[w5b:vcd-pai] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test.json",
    )
    ap.add_argument(
        "--out-raw",
        type=Path,
        default=ROOT / "work/modalens-runs/wave5/w5b_sota_vcd_pai/vcd_pai_n400.json",
    )
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--smoke-limit", type=int, default=None)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--vcd-noise-step", type=int, default=500)
    ap.add_argument("--vcd-alphas", type=float, nargs="+", default=list(VCD_ALPHAS))
    ap.add_argument("--pai-gammas", type=float, nargs="+", default=list(PAI_GAMMAS))
    ap.add_argument("--checkpoint-every", type=int, default=16)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA H200 (mit_normal_gpu, 1x GPU), eager bfloat16"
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
