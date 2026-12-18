#!/usr/bin/env python3
"""Wave 6 G8: Constructive Mechanistic Loop-Closing on MedGemma-27B + MIT-6 (n=400).

Measures layer-by-layer query-to-report vs query-to-image attention mass (R_L, L=0..61)
and Layer-41 visual divergence (1 - cos(h_41(I_orig), h_41(I_swap))) under both +R and -R
for Base MedGemma-27B vs MedGemma-27B + MIT-6 on the exact 400-case stratified MIMIC-CXR
knockout cohort (282 patients, 300 decisive, seed=0), with 2,000-rep patient-clustered
paired bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, default_image_loader, messages_for
from modalens.schema import Condition, Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_mit5a_soft_attn import (
    CHEXPERT_CSV_GZ,
    HEDGING_CSV,
    AttnMassCaptureHook,
    classify_case_certainty,
    load_chexpert_study_table,
    load_hedge_patterns,
)
from scripts.run_report_knockout_sweep import (
    image_token_positions_row,
    report_token_span,
    stratified_subsample,
)
from scripts.run_second_family import pseudonymize_id
from scripts.run_wave5a_mit6_lora import ANSWER_INSTRUCTION, load_lora_adapter
from scripts.wave6_gpu_common import (
    boot_cluster_bal_acc,
    boot_cluster_mean,
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

READ_LAYER = 41
DEFAULT_LORA = ROOT / "work/modalens-runs/wave5/mit6_lora_27b/adapter_final"


def _row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = np.maximum(na * nb, 1e-12)
    return (a * b).sum(axis=-1) / denom


def run_pass(
    *,
    tag: str,
    model,
    processor,
    tokenizer,
    layer_modules,
    pairs: list[Pair],
    chexpert_table: dict,
    hedge_patterns: list,
    yes_ids,
    no_ids,
    device,
    out_path: Path,
) -> dict:
    import torch

    if out_path.is_file():
        print(f"[g8:{tag}] Loaded cached pass from {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    n_layers = len(layer_modules)
    post_hooks = [AttnMassCaptureHook(i) for i in range(n_layers)]
    captured_l41: dict[str, torch.Tensor] = {}

    def _l41_hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured_l41["h"] = h[:, -1, :].detach().float().cpu()

    handles = [
        layer_modules[i].self_attn.register_forward_hook(post_hooks[i])
        for i in range(n_layers)
    ]
    handles.append(layer_modules[READ_LAYER].register_forward_hook(_l41_hook))

    def _clear():
        for ph in post_hooks:
            ph.capture = False
            ph.last_stats = None
        captured_l41.clear()

    def _to_dev(inp: dict) -> dict:
        out = {}
        for k, v in inp.items():
            if not hasattr(v, "to"):
                out[k] = v
            elif torch.is_floating_point(v):
                out[k] = v.to(device=device, dtype=model.dtype)
            else:
                out[k] = v.to(device=device)
        return out

    def _load_imgs(pair: Pair):
        paths = [pair.image_for(c) for c in (Condition.CONCORDANT, Condition.DISCORDANT)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(default_image_loader, paths))

    def _render(pair: Pair, drop_report: bool, images):
        text = (
            f"Question: {pair.question} {ANSWER_INSTRUCTION}"
            if drop_report
            else f"Report: {pair.report}\n\nQuestion: {pair.question} {ANSWER_INSTRUCTION}"
        )
        singles = [
            processor.apply_chat_template(
                messages_for(img, text),
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            for img in images
        ]
        if not torch.equal(singles[0]["input_ids"], singles[1]["input_ids"]):
            return None
        if torch.equal(singles[0]["pixel_values"], singles[1]["pixel_values"]):
            return None
        return {
            k: (torch.cat([v, singles[1][k]], dim=0) if torch.is_tensor(v) else v)
            for k, v in singles[0].items()
        }

    def _forward(inp: dict, capture_attn: bool):
        with torch.inference_mode():
            out = model(
                **_to_dev(inp),
                use_cache=False,
                output_attentions=capture_attn,
                output_hidden_states=False,
                return_dict=True,
                logits_to_keep=1,
            )
        logits = out.logits[:, -1, :].float()
        y_lse = torch.logsumexp(logits[:, yes_ids], dim=-1)
        n_lse = torch.logsumexp(logits[:, no_ids], dim=-1)
        margins = (y_lse - n_lse).cpu().tolist()
        preds = ["yes" if m > 0.0 else "no" for m in margins]
        h41 = captured_l41["h"].numpy()
        return preds, [float(m) for m in margins], h41

    rows = []
    t0 = time.time()
    n_skipped = 0
    sliding_window = getattr(model.config.text_config, "sliding_window", None)

    try:
        for idx, pair in enumerate(pairs):
            images = _load_imgs(pair)
            present = _render(pair, drop_report=False, images=images)
            if present is None:
                n_skipped += 1
                continue
            ids = present["input_ids"][0].numpy()
            seq_len = int(ids.shape[0])
            if sliding_window and seq_len > sliding_window:
                n_skipped += 1
                continue
            tt = present["token_type_ids"][0].numpy() if "token_type_ids" in present else None
            img_pos = image_token_positions_row(ids, tt)
            rep_pos = report_token_span(tokenizer, [int(x) for x in ids], img_pos, pair.report)
            answer_pos = seq_len - 1
            blocked = {int(p) for p in img_pos} | {int(p) for p in rep_pos}
            text_queries = np.asarray(
                [p for p in range(1, seq_len) if p not in blocked], dtype=np.int64
            )
            if text_queries.size == 0 or rep_pos.size == 0:
                n_skipped += 1
                continue

            for ph in post_hooks:
                ph.capture = True
                ph.answer_pos = answer_pos
                ph.text_queries = text_queries
                ph.rep_pos = rep_pos
                ph.img_pos = img_pos

            preds_p, margins_p, h41_p = _forward(present, capture_attn=True)
            layer_attn = [ph.last_stats for ph in post_hooks]
            _clear()

            absent = _render(pair, drop_report=True, images=images)
            if absent is None:
                n_skipped += 1
                continue
            preds_a, margins_a, h41_a = _forward(absent, capture_attn=False)
            _clear()

            cos_p = float(_row_cos(h41_p[0:1], h41_p[1:2])[0])
            cos_a = float(_row_cos(h41_a[0:1], h41_a[1:2])[0])
            cert = classify_case_certainty(pair, chexpert_table, hedge_patterns)

            rows.append(
                {
                    "case_pseudo": pseudonymize_id(pair.case_id, "img"),
                    "patient_pseudo": pseudonymize_id(patient_of(pair), "p"),
                    "answer": pair.answer,
                    "discordant_answer": pair.discordant_answer,
                    "decisive": bool(
                        pair.discordant_answer is not None and pair.discordant_answer != pair.answer
                    ),
                    "certainty": cert["certainty_group"],
                    "pred_present": preds_p,
                    "margin_present": margins_p,
                    "pred_absent": preds_a,
                    "margin_absent": margins_a,
                    "l41_cos_present": cos_p,
                    "l41_div_present": float(1.0 - cos_p),
                    "l41_cos_absent": cos_a,
                    "l41_div_absent": float(1.0 - cos_a),
                    "l41_norm_present": [
                        float(np.linalg.norm(h41_p[0])),
                        float(np.linalg.norm(h41_p[1])),
                    ],
                    "layer_attn": layer_attn,
                }
            )
            if (idx + 1) % 40 == 0 or (idx + 1) == len(pairs):
                print(
                    f"[g8:{tag}] {idx + 1}/{len(pairs)} done (kept={len(rows)}, skipped={n_skipped}, {time.time() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()

    payload = {"tag": tag, "n_layers": n_layers, "n_kept": len(rows), "n_skipped": n_skipped, "rows": rows}
    write_strict_json(out_path, payload, context=f"g8:{tag}")
    return payload


def summarize_mech(base_data: dict, mit6_data: dict, *, n_boot: int, seed: int) -> dict:
    base_by_id = {r["case_pseudo"]: r for r in base_data["rows"]}
    mit6_by_id = {r["case_pseudo"]: r for r in mit6_data["rows"]}
    common_ids = [cid for cid in base_by_id if cid in mit6_by_id]
    b_rows = [base_by_id[cid] for cid in common_ids]
    m_rows = [mit6_by_id[cid] for cid in common_ids]
    pats = np.asarray([r["patient_pseudo"] for r in b_rows])
    dec_mask = np.asarray([r["decisive"] for r in b_rows], dtype=bool)
    n_layers = int(base_data["n_layers"])

    def _behavior(rows: list[dict], key: str) -> dict:
        pc = np.asarray([1 if r[key][0] == "yes" else 0 for r in rows])
        pd = np.asarray([1 if r[key][1] == "yes" else 0 for r in rows])
        yc = np.asarray([1 if r["answer"] == "yes" else 0 for r in rows])
        yd = np.asarray([1 if r["discordant_answer"] == "yes" else 0 for r in rows])
        flips = (pc != pd).astype(np.float64)
        chg_acc = (pd[dec_mask] == yd[dec_mask]).astype(np.float64)
        return {
            "flip_rate": boot_cluster_mean(flips, pats, n_boot=n_boot, seed=seed),
            "flip_rate_decisive": boot_cluster_mean(flips[dec_mask], pats[dec_mask], n_boot=n_boot, seed=seed),
            "concordant_balanced_acc": boot_cluster_bal_acc(yc, pc, pats, n_boot=n_boot, seed=seed),
            "changed_discordant_acc": boot_cluster_mean(chg_acc, pats[dec_mask], n_boot=n_boot, seed=seed),
        }

    # Layer-41 visual divergence (1 - cos)
    b_div_p = np.asarray([r["l41_div_present"] for r in b_rows], dtype=np.float64)
    m_div_p = np.asarray([r["l41_div_present"] for r in m_rows], dtype=np.float64)
    b_div_a = np.asarray([r["l41_div_absent"] for r in b_rows], dtype=np.float64)
    m_div_a = np.asarray([r["l41_div_absent"] for r in m_rows], dtype=np.float64)

    l41_summary = {
        "base_present_div": boot_cluster_mean(b_div_p, pats, n_boot=n_boot, seed=seed),
        "mit6_present_div": boot_cluster_mean(m_div_p, pats, n_boot=n_boot, seed=seed),
        "delta_present_div_mit6_minus_base": boot_cluster_mean(m_div_p - b_div_p, pats, n_boot=n_boot, seed=seed),
        "ratio_present_div_mit6_over_base": float(m_div_p.mean() / max(b_div_p.mean(), 1e-12)),
        "base_absent_div": boot_cluster_mean(b_div_a, pats, n_boot=n_boot, seed=seed),
        "mit6_absent_div": boot_cluster_mean(m_div_a, pats, n_boot=n_boot, seed=seed),
        "delta_absent_div_mit6_minus_base": boot_cluster_mean(m_div_a - b_div_a, pats, n_boot=n_boot, seed=seed),
        "base_present_div_decisive": boot_cluster_mean(b_div_p[dec_mask], pats[dec_mask], n_boot=n_boot, seed=seed),
        "mit6_present_div_decisive": boot_cluster_mean(m_div_p[dec_mask], pats[dec_mask], n_boot=n_boot, seed=seed),
        "delta_present_div_decisive": boot_cluster_mean((m_div_p - b_div_p)[dec_mask], pats[dec_mask], n_boot=n_boot, seed=seed),
    }

    # Layer-by-layer R_L (L=0..61): answer query attention to report vs image (average of concordant & discordant views)
    def _extract_layer_arrays(rows: list[dict]):
        ans_rep = np.zeros((len(rows), n_layers), dtype=np.float64)
        ans_img = np.zeros((len(rows), n_layers), dtype=np.float64)
        txt_rep = np.zeros((len(rows), n_layers), dtype=np.float64)
        txt_img = np.zeros((len(rows), n_layers), dtype=np.float64)
        for i, r in enumerate(rows):
            for ell in range(n_layers):
                st = r["layer_attn"][ell]
                ans_rep[i, ell] = 0.5 * (st["ans_rep"][0] + st["ans_rep"][1])
                ans_img[i, ell] = 0.5 * (st["ans_img"][0] + st["ans_img"][1])
                txt_rep[i, ell] = 0.5 * (st["txt_rep"][0] + st["txt_rep"][1])
                txt_img[i, ell] = 0.5 * (st["txt_img"][0] + st["txt_img"][1])
        return ans_rep, ans_img, txt_rep, txt_img

    b_ar, b_ai, b_tr, b_ti = _extract_layer_arrays(b_rows)
    m_ar, m_ai, m_tr, m_ti = _extract_layer_arrays(m_rows)

    eps = 1e-6
    b_rl_ans = b_ar / (b_ai + eps)
    m_rl_ans = m_ar / (m_ai + eps)
    b_share_ans = b_ar / (b_ar + b_ai + eps)
    m_share_ans = m_ar / (m_ar + m_ai + eps)

    per_layer = []
    for ell in range(n_layers):
        per_layer.append(
            {
                "layer": ell,
                "base_ans_rep": float(b_ar[:, ell].mean()),
                "mit6_ans_rep": float(m_ar[:, ell].mean()),
                "base_ans_img": float(b_ai[:, ell].mean()),
                "mit6_ans_img": float(m_ai[:, ell].mean()),
                "base_rl_ans": float(b_rl_ans[:, ell].mean()),
                "mit6_rl_ans": float(m_rl_ans[:, ell].mean()),
                "delta_rl_ans": float((m_rl_ans[:, ell] - b_rl_ans[:, ell]).mean()),
                "base_rep_share_ans": float(b_share_ans[:, ell].mean()),
                "mit6_rep_share_ans": float(m_share_ans[:, ell].mean()),
                "delta_rep_share_ans": float((m_share_ans[:, ell] - b_share_ans[:, ell]).mean()),
                "base_txt_rep": float(b_tr[:, ell].mean()),
                "mit6_txt_rep": float(m_tr[:, ell].mean()),
                "base_txt_img": float(b_ti[:, ell].mean()),
                "mit6_txt_img": float(m_ti[:, ell].mean()),
            }
        )

    # Window aggregates: early L in [0, 22], mid L in [23, 41], late L in [42, 61], full L in [0, 61]
    windows = {}
    for wname, lo_l, hi_l in [("early_0_22", 0, 23), ("mid_23_41", 23, 42), ("late_42_61", 42, n_layers), ("all_0_61", 0, n_layers)]:
        b_rep_w = b_ar[:, lo_l:hi_l].mean(axis=1)
        m_rep_w = m_ar[:, lo_l:hi_l].mean(axis=1)
        b_img_w = b_ai[:, lo_l:hi_l].mean(axis=1)
        m_img_w = m_ai[:, lo_l:hi_l].mean(axis=1)
        b_sh_w = b_share_ans[:, lo_l:hi_l].mean(axis=1)
        m_sh_w = m_share_ans[:, lo_l:hi_l].mean(axis=1)
        b_rl_w = b_rl_ans[:, lo_l:hi_l].mean(axis=1)
        m_rl_w = m_rl_ans[:, lo_l:hi_l].mean(axis=1)
        windows[wname] = {
            "base_ans_rep": boot_cluster_mean(b_rep_w, pats, n_boot=n_boot, seed=seed),
            "mit6_ans_rep": boot_cluster_mean(m_rep_w, pats, n_boot=n_boot, seed=seed),
            "delta_ans_rep": boot_cluster_mean(m_rep_w - b_rep_w, pats, n_boot=n_boot, seed=seed),
            "base_ans_img": boot_cluster_mean(b_img_w, pats, n_boot=n_boot, seed=seed),
            "mit6_ans_img": boot_cluster_mean(m_img_w, pats, n_boot=n_boot, seed=seed),
            "delta_ans_img": boot_cluster_mean(m_img_w - b_img_w, pats, n_boot=n_boot, seed=seed),
            "base_rep_share": boot_cluster_mean(b_sh_w, pats, n_boot=n_boot, seed=seed),
            "mit6_rep_share": boot_cluster_mean(m_sh_w, pats, n_boot=n_boot, seed=seed),
            "delta_rep_share": boot_cluster_mean(m_sh_w - b_sh_w, pats, n_boot=n_boot, seed=seed),
            "base_rl_ans": boot_cluster_mean(b_rl_w, pats, n_boot=n_boot, seed=seed),
            "mit6_rl_ans": boot_cluster_mean(m_rl_w, pats, n_boot=n_boot, seed=seed),
            "delta_rl_ans": boot_cluster_mean(m_rl_w - b_rl_w, pats, n_boot=n_boot, seed=seed),
        }

    return {
        "experiment": "Wave 6 G8 Constructive Mechanistic Loop-Closing (MedGemma-27B Base vs MIT-6)",
        "n_cases": len(common_ids),
        "n_patients": len(set(pats.tolist())),
        "n_decisive": int(dec_mask.sum()),
        "n_layers": n_layers,
        "read_layer": READ_LAYER,
        "n_boot": n_boot,
        "seed": seed,
        "behavior": {
            "base_present": _behavior(b_rows, "pred_present"),
            "mit6_present": _behavior(m_rows, "pred_present"),
            "base_absent": _behavior(b_rows, "pred_absent"),
            "mit6_absent": _behavior(m_rows, "pred_absent"),
        },
        "l41_visual_divergence": l41_summary,
        "attention_windows": windows,
        "per_layer_rl": per_layer,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA)
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave6/g8_mech_mit6")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA H200 (mit_normal_gpu), eager attn bf16")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    started = datetime.now(timezone.utc)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    base_cache = args.work_dir / "base_mech.json"
    mit6_cache = args.work_dir / "mit6_mech.json"

    if not args.summarize:
        import torch
        from run_modality_ablation import NO_FAMILY, YES_FAMILY, family_token_ids
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from modalens.lens import TunedLensReadout

        all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text(encoding="utf-8"))]
        pairs, _ = stratified_subsample(all_pairs, args.limit, args.seed, args.decisive_share)
        print(f"[g8] Selected {len(pairs)} pairs ({len({patient_of(p) for p in pairs})} patients)", flush=True)

        chexpert_table = load_chexpert_study_table(CHEXPERT_CSV_GZ)
        hedge_patterns = load_hedge_patterns(HEDGING_CSV)

        processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
        tokenizer = processor.tokenizer
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        ).to("cuda")
        model.eval()
        device = getattr(model, "device", None) or next(model.parameters()).device

        decoder = TunedLensReadout.unwrap_text_decoder(model)
        decoder_core = getattr(decoder, "model", decoder)
        layer_modules = decoder_core.layers

        yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
        no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

        run_pass(
            tag="base",
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            layer_modules=layer_modules,
            pairs=pairs,
            chexpert_table=chexpert_table,
            hedge_patterns=hedge_patterns,
            yes_ids=yes_ids,
            no_ids=no_ids,
            device=device,
            out_path=base_cache,
        )

        model, backend = load_lora_adapter(model, args.lora_dir)
        model.eval()
        print(f"[g8] Loaded MIT-6 LoRA ({backend}) from {args.lora_dir}", flush=True)

        run_pass(
            tag="mit6",
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            layer_modules=layer_modules,
            pairs=pairs,
            chexpert_table=chexpert_table,
            hedge_patterns=hedge_patterns,
            yes_ids=yes_ids,
            no_ids=no_ids,
            device=device,
            out_path=mit6_cache,
        )

    if args.summarize or (base_cache.is_file() and mit6_cache.is_file()):
        base_data = json.loads(base_cache.read_text(encoding="utf-8"))
        mit6_data = json.loads(mit6_cache.read_text(encoding="utf-8"))
        summary = summarize_mech(base_data, mit6_data, n_boot=args.n_boot, seed=args.seed)
        write_strict_json(args.work_dir / "summary.json", summary, context="g8:summary")

        l41 = summary["l41_visual_divergence"]
        w0 = summary["attention_windows"]["early_0_22"]
        wall = summary["attention_windows"]["all_0_61"]
        beh = summary["behavior"]
        print(
            f"[g8] SUMMARY n={summary['n_cases']} ({summary['n_patients']} pats): "
            f"flip base={beh['base_present']['flip_rate']['point']:.4f} -> mit6={beh['mit6_present']['flip_rate']['point']:.4f} | "
            f"L41 div(+R) base={l41['base_present_div']['point']:.6f} -> mit6={l41['mit6_present_div']['point']:.6f} ({l41['ratio_present_div_mit6_over_base']:.2f}x) | "
            f"early[0..22] rep_share base={w0['base_rep_share']['point']:.4f} -> mit6={w0['mit6_rep_share']['point']:.4f} "
            f"(ans_rep {w0['base_ans_rep']['point']:.4f}->{w0['mit6_ans_rep']['point']:.4f}, ans_img {w0['base_ans_img']['point']:.4f}->{w0['mit6_ans_img']['point']:.4f})",
            flush=True,
        )

        if args.write_record:
            tex = (
                "\\begin{tabular}{lccc}\n\\toprule\n"
                "Metric (n=" + str(summary["n_cases"]) + ", +R) & Base 27B & MIT-6 27B & Delta (MIT-6 - Base) \\\\\n\\midrule\n"
                f"Flip Rate & {beh['base_present']['flip_rate']['point']*100:.2f}\\% & {beh['mit6_present']['flip_rate']['point']*100:.2f}\\% & {(beh['mit6_present']['flip_rate']['point']-beh['base_present']['flip_rate']['point'])*100:+.2f} pp \\\\\n"
                f"L41 Visual Div. $(1 - \\cos)$ & {l41['base_present_div']['point']:.5f} & {l41['mit6_present_div']['point']:.5f} & {l41['delta_present_div_mit6_minus_base']['point']:+.5f} ({l41['ratio_present_div_mit6_over_base']:.2f}$\\times$) \\\\\n"
                f"$L \\le 22$ Report Attn Share & {w0['base_rep_share']['point']*100:.2f}\\% & {w0['mit6_rep_share']['point']*100:.2f}\\% & {w0['delta_rep_share']['point']*100:+.2f} pp \\\\\n"
                f"$L \\le 22$ $R_L$ (Rep/Img) & {w0['base_rl_ans']['point']:.2f} & {w0['mit6_rl_ans']['point']:.2f} & {w0['delta_rl_ans']['point']:+.2f} \\\\\n"
                f"All Layers Report Attn Share & {wall['base_rep_share']['point']*100:.2f}\\% & {wall['mit6_rep_share']['point']*100:.2f}\\% & {wall['delta_rep_share']['point']*100:+.2f} pp \\\\\n"
                "\\bottomrule\n\\end{tabular}\n"
            )
            pairs_sha = sha256_file(args.pairs)
            write_schema_valid_record(
                dataset_subdir="mimic-cxr",
                slug="mimic-cxr-w6-g8-mech-mit6-27b",
                task="Wave 6 G8 Constructive Mechanistic Loop-Closing: R_L (L=0..61) report-to-image attention mass and Layer-41 visual divergence (1 - cos) on MedGemma-27B Base vs MIT-6 (n=400, 282 patients).",
                command=["python scripts/run_wave6_gpu_g8_mech_mit6.py --summarize --write-record"],
                model_name=args.model,
                model_revision=args.revision,
                readout="forced_choice_argmax",
                prompt_version="Instructed Yes/No prompt; Base vs MIT-6 LoRA (r=16, alpha=32) eager attention R_L and Layer-41 hidden cosine divergence",
                answer_labels=["yes", "no"],
                dataset_name="mimic-cxr",
                dataset_source="Stratified 400-case MIMIC-CXR test subsample (282 patients, 300 decisive)",
                manifest_sha256=pairs_sha,
                pairs_sha256=pairs_sha,
                n_cases=summary["n_cases"],
                seed=args.seed,
                split_policy="Patient-disjoint held-out MIMIC-CXR test split (zero overlap with MIT-6 train/val patients)",
                hardware_note=args.hardware_note,
                summary_payload=summary,
                tables_tex=tex,
                top_metrics={
                    "n_cases": summary["n_cases"],
                    "n_patients": summary["n_patients"],
                    "base_present_flip": beh["base_present"]["flip_rate"]["point"],
                    "mit6_present_flip": beh["mit6_present"]["flip_rate"]["point"],
                    "base_l41_div_present": l41["base_present_div"]["point"],
                    "mit6_l41_div_present": l41["mit6_present_div"]["point"],
                    "l41_div_ratio_mit6_over_base": l41["ratio_present_div_mit6_over_base"],
                    "base_early_rep_share": w0["base_rep_share"]["point"],
                    "mit6_early_rep_share": w0["mit6_rep_share"]["point"],
                    "delta_early_rep_share": w0["delta_rep_share"]["point"],
                    "base_early_rl": w0["base_rl_ans"]["point"],
                    "mit6_early_rl": w0["mit6_rl_ans"]["point"],
                },
                limitations=[
                    "Measured under eager attention on the 400-case stratified MIMIC-CXR test subsample matching MIT-5a and NLA L41."
                ],
                input_files=[args.pairs, args.lora_dir / "mit6_adapter_meta.json"],
                started_at=started,
            )


if __name__ == "__main__":
    main()
