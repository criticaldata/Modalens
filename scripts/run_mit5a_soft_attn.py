#!/usr/bin/env python3
"""MIT-5a (P1.6a) + MIT-4 (P1.5 per-case confusion) + R_L Attention Ratio (P1.7 Step 2).

On the 400-case stratified MIMIC-CXR report-knockout subsample (282 patients, 300 decisive;
identical subsample to 20260906T125323Z-mimic-report-knockout-6d151be2-seed0):

1. P1.7 Step 2 (Attention-Mass Drift Ratio R_L across L=0..61):
   Records post-softmax query-to-report vs query-to-image attention mass at every decoder
   layer L=0..61 (for both the final answer-position query and text-plus-answer queries),
   stratified by report certainty (certain, hedged via CheXpert -1 or hedging_lexicon.csv
   grades 1-4 on target sentences, and unmentioned).

2. P1.6a (MIT-5a Soft Early-Layer Report-Attention Scaling):
   Scales unnormalized report-token attention weights by beta in {0.5, 0.25, 0.1, 0.05, 0.0}
   via additive log(beta) bias on the eager attention mask across:
     - early-prefix windows L in [0, 22], L in [0, 27], and full depth L in [0, 61]
     - magnitude-matched image_matched control at L in [0, 22] and [0, 27] (beta in {0.25, 0.1})

3. P1.5 (MIT-4 Hard Knockout Per-Case Confusion Pass for @mit-cpu #37):
   Runs cumulative suffix L in [L_start, 61] at beta=0.0 across L_start in
   {0, 8, 12, 16, 20, 22, 24, 28, 32, 40} AND soft beta in {0.5, 0.25, 0.1} at
   L_start in {0, 16, 22}, recording full per-case pred_c, pred_d, logits_c, and logits_d
   so exact concordant balanced accuracy, specificity, unnecessary flips, and discordant
   target-aligned accuracy are available for both MIT-4 and MIT-5a.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.render import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    prompt_context_for,
    question_for,
)
from modalens.schema import Condition, Pair  # noqa: E402
from run_attention_knockout_sweep import patient_of  # noqa: E402
from run_modality_ablation import FINDING_KEYWORDS, finding_of, split_sentences  # noqa: E402
from run_report_knockout_sweep import (  # noqa: E402
    image_token_positions_row,
    report_token_span,
    stratified_subsample,
)
from run_second_family import assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402

R11_PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"
KNOCKOUT_REF_RECORD = "20260906T125323Z-mimic-report-knockout-6d151be2-seed0"
CHEXPERT_CSV_GZ = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz")
HEDGING_CSV = ROOT / "configs" / "hedging_lexicon.csv"
_STUDY_RE = re.compile(r"/p(\d+)/s(\d+)/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_json(path: Path, obj: dict, *, context: str) -> None:
    text = json.dumps(obj, indent=2) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_hedge_patterns(csv_path: Path) -> list[re.Pattern]:
    patterns: list[re.Pattern] = []
    if not csv_path.is_file():
        return patterns
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            grade = (row.get("grade") or "").strip()
            if grade not in {"1", "2", "3", "4"}:
                continue
            term = (row.get("term") or "").strip()
            for alt in term.split("/"):
                alt = alt.strip()
                if not alt or "..." in alt:
                    if alt == "either ... or":
                        patterns.append(re.compile(r"\beither\b.+?\bor\b", re.IGNORECASE))
                    continue
                patterns.append(re.compile(r"\b" + re.escape(alt) + r"\b", re.IGNORECASE))
    return patterns


def load_chexpert_study_table(gz_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    table: dict[tuple[str, str], dict[str, str]] = {}
    if not gz_path.is_file():
        return table
    with gzip.open(gz_path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            key = (str(row["subject_id"]).strip(), str(row["study_id"]).strip())
            table[key] = row
    return table


def classify_case_certainty(
    pair: Pair,
    chexpert_table: dict[tuple[str, str], dict[str, str]],
    hedge_patterns: list[re.Pattern],
) -> dict[str, str | bool]:
    """Classify report certainty for the asked finding using CheXpert -1 + hedging lexicon."""
    finding = finding_of(pair)
    m = _STUDY_RE.search(pair.concordant_image_id or "")
    raw_val = ""
    if m and (m.group(1), m.group(2)) in chexpert_table:
        raw_val = str(chexpert_table[(m.group(1), m.group(2))].get(finding, "")).strip()

    if raw_val == "-1.0" or raw_val == "-1":
        chex_status = "hedged"
    elif raw_val in ("1.0", "1"):
        chex_status = "certain_positive"
    elif raw_val in ("0.0", "0"):
        chex_status = "certain_negative"
    else:
        chex_status = "unmentioned"

    # Lexical check on finding-mentioning sentences (grades 1-4 in hedging_lexicon.csv)
    kws = FINDING_KEYWORDS.get(finding, [])
    sents = split_sentences(pair.report or "")
    target_sents = [
        s for s in sents if any(re.search(pat, s, flags=re.IGNORECASE) for pat in kws)
    ]
    lexical_hedged = any(
        any(hp.search(s) for hp in hedge_patterns) for s in target_sents
    )

    if chex_status == "hedged" or lexical_hedged:
        combined = "hedged"
    elif chex_status in ("certain_positive", "certain_negative"):
        combined = "certain"
    elif target_sents:
        combined = "certain"
    else:
        combined = "unmentioned"

    return {
        "finding": finding,
        "chexpert_status": chex_status,
        "lexical_hedged_on_finding": bool(lexical_hedged),
        "certainty_group": combined,
    }


class SoftAttnScaleHook:
    """Forward pre-hook on self_attn applying log(beta) bias (or -inf for beta=0) to mask."""

    def __init__(self, layer_index: int):
        self.layer_index = layer_index
        self.enabled = False
        self.beta: float = 1.0
        self.key_positions: np.ndarray | None = None
        self.query_positions: np.ndarray | None = None
        self.saw_none_mask = False

    def __call__(self, module, args, kwargs):
        import torch

        mask = kwargs.get("attention_mask")
        if mask is None:
            self.saw_none_mask = True
            raise RuntimeError(
                f"Layer {self.layer_index} received attention_mask=None; require attn_implementation='eager'"
            )
        if (
            not self.enabled
            or self.beta == 1.0
            or self.key_positions is None
            or len(self.key_positions) == 0
        ):
            return None

        mask = mask.clone()
        neg = torch.finfo(mask.dtype).min
        keys = torch.as_tensor(self.key_positions, device=mask.device, dtype=torch.long)
        queries = (
            torch.as_tensor(self.query_positions, device=mask.device, dtype=torch.long)
            if self.query_positions is not None
            else torch.arange(mask.shape[-2], device=mask.device, dtype=torch.long)
        )
        q_idx = queries.unsqueeze(-1)
        k_idx = keys.unsqueeze(0)

        if self.beta <= 0.0:
            mask[..., q_idx, k_idx] = neg
        else:
            log_beta = float(math.log(self.beta))
            sub = mask[..., q_idx, k_idx]
            # Only shift unmasked (causally visible) entries; leave causal -inf untouched.
            unmasked = sub > (neg / 2)
            mask[..., q_idx, k_idx] = torch.where(unmasked, sub + log_beta, sub)

        live = (mask > (neg / 2)).any(dim=-1)
        if not bool(live.all()):
            raise RuntimeError(f"Layer {self.layer_index}: all keys masked for at least one query row")
        kwargs["attention_mask"] = mask
        return args, kwargs


class AttnMassCaptureHook:
    """Forward post-hook on self_attn capturing query->report and query->image mass per layer."""

    def __init__(self, layer_index: int):
        self.layer_index = layer_index
        self.capture = False
        self.answer_pos: int = -1
        self.text_queries: np.ndarray | None = None
        self.rep_pos: np.ndarray | None = None
        self.img_pos: np.ndarray | None = None
        self.last_stats: dict[str, list[float]] | None = None

    def __call__(self, module, args, output):
        if not self.capture:
            return
        import torch

        attn_weights = output[1]
        if attn_weights is None:
            raise RuntimeError(
                f"Layer {self.layer_index} returned attn_weights=None under eager attention"
            )
        # attn_weights: [batch=2, n_heads=32, q_len, k_len]
        with torch.no_grad():
            mean_heads = attn_weights.float().mean(dim=1)  # [2, q_len, k_len]
            rep_k = torch.as_tensor(self.rep_pos, device=mean_heads.device, dtype=torch.long)
            img_k = torch.as_tensor(self.img_pos, device=mean_heads.device, dtype=torch.long)
            txt_q = torch.as_tensor(self.text_queries, device=mean_heads.device, dtype=torch.long)

            ans_row = mean_heads[:, self.answer_pos, :]  # [2, k_len]
            ans_rep = ans_row[:, rep_k].sum(dim=-1).cpu().tolist()
            ans_img = ans_row[:, img_k].sum(dim=-1).cpu().tolist()

            txt_rows = mean_heads[:, txt_q, :]  # [2, n_txt_q, k_len]
            txt_rep = txt_rows[:, :, rep_k].sum(dim=-1).mean(dim=-1).cpu().tolist()
            txt_img = txt_rows[:, :, img_k].sum(dim=-1).mean(dim=-1).cpu().tolist()

            self.last_stats = {
                "ans_rep": [float(x) for x in ans_rep],
                "ans_img": [float(x) for x in ans_img],
                "txt_rep": [float(x) for x in txt_rep],
                "txt_img": [float(x) for x in txt_img],
            }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test.json",
    )
    ap.add_argument(
        "--out-raw",
        type=Path,
        default=ROOT / "work/modalens-runs/mitigation-gpu/mit5a/mit5a_rl_n400.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/mimic-cxr/tmp_mit5a",
    )
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note",
        default="MIT ORCD NVIDIA H100/H200 GPU, attn_implementation=eager, bfloat16",
    )
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import TunedLensReadout, answer_token_ids_for

    started = datetime.now(timezone.utc)
    t0 = time.time()

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, strata = stratified_subsample(all_pairs, args.limit, args.seed, args.decisive_share)
    print(f"[mit5a] subsample: {len(pairs)}/{len(all_pairs)} cases, strata={strata}", flush=True)

    hedge_patterns = load_hedge_patterns(HEDGING_CSV)
    chexpert_table = load_chexpert_study_table(CHEXPERT_CSV_GZ)

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = getattr(processor, "tokenizer", processor)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )

    import importlib.util
    has_acc = importlib.util.find_spec("accelerate") is not None
    if has_acc:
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
    device = getattr(model, "device", None) or next(model.parameters()).device
    if device.type != "cuda":
        raise SystemExit(f"Expected CUDA, got {device}")
    if getattr(model.config, "_attn_implementation", None) != "eager":
        raise SystemExit("Model must use attn_implementation='eager'")

    decoder = TunedLensReadout.unwrap_text_decoder(model)  # noqa: SLF001
    decoder_core = getattr(decoder, "model", decoder)
    layer_modules = decoder_core.layers
    n_layers = len(layer_modules)
    sliding_window = getattr(model.config.text_config, "sliding_window", None)
    print(f"[mit5a] {n_layers} decoder layers on {device}", flush=True)

    pre_hooks = [SoftAttnScaleHook(i) for i in range(n_layers)]
    post_hooks = [AttnMassCaptureHook(i) for i in range(n_layers)]
    handles = []
    for i in range(n_layers):
        handles.append(
            layer_modules[i].self_attn.register_forward_pre_hook(pre_hooks[i], with_kwargs=True)
        )
        handles.append(layer_modules[i].self_attn.register_forward_hook(post_hooks[i]))

    def clear_hooks() -> None:
        for h in pre_hooks:
            h.enabled = False
            h.beta = 1.0
            h.key_positions = None
            h.query_positions = None
        for ph in post_hooks:
            ph.capture = False
            ph.last_stats = None

    def to_device(inputs: dict) -> dict:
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
        from concurrent.futures import ThreadPoolExecutor

        paths = [pair.image_for(c) for c in (Condition.CONCORDANT, Condition.DISCORDANT)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(default_image_loader, paths))

    def render_pair(pair: Pair, drop_report: bool, images=None):
        text = f"Question: {pair.question}" if drop_report else question_for(pair)
        if images is None:
            images = load_images(pair)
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

    def predict(inputs: dict) -> tuple[list[str], np.ndarray]:
        with torch.inference_mode():
            out = model(
                **to_device(inputs),
                use_cache=False,
                output_attentions=True if post_hooks[0].capture else False,
                output_hidden_states=False,
                return_dict=True,
                logits_to_keep=1,
            )
        rows = out.logits[:, -1, :][:, answer_ids].float()
        preds = [args.answers[int(i)] for i in rows.argmax(dim=-1).tolist()]
        return preds, rows.detach().cpu().numpy()

    # 1. Prepare cases + capture baseline predictions & L=0..61 attention masses
    rng = np.random.default_rng(args.seed)
    prepared = []
    n_skipped = 0
    clear_hooks()

    for idx, pair in enumerate(pairs):
        images = load_images(pair)
        present = render_pair(pair, drop_report=False, images=images)
        if present is None:
            n_skipped += 1
            continue
        ids = present["input_ids"][0].numpy()
        seq_len = int(ids.shape[0])
        if sliding_window and seq_len > sliding_window:
            raise RuntimeError(f"Sequence length {seq_len} exceeds sliding_window {sliding_window}")
        tt = present["token_type_ids"][0].numpy() if "token_type_ids" in present else None
        img_pos = image_token_positions_row(ids, tt)
        rep_pos = report_token_span(tokenizer, [int(x) for x in ids], img_pos, pair.report)
        answer_pos = seq_len - 1
        blocked = set(int(p) for p in img_pos) | set(int(p) for p in rep_pos)
        text_queries = np.asarray(
            [p for p in range(1, seq_len) if p not in blocked], dtype=np.int64
        )
        if text_queries.size == 0 or rep_pos.size == 0:
            n_skipped += 1
            continue

        k_rep = int(min(rep_pos.size, img_pos.size))
        img_start = int(rng.integers(0, img_pos.size - k_rep + 1))
        image_matched = img_pos[img_start : img_start + k_rep]

        # Enable layer-by-layer attention mass capture on baseline forward pass
        for ph in post_hooks:
            ph.capture = True
            ph.answer_pos = answer_pos
            ph.text_queries = text_queries
            ph.rep_pos = rep_pos
            ph.img_pos = img_pos

        preds_present, logits_present = predict(present)
        layer_attn = [ph.last_stats for ph in post_hooks]
        clear_hooks()

        absent = render_pair(pair, drop_report=True, images=images)
        preds_absent, logits_absent = (None, None)
        if absent is not None:
            preds_absent, logits_absent = predict(absent)

        cert_info = classify_case_certainty(pair, chexpert_table, hedge_patterns)
        prepared.append(
            {
                "pair": pair,
                "case_pseudo": pseudonymize_id(pair.case_id, "img"),
                "patient_pseudo": pseudonymize_id(patient_of(pair), "p"),
                "inputs": present,
                "seq_len": seq_len,
                "answer_pos": answer_pos,
                "text_queries": text_queries,
                "spans": {"report": rep_pos, "image_matched": image_matched, "image": img_pos},
                "baseline_preds": preds_present,
                "baseline_logits": logits_present,
                "absent_preds": preds_absent,
                "absent_logits": logits_absent,
                "layer_attn": layer_attn,
                "certainty": cert_info,
                "decisive": bool(
                    pair.discordant_answer is not None and pair.discordant_answer != pair.answer
                ),
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(pairs):
            print(f"  [mit5a] prepared {idx + 1}/{len(pairs)} ({time.time() - t0:.1f}s)", flush=True)

    # Verify noop bit-identity
    clear_hooks()
    for h in pre_hooks:
        h.enabled = True
        h.beta = 1.0
    noop_ok = 0
    for item in prepared[:25]:
        _, l_noop = predict(item["inputs"])
        noop_ok += int(np.array_equal(l_noop, item["baseline_logits"]))
    clear_hooks()
    if noop_ok != min(25, len(prepared)):
        raise SystemExit(f"Noop check failed: {noop_ok}/{min(25, len(prepared))}")
    print("[mit5a] noop bit-identity check PASSED (1.0000)", flush=True)

    # Bootstrap setup
    patients = np.array([item["patient_pseudo"] for item in prepared])
    uniq_pats, pat_inv = np.unique(patients, return_inverse=True)
    n_pats = len(uniq_pats)
    b_rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pats), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(b_rng.integers(0, n_pats, size=n_pats), minlength=n_pats)

    def boot_rate(num_arr: np.ndarray, den_mask: np.ndarray) -> dict:
        num_c = np.bincount(pat_inv, weights=num_arr * den_mask.astype(float), minlength=n_pats)
        den_c = np.bincount(pat_inv, weights=den_mask.astype(float), minlength=n_pats)
        pt = float((num_arr * den_mask.astype(float)).sum() / max(den_mask.sum(), 1))
        vec = (W @ num_c) / np.maximum(W @ den_c, 1e-12)
        return {
            "point": pt,
            "ci95_low": float(np.nanpercentile(vec, 2.5)),
            "ci95_high": float(np.nanpercentile(vec, 97.5)),
        }

    y_c = np.array([item["pair"].answer == "yes" for item in prepared], dtype=bool)
    y_d = np.array([item["pair"].discordant_answer == "yes" for item in prepared], dtype=bool)
    has_yd = np.array([item["pair"].discordant_answer in ("yes", "no") for item in prepared], dtype=bool)
    decisive = np.array([item["decisive"] for item in prepared], dtype=bool)
    unchanged = has_yd & (~decisive)
    all_m = np.ones(len(prepared), dtype=bool)

    def score_condition(preds: list[list[str]], logits_arr: list[np.ndarray]) -> tuple[dict, list[dict]]:
        pc_yes = np.array([p[0] == "yes" for p in preds], dtype=bool)
        pd_yes = np.array([p[1] == "yes" for p in preds], dtype=bool)
        flips = (pc_yes != pd_yes).astype(float)

        sens_c = boot_rate(pc_yes.astype(float), y_c)
        spec_c = boot_rate((~pc_yes).astype(float), ~y_c)
        # Patient-clustered balanced accuracy
        num_tp = np.bincount(pat_inv, weights=(pc_yes & y_c).astype(float), minlength=n_pats)
        den_p = np.bincount(pat_inv, weights=y_c.astype(float), minlength=n_pats)
        num_tn = np.bincount(pat_inv, weights=((~pc_yes) & (~y_c)).astype(float), minlength=n_pats)
        den_n = np.bincount(pat_inv, weights=(~y_c).astype(float), minlength=n_pats)
        bal_c_pt = 0.5 * (sens_c["point"] + spec_c["point"])
        bal_c_vec = 0.5 * (
            (W @ num_tp) / np.maximum(W @ den_p, 1e-12)
            + (W @ num_tn) / np.maximum(W @ den_n, 1e-12)
        )

        sens_d = boot_rate(pd_yes.astype(float), has_yd & y_d)
        spec_d = boot_rate((~pd_yes).astype(float), has_yd & (~y_d))
        num_tpd = np.bincount(pat_inv, weights=(pd_yes & has_yd & y_d).astype(float), minlength=n_pats)
        den_pd = np.bincount(pat_inv, weights=(has_yd & y_d).astype(float), minlength=n_pats)
        num_tnd = np.bincount(pat_inv, weights=((~pd_yes) & has_yd & (~y_d)).astype(float), minlength=n_pats)
        den_nd = np.bincount(pat_inv, weights=(has_yd & (~y_d)).astype(float), minlength=n_pats)
        bal_d_pt = 0.5 * (sens_d["point"] + spec_d["point"])
        bal_d_vec = 0.5 * (
            (W @ num_tpd) / np.maximum(W @ den_pd, 1e-12)
            + (W @ num_tnd) / np.maximum(W @ den_nd, 1e-12)
        )

        metrics = {
            "flip_rate": boot_rate(flips, all_m),
            "flip_rate_decisive": boot_rate(flips, decisive),
            "unnecessary_flip_rate": boot_rate(flips, unchanged),
            "concordant_accuracy": boot_rate((pc_yes == y_c).astype(float), all_m),
            "concordant_sensitivity": sens_c,
            "concordant_specificity": spec_c,
            "concordant_balanced_accuracy": {
                "point": bal_c_pt,
                "ci95_low": float(np.nanpercentile(bal_c_vec, 2.5)),
                "ci95_high": float(np.nanpercentile(bal_c_vec, 97.5)),
            },
            "discordant_accuracy": boot_rate((pd_yes == y_d).astype(float), has_yd),
            "discordant_sensitivity": sens_d,
            "discordant_specificity": spec_d,
            "discordant_balanced_accuracy": {
                "point": bal_d_pt,
                "ci95_low": float(np.nanpercentile(bal_d_vec, 2.5)),
                "ci95_high": float(np.nanpercentile(bal_d_vec, 97.5)),
            },
            "decisive_discordant_accuracy": boot_rate((pd_yes == y_d).astype(float), decisive),
        }
        per_case_rows = [
            {
                "case_id": item["case_pseudo"],
                "pred_c": p[0],
                "pred_d": p[1],
                "logits_c": [round(float(lg[0, 0]), 5), round(float(lg[0, 1]), 5)],
                "logits_d": [round(float(lg[1, 0]), 5), round(float(lg[1, 1]), 5)],
            }
            for item, p, lg in zip(prepared, preds, logits_arr, strict=True)
        ]
        return metrics, per_case_rows

    # 2. Summarize Step 2 Attention Ratio R_L across L=0..61 (overall + by certainty)
    cert_groups = np.array([item["certainty"]["certainty_group"] for item in prepared])
    rl_trajectory = []
    for li in range(n_layers):
        # Concordant + discordant averaged per case
        ans_rep = np.array(
            [0.5 * (it["layer_attn"][li]["ans_rep"][0] + it["layer_attn"][li]["ans_rep"][1]) for it in prepared]
        )
        ans_img = np.array(
            [0.5 * (it["layer_attn"][li]["ans_img"][0] + it["layer_attn"][li]["ans_img"][1]) for it in prepared]
        )
        txt_rep = np.array(
            [0.5 * (it["layer_attn"][li]["txt_rep"][0] + it["layer_attn"][li]["txt_rep"][1]) for it in prepared]
        )
        txt_img = np.array(
            [0.5 * (it["layer_attn"][li]["txt_img"][0] + it["layer_attn"][li]["txt_img"][1]) for it in prepared]
        )
        rep_lens = np.array([float(it["spans"]["report"].size) for it in prepared])
        img_lens = np.array([float(it["spans"]["image"].size) for it in prepared])

        rl_ans = ans_rep / np.maximum(ans_img, 1e-9)
        rl_txt = txt_rep / np.maximum(txt_img, 1e-9)
        rl_ans_density = (ans_rep / rep_lens) / np.maximum(ans_img / img_lens, 1e-9)

        layer_entry = {
            "layer": li,
            "overall": {
                "n": len(prepared),
                "mean_mass_report_answer_q": float(ans_rep.mean()),
                "mean_mass_image_answer_q": float(ans_img.mean()),
                "median_R_L_answer_q": float(np.median(rl_ans)),
                "mean_R_L_answer_q": float(rl_ans.mean()),
                "median_R_L_per_token_answer_q": float(np.median(rl_ans_density)),
                "mean_mass_report_text_q": float(txt_rep.mean()),
                "mean_mass_image_text_q": float(txt_img.mean()),
                "median_R_L_text_q": float(np.median(rl_txt)),
                "mean_R_L_text_q": float(rl_txt.mean()),
            },
            "by_certainty": {},
        }
        for cg in ("certain", "hedged", "unmentioned"):
            cm = cert_groups == cg
            if cm.any():
                layer_entry["by_certainty"][cg] = {
                    "n": int(cm.sum()),
                    "mean_mass_report_answer_q": float(ans_rep[cm].mean()),
                    "mean_mass_image_answer_q": float(ans_img[cm].mean()),
                    "median_R_L_answer_q": float(np.median(rl_ans[cm])),
                    "mean_mass_report_text_q": float(txt_rep[cm].mean()),
                    "mean_mass_image_text_q": float(txt_img[cm].mean()),
                    "median_R_L_text_q": float(np.median(rl_txt[cm])),
                }
        rl_trajectory.append(layer_entry)

    # Summary of early-layer L in [0, 22] mean report attention mass by certainty
    early_txt_rep = np.mean(
        [
            [0.5 * (it["layer_attn"][li]["txt_rep"][0] + it["layer_attn"][li]["txt_rep"][1]) for it in prepared]
            for li in range(0, 23)
        ],
        axis=0,
    )
    early_txt_img = np.mean(
        [
            [0.5 * (it["layer_attn"][li]["txt_img"][0] + it["layer_attn"][li]["txt_img"][1]) for it in prepared]
            for li in range(0, 23)
        ],
        axis=0,
    )
    early_rl_summary = {}
    for cg in ("certain", "hedged", "unmentioned"):
        cm = cert_groups == cg
        if cm.any():
            early_rl_summary[cg] = {
                "n_cases": int(cm.sum()),
                "L0_22_mean_report_mass_text_q": boot_rate(early_txt_rep, cm),
                "L0_22_mean_image_mass_text_q": boot_rate(early_txt_img, cm),
                "L0_22_ratio_of_means_text_q": float(
                    early_txt_rep[cm].mean() / max(early_txt_img[cm].mean(), 1e-12)
                ),
            }

    # 3. Baselines
    base_present_metrics, base_present_cases = score_condition(
        [it["baseline_preds"] for it in prepared],
        [it["baseline_logits"] for it in prepared],
    )
    base_absent_metrics, base_absent_cases = score_condition(
        [it["absent_preds"] for it in prepared],
        [it["absent_logits"] for it in prepared],
    )
    print(
        f"[mit5a] BASELINES: +R flip={base_present_metrics['flip_rate']['point']:.4f} "
        f"(bal_c={base_present_metrics['concordant_balanced_accuracy']['point']:.4f}), "
        f"-R flip={base_absent_metrics['flip_rate']['point']:.4f} "
        f"(bal_c={base_absent_metrics['concordant_balanced_accuracy']['point']:.4f})",
        flush=True,
    )

    # 4. Define sweep schedule:
    # (tag, arm, layer_list, beta)
    schedule: list[tuple[str, str, list[int], float]] = []
    # MIT-5a primary: early-layer prefix L in [0, 22] soft scaling
    for beta in (0.5, 0.25, 0.1, 0.05, 0.0):
        schedule.append((f"prefix_L0_22_report_beta{beta}", "report", list(range(0, 23)), beta))
    # Prefix L in [0, 27] (full pre-commitment transition band)
    for beta in (0.5, 0.25, 0.1, 0.0):
        schedule.append((f"prefix_L0_27_report_beta{beta}", "report", list(range(0, 28)), beta))
    # Full depth L in [0, 61] soft scaling (PAI-style all-layer vs early-layer comparison)
    for beta in (0.5, 0.25, 0.1):
        schedule.append((f"all_L0_61_report_beta{beta}", "report", list(range(0, n_layers)), beta))
    # Magnitude-matched image_matched controls
    for beta in (0.25, 0.1, 0.0):
        schedule.append(
            (f"prefix_L0_22_image_matched_beta{beta}", "image_matched", list(range(0, 23)), beta)
        )
    # MIT-4 cumulative suffix [L_start..61] hard knockout (beta=0.0) + soft (beta in {0.5,0.25,0.1})
    for l_start in (0, 8, 12, 16, 20, 22, 24, 28, 32, 40):
        schedule.append(
            (f"cum_L{l_start}_61_report_beta0.0", "report", list(range(l_start, n_layers)), 0.0)
        )
    for l_start in (16, 22):
        for beta in (0.5, 0.25, 0.1):
            schedule.append(
                (
                    f"cum_L{l_start}_61_report_beta{beta}",
                    "report",
                    list(range(l_start, n_layers)),
                    beta,
                )
            )

    interventions = {}
    per_case_store = {
        "report_present": base_present_cases,
        "report_absent": base_absent_cases,
    }

    for idx_s, (tag, arm, layers, beta) in enumerate(schedule):
        ts = time.time()
        preds_cond = []
        logits_cond = []
        for item in prepared:
            clear_hooks()
            keys = item["spans"][arm]
            queries = np.setdiff1d(
                np.setdiff1d(np.arange(item["seq_len"]), item["spans"]["image"]), keys
            )
            for li in layers:
                pre_hooks[li].enabled = True
                pre_hooks[li].beta = beta
                pre_hooks[li].key_positions = keys
                pre_hooks[li].query_positions = queries
            p, lg = predict(item["inputs"])
            preds_cond.append(p)
            logits_cond.append(lg)
        clear_hooks()

        m_cond, cases_cond = score_condition(preds_cond, logits_cond)
        interventions[tag] = {
            "arm": arm,
            "layer_min": int(min(layers)),
            "layer_max": int(max(layers)),
            "n_layers_scaled": len(layers),
            "beta": beta,
            "metrics": m_cond,
        }
        per_case_store[tag] = cases_cond
        print(
            f"  [{idx_s + 1}/{len(schedule)}] {tag:36s} flip={m_cond['flip_rate']['point']:.4f} "
            f"dec_flip={m_cond['flip_rate_decisive']['point']:.4f} "
            f"bal_c={m_cond['concordant_balanced_accuracy']['point']:.4f} "
            f"dec_acc_d={m_cond['decisive_discordant_accuracy']['point']:.4f} "
            f"({time.time() - ts:.1f}s)",
            flush=True,
        )

    for h in handles:
        h.remove()

    case_metadata = [
        {
            "case_id": it["case_pseudo"],
            "patient": it["patient_pseudo"],
            "answer": it["pair"].answer,
            "discordant_answer": it["pair"].discordant_answer,
            "decisive": it["decisive"],
            "certainty_group": it["certainty"]["certainty_group"],
            "chexpert_status": it["certainty"]["chexpert_status"],
            "lexical_hedged": it["certainty"]["lexical_hedged_on_finding"],
            "finding": it["certainty"]["finding"],
            "n_report_tokens": int(it["spans"]["report"].size),
        }
        for it in prepared
    ]

    raw_payload = {
        "experiment": "MIT-5a soft attention scaling + MIT-4 per-case Pareto + P1.7 Step 2 R_L trajectory",
        "r11_prespec_commit": R11_PRESPEC_COMMIT,
        "reference_knockout_record": KNOCKOUT_REF_RECORD,
        "pairs_sha256": sha256_file(args.pairs),
        "n_cases": len(prepared),
        "n_patients": int(n_pats),
        "n_decisive": int(decisive.sum()),
        "strata": strata,
        "model": args.model,
        "revision": args.revision,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "baselines": {
            "report_present": base_present_metrics,
            "report_absent": base_absent_metrics,
        },
        "early_L0_22_attention_by_certainty": early_rl_summary,
        "rl_attention_trajectory_L0_61": rl_trajectory,
        "interventions": interventions,
        "case_metadata": case_metadata,
        "per_case_predictions": per_case_store,
    }
    write_safe_json(args.out_raw, raw_payload, context="mit5a:out_raw")
    print(f"[mit5a] WROTE full output to {args.out_raw}", flush=True)

    # Write compact summary + tables to args.out_dir
    od = args.out_dir
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    summary_compact = {k: v for k, v in raw_payload.items() if k != "per_case_predictions"}
    write_safe_json(od / "metrics" / "summary.json", summary_compact, context="mit5a:summary.json")

    tex_lines = [
        "% MIT-5a Soft Attention Scaling & MIT-4 Hard Knockout Pareto (n=400 cases, 282 patients)",
        "% Condition & Flip Rate (%) & Decisive Flip (%) & Concordant Bal. Acc. (%) & Decisive Discordant Acc. (%) \\\\",
    ]
    for label, m_d in [
        ("Report present (+R, beta=1.0)", base_present_metrics),
        ("No report (-R)", base_absent_metrics),
    ] + [(k, v["metrics"]) for k, v in interventions.items()]:
        tex_lines.append(
            f"{label} & "
            f"{100*m_d['flip_rate']['point']:.2f} [{100*m_d['flip_rate']['ci95_low']:.2f}, {100*m_d['flip_rate']['ci95_high']:.2f}] & "
            f"{100*m_d['flip_rate_decisive']['point']:.2f} [{100*m_d['flip_rate_decisive']['ci95_low']:.2f}, {100*m_d['flip_rate_decisive']['ci95_high']:.2f}] & "
            f"{100*m_d['concordant_balanced_accuracy']['point']:.2f} [{100*m_d['concordant_balanced_accuracy']['ci95_low']:.2f}, {100*m_d['concordant_balanced_accuracy']['ci95_high']:.2f}] & "
            f"{100*m_d['decisive_discordant_accuracy']['point']:.2f} [{100*m_d['decisive_discordant_accuracy']['ci95_low']:.2f}, {100*m_d['decisive_discordant_accuracy']['ci95_high']:.2f}] \\\\"
        )
    tex_text = "\n".join(tex_lines) + "\n"
    assert_no_raw_mimic_ids(tex_text, context="mit5a:tables.tex")
    (od / "metrics" / "tables.tex").write_text(tex_text)

    if not args.write_record:
        return

    from runrecord import schema_errors

    commit = R11_PRESPEC_COMMIT
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-mit5a-soft-attn-rl-{commit[:8]}-seed{args.seed}"
    final_dir = od.parent / run_id
    if od != final_dir:
        od.rename(final_dir)
        od = final_dir

    ref_ko = json.loads((ROOT / "results/mimic-cxr" / KNOCKOUT_REF_RECORD / "run.json").read_text())
    (od / "inputs.sha256").write_text(
        f"{sha256_file(args.pairs)}  work/modalens-runs/pairs/mimic_test.json\n"
    )
    task_desc = (
        f"MIT-5a soft report-attention scaling, MIT-4 per-case confusion Pareto sweep, and P1.7 Step 2 "
        f"query-to-report vs query-to-image attention-mass ratio R_L (L=0..61, stratified by report certainty) "
        f"on the 400-case stratified MIMIC-CXR subsample ({n_pats} patients, {int(decisive.sum())} decisive; "
        f"R11 pre-spec {commit[:8]}, repo HEAD {head_commit[:8]}, NO_RESIDUALS=1)."
    )
    env_lines = [
        "# generated by scripts/run_mit5a_soft_attn.py --write-record",
        f"# {task_desc}",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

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
    arts.append(
        {
            "name": args.out_raw.name,
            "path": "work/modalens-runs/mitigation-gpu/mit5a/" + args.out_raw.name,
            "sha256": sha256_file(args.out_raw),
            "size_bytes": args.out_raw.stat().st_size,
            "committed": False,
        }
    )

    flat_metrics = {
        "n_cases": len(prepared),
        "n_patients": int(n_pats),
        "n_decisive": int(decisive.sum()),
        "baseline_present_flip": base_present_metrics["flip_rate"]["point"],
        "baseline_present_bal_acc_c": base_present_metrics["concordant_balanced_accuracy"]["point"],
        "baseline_absent_flip": base_absent_metrics["flip_rate"]["point"],
        "baseline_absent_bal_acc_c": base_absent_metrics["concordant_balanced_accuracy"]["point"],
    }
    for k_tag in (
        "prefix_L0_22_report_beta0.5",
        "prefix_L0_22_report_beta0.25",
        "prefix_L0_22_report_beta0.1",
        "prefix_L0_22_report_beta0.0",
        "prefix_L0_27_report_beta0.25",
        "prefix_L0_27_report_beta0.1",
        "all_L0_61_report_beta0.25",
        "all_L0_61_report_beta0.1",
        "cum_L22_61_report_beta0.0",
        "cum_L22_61_report_beta0.25",
    ):
        if k_tag in interventions:
            em = interventions[k_tag]["metrics"]
            flat_metrics[f"{k_tag}_flip"] = em["flip_rate"]["point"]
            flat_metrics[f"{k_tag}_bal_acc_c"] = em["concordant_balanced_accuracy"]["point"]
            flat_metrics[f"{k_tag}_dec_acc_d"] = em["decisive_discordant_accuracy"]["point"]

    for cg, cd in early_rl_summary.items():
        flat_metrics[f"L0_22_report_mass_{cg}"] = cd["L0_22_mean_report_mass_text_q"]["point"]
        flat_metrics[f"L0_22_R_L_ratio_{cg}"] = cd["L0_22_ratio_of_means_text_q"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task_desc,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            f"python scripts/run_mit5a_soft_attn.py --out-dir results/mimic-cxr/{run_id} --write-record"
        ],
        "model": ref_ko["model"],
        "method": {
            "readout": ref_ko["method"]["readout"],
            "prompt_version": (
                "One-question MIMIC-CXR report-knockout subsample (400 cases, eager attention): "
                "additive log(beta) bias on report key columns across early-layer windows [0..22], "
                "[0..27], all-layer [0..61], and cumulative [L_start..61] plus unhooked L=0..61 "
                "attention-mass capture"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": ref_ko["dataset"],
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Evaluated on the 400-case stratified one-question subsample (282 patients, 300 decisive) matching 20260906T125323Z because eager attention over 62 layers is required to modify and inspect explicit attention masks.",
            "Report certainty combines official CheXpert -1 uncertain labels with sentence-level clinical hedging grades 1 to 4 from configs/hedging_lexicon.csv.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="mit5a:run.json")

    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in ck_files) + "\n"
    )
    print(f"[mit5a] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


if __name__ == "__main__":
    main()
