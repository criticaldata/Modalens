#!/usr/bin/env python3
"""P1.7 Step 3: Anthropic NLA Layer-41 RE-01 Gate + 400-Case Paired Verbalization.

Executes the pre-specified R11 Mechanistic Interpretability Step 3 on the 400-case
stratified MIMIC-CXR subsample (282 patients, 300 decisive):

1. Structural check (modalens.checks.check_model: 62 layers, d_model=5376, read_layer=41)
   and extraction of raw float32 Layer-41 residual-stream outputs at the final prompt
   token across all four paired conditions:
     - concordant_present:  (I_orig, +R)
     - discordant_present:  (I_swap, +R)
     - concordant_absent:   (I_orig, -R)
     - discordant_absent:   (I_swap, -R)
   Writes standard NLA activation parquets via modalens.nla.write_activation_parquet
   (without pre-scaling raw vectors).

2. Empirical RE-01 20-case (80-vector) coherence gate using kitft/nla-gemma3-27b-L41-av
   (actor verbalizer, injection_scale=60000.0, Gemma-3 sqrt(d_model) scaled token
   embeddings) and kitft/nla-gemma3-27b-L41-ar (critic reconstructor, 42-layer truncated
   backbone + value_head.safetensors, direction-MSE = 2*(1 - cos)).

3. If RE-01 passes: runs full 400-case (1,600-vector) paired AV verbalization + AR
   round-trip scoring to test Complete Visual Erasure vs Latent Unverbalized Conflict.
   If RE-01 fails: documents exact gate metrics and executes a sparse autoencoder (SAE)
   fallback on the cached Layer-41 residuals to characterize report-buffered vs
   image-sensitive directions.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.checks import check_dims  # noqa: E402
from modalens.nla import NLA_MODELS, NLAMeta, write_activation_parquet  # noqa: E402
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
from run_report_knockout_sweep import stratified_subsample  # noqa: E402
from run_second_family import assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402

R11_PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"
KNOCKOUT_REF_RECORD = "20260906T125323Z-mimic-report-knockout-6d151be2-seed0"
EXPLANATION_RE = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.DOTALL)
CJK_RE = re.compile(r"[\u3130-\u318f\u3200-\u32ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
WORD_RE = re.compile(r"[A-Za-z]{2,}")
CONFLICT_HEDGE_RE = re.compile(
    r"\b(?:uncertain|unclear|possible|possibly|probable|probably|might|may|could|versus|vs|"
    r"however|although|contradict|conflict|ambiguous|equivocal|doubt|unsure|borderline)\b",
    re.IGNORECASE,
)
MEDICAL_CONCEPT_RE = re.compile(
    r"\b(?:chest|x-ray|xray|radiograph|lung|pleural|effusion|edema|cardiomegaly|heart|"
    r"atelectasis|pneumonia|pneumothorax|opacity|consolidation|fracture|mediastinum|"
    r"lesion|catheter|tube|device|medical|clinical|radiology|pathology|finding|patient)\b",
    re.IGNORECASE,
)
BINARY_DECISION_RE = re.compile(
    r"\b(?:yes|no|affirmative|negative|confirm|deny|absence|presence|true|false|answer)\b",
    re.IGNORECASE,
)
COND_KEYS = (
    "concordant_present",
    "discordant_present",
    "concordant_absent",
    "discordant_absent",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scrub_text_for_private_log(text: str) -> str:
    """Scrub any digit runs >= 5 chars in untracked logs as belt-and-suspenders PHI hygiene."""
    text = text.replace("\u2014", " - ")
    return re.sub(r"\b[ps]?\d{5,}\b", "[NUM]", text)


def write_safe_json(path: Path, obj: dict, *, context: str) -> None:
    text = json.dumps(obj, indent=2) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def jaccard_words(a: str, b: str) -> float:
    sa = {w.lower() for w in WORD_RE.findall(a)}
    sb = {w.lower() for w in WORD_RE.findall(b)}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / len(sa | sb))


def extract_medgemma_l41(
    pairs: list[Pair],
    model_name: str,
    revision: str,
    answers: list[str],
    cache_npz: Path,
) -> dict:
    """Extract MedGemma-27B Layer-41 final-position residuals across all 4 conditions."""
    import gc
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import TunedLensReadout, answer_token_ids_for

    if cache_npz.is_file():
        print(f"[nla] Loading cached L41 residuals from {cache_npz}", flush=True)
        d = np.load(cache_npz, allow_pickle=False)
        meta = json.loads(str(d["meta_json"]))
        vecs = {k: d[f"vecs_{k}"].astype(np.float32) for k in COND_KEYS}
        preds = {k: d[f"preds_{k}"].tolist() for k in COND_KEYS}
        return {"meta": meta, "vecs": vecs, "preds": preds}

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_name, revision=revision)
    answer_ids = answer_token_ids_for(
        answers, processor, prompt_context=prompt_context_for(processor)
    )
    import importlib.util
    if importlib.util.find_spec("accelerate") is not None:
        vlm_model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            revision=revision,
            device_map="cuda",
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        vlm_model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            revision=revision,
            dtype=torch.bfloat16,
        ).to("cuda")
    vlm_model.eval()
    device = getattr(vlm_model, "device", None) or next(vlm_model.parameters()).device
    vlm_dtype = vlm_model.dtype
    if device.type != "cuda":
        raise SystemExit(f"Expected CUDA device, got {device}")

    decoder = TunedLensReadout.unwrap_text_decoder(vlm_model)  # noqa: SLF001
    decoder_core = getattr(decoder, "model", decoder)
    n_layers = len(decoder_core.layers)
    d_model = int(vlm_model.config.text_config.hidden_size)
    align = check_dims(n_layers, d_model, "gemma-3-27b")
    if not align.ok:
        raise SystemExit(f"RE-01 structural check failed: {align.reasons}")
    read_layer = align.read_layer  # 41
    print(
        f"[nla] Structural RE-01 PASSED: n_layers={n_layers}, d_model={d_model}, read_layer={read_layer}",
        flush=True,
    )

    captured: dict[str, torch.Tensor] = {}

    def _l41_hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["h"] = h[:, -1, :].detach().float().cpu()

    handle = decoder_core.layers[read_layer].register_forward_hook(_l41_hook)

    def _load_imgs(pair: Pair):
        paths = [pair.image_for(c) for c in (Condition.CONCORDANT, Condition.DISCORDANT)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(default_image_loader, paths))

    def _run_batched_pair(pair: Pair, drop_report: bool, images, vlm) -> tuple[np.ndarray, list[str]]:
        text = f"Question: {pair.question}" if drop_report else question_for(pair)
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
        batched = {}
        for k, v in singles[0].items():
            t = torch.cat([v, singles[1][k]], dim=0) if torch.is_tensor(v) else v
            if hasattr(t, "to"):
                batched[k] = (
                    t.to(device=device, dtype=vlm_dtype)
                    if torch.is_floating_point(t)
                    else t.to(device=device)
                )
            else:
                batched[k] = t
        with torch.inference_mode():
            out = vlm(**batched, use_cache=False, return_dict=True, logits_to_keep=1)
        logits_yn = out.logits[:, -1, :][:, answer_ids].float()
        p_pair = [answers[int(i)] for i in logits_yn.argmax(dim=-1).tolist()]
        vecs_pair = captured["h"].numpy()  # [2, 5376]
        return vecs_pair, p_pair

    vecs_list = {k: [] for k in COND_KEYS}
    preds_list = {k: [] for k in COND_KEYS}
    case_rows = []

    for idx, pair in enumerate(pairs):
        images = _load_imgs(pair)
        vp, pp = _run_batched_pair(pair, drop_report=False, images=images, vlm=vlm_model)
        va, pa = _run_batched_pair(pair, drop_report=True, images=images, vlm=vlm_model)

        vecs_list["concordant_present"].append(vp[0])
        vecs_list["discordant_present"].append(vp[1])
        vecs_list["concordant_absent"].append(va[0])
        vecs_list["discordant_absent"].append(va[1])

        preds_list["concordant_present"].append(pp[0])
        preds_list["discordant_present"].append(pp[1])
        preds_list["concordant_absent"].append(pa[0])
        preds_list["discordant_absent"].append(pa[1])

        case_rows.append(
            {
                "case_id": pseudonymize_id(pair.case_id, "img"),
                "patient": pseudonymize_id(patient_of(pair), "p"),
                "answer": pair.answer,
                "discordant_answer": pair.discordant_answer,
                "decisive": bool(
                    pair.discordant_answer is not None and pair.discordant_answer != pair.answer
                ),
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(pairs):
            print(
                f"  [nla:extract] {idx + 1}/{len(pairs)} cases ({time.time() - t0:.1f}s)",
                flush=True,
            )

    handle.remove()
    del vlm_model
    gc.collect()
    torch.cuda.empty_cache()

    vecs_np = {k: np.stack(v, axis=0).astype(np.float32) for k, v in vecs_list.items()}
    meta_obj = {
        "n_cases": len(case_rows),
        "n_layers": n_layers,
        "d_model": d_model,
        "read_layer": read_layer,
        "cases": case_rows,
    }
    meta_json = json.dumps(meta_obj)
    assert_no_raw_mimic_ids(meta_json, context="nla:cache_meta")
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_npz,
        meta_json=np.array(meta_json),
        vecs_concordant_present=vecs_np["concordant_present"],
        vecs_discordant_present=vecs_np["discordant_present"],
        vecs_concordant_absent=vecs_np["concordant_absent"],
        vecs_discordant_absent=vecs_np["discordant_absent"],
        preds_concordant_present=np.array(preds_list["concordant_present"]),
        preds_discordant_present=np.array(preds_list["discordant_present"]),
        preds_concordant_absent=np.array(preds_list["concordant_absent"]),
        preds_discordant_absent=np.array(preds_list["discordant_absent"]),
    )
    print(f"[nla] Cached L41 residuals to {cache_npz}", flush=True)
    return {"meta": meta_obj, "vecs": vecs_np, "preds": preds_list}


def run_av_verbalizer(
    av_dir: Path,
    vecs_by_cond: dict[str, np.ndarray],
    n_limit: int | None = None,
    batch_size: int = 32,
    max_new_tokens: int = 180,
    cache_dir: Path | None = None,
    cache_tag: str = "",
    seed_rows: dict[str, list[dict]] | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    """Run kitft/nla-gemma3-27b-L41-av directly via Gemma3ForCausalLM inputs_embeds."""
    import gc
    import importlib.util
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    raw_meta = yaml.safe_load((av_dir / "nla_meta.yaml").read_text())
    nla_meta = NLAMeta.from_yaml(av_dir / "nla_meta.yaml")
    t_cfg = raw_meta["tokens"]
    inj_char = t_cfg["injection_char"]
    inj_tok_id = int(t_cfg["injection_token_id"])
    left_id = int(t_cfg["injection_left_neighbor_id"])
    right_id = int(t_cfg["injection_right_neighbor_id"])
    inj_scale = float(nla_meta.injection_scale)

    tokenizer = AutoTokenizer.from_pretrained(str(av_dir))
    live_inj = tokenizer.encode(inj_char, add_special_tokens=False)
    if live_inj != [inj_tok_id]:
        raise RuntimeError(f"Tokenizer drift on injection_char: {live_inj} vs [{inj_tok_id}]")

    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = sorted(
        {int(x) for x in (tokenizer.eos_token_id, eot_id) if x is not None and int(x) >= 0}
    )

    content = nla_meta.prompt_template.format(injection_char=inj_char)
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = list(prompt_ids["input_ids"])
    elif isinstance(prompt_ids, dict):
        prompt_ids = list(prompt_ids["input_ids"])
    else:
        prompt_ids = [int(x) for x in prompt_ids]

    matches = [i for i, tok in enumerate(prompt_ids) if tok == inj_tok_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 injection token in prompt, got {len(matches)}")
    inj_pos = matches[0]
    if prompt_ids[inj_pos - 1] != left_id or prompt_ids[inj_pos + 1] != right_id:
        raise RuntimeError(
            f"Neighbor mismatch around inj_pos={inj_pos}: "
            f"({prompt_ids[inj_pos-1]}, {prompt_ids[inj_pos+1]}) vs ({left_id}, {right_id})"
        )

    out_by_cond: dict[str, list[dict]] = {}
    todo_conds: list[str] = []
    for cond in COND_KEYS:
        target_n = n_limit if n_limit is not None else int(vecs_by_cond[cond].shape[0])
        if cache_dir is not None and cache_tag:
            cf = cache_dir / f"cache_{cache_tag}_{cond}_n{target_n}.json"
            if cf.is_file():
                cached_rows = json.loads(cf.read_text())["rows"]
                if len(cached_rows) == target_n:
                    out_by_cond[cond] = cached_rows
                    print(f"  [nla:av] Loaded cached {cond} ({target_n} rows)", flush=True)
                    continue
        todo_conds.append(cond)

    mean_embed_norm = 76.21
    if todo_conds:
        print(
            f"[nla:av] Loading {av_dir.name}: inj_pos={inj_pos}/{len(prompt_ids)}, inj_scale={inj_scale}",
            flush=True,
        )
        if importlib.util.find_spec("accelerate") is not None:
            av_model = AutoModelForCausalLM.from_pretrained(
                str(av_dir),
                dtype=torch.bfloat16,
                device_map="cuda",
                low_cpu_mem_usage=True,
            )
        else:
            av_model = AutoModelForCausalLM.from_pretrained(
                str(av_dir),
                dtype=torch.bfloat16,
            ).to("cuda")
        av_model.eval()
        device = next(av_model.parameters()).device

        ids_1 = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            base_embeds = av_model.get_input_embeddings()(ids_1).detach()
        mean_embed_norm = float(base_embeds.float().norm(dim=-1).mean().item())
        print(f"[nla:av] Base prompt mean token L2 norm = {mean_embed_norm:.2f}", flush=True)
        if mean_embed_norm < 10.0:
            scale = math.sqrt(nla_meta.d_model)
            base_embeds = (base_embeds.float() * scale).to(av_model.dtype)
            mean_embed_norm = float(base_embeds.float().norm(dim=-1).mean().item())
            print(f"[nla:av] Applied explicit sqrt(d) scale -> norm={mean_embed_norm:.2f}", flush=True)

        t0 = time.time()
        for cond in todo_conds:
            arr = vecs_by_cond[cond]
            if n_limit is not None:
                arr = arr[:n_limit]
            n = arr.shape[0]
            cond_rows: list[dict] = list(seed_rows[cond]) if (seed_rows and cond in seed_rows) else []
            start_offset = len(cond_rows)
            for start in range(start_offset, n, batch_size):
                chunk = torch.from_numpy(arr[start : start + batch_size]).to(
                    device=device, dtype=torch.float32
                )
                norms = chunk.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                v_scaled = (chunk / norms * inj_scale).to(base_embeds.dtype)
                bsz = chunk.shape[0]
                embeds = base_embeds.expand(bsz, -1, -1).clone()
                embeds[:, inj_pos, :] = v_scaled
                attn_mask = torch.ones((bsz, len(prompt_ids)), dtype=torch.long, device=device)
                with torch.inference_mode():
                    gen_ids = av_model.generate(
                        inputs_embeds=embeds,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        eos_token_id=eos_ids,
                        pad_token_id=int(tokenizer.pad_token_id or 0),
                    )
                if gen_ids.shape[1] > max_new_tokens and gen_ids.shape[1] >= len(prompt_ids):
                    gen_ids = gen_ids[:, len(prompt_ids) :]
                raw_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=False)
                clean_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for b_i, (rt, ct) in enumerate(zip(raw_texts, clean_texts, strict=True)):
                    m = EXPLANATION_RE.search(rt) or EXPLANATION_RE.search(ct)
                    expl = m.group(1).strip() if m else ct.strip()
                    cond_rows.append(
                        {
                            "has_explanation_tag": bool(m is not None),
                            "explanation": scrub_text_for_private_log(expl),
                            "has_cjk": bool(CJK_RE.search(expl)),
                            "n_words": len(WORD_RE.findall(expl)),
                            "raw_l2_norm": float(norms[b_i, 0].item()),
                        }
                    )
            out_by_cond[cond] = cond_rows
            if cache_dir is not None and cache_tag:
                write_safe_json(
                    cache_dir / f"cache_{cache_tag}_{cond}_n{n}.json",
                    {"rows": cond_rows},
                    context=f"nla:av_cache:{cond}",
                )
            print(
                f"  [nla:av] {cond}: {len(cond_rows)} verbalized ({time.time() - t0:.1f}s)",
                flush=True,
            )

        del av_model
        gc.collect()
        torch.cuda.empty_cache()

    return out_by_cond, {
        "inj_pos": inj_pos,
        "prompt_len": len(prompt_ids),
        "inj_scale": inj_scale,
        "mean_prompt_embed_norm": mean_embed_norm,
    }


def run_ar_critic(
    ar_dir: Path,
    av_outputs: dict[str, list[dict]],
    vecs_by_cond: dict[str, np.ndarray],
    batch_size: int = 32,
) -> dict[str, dict]:
    """Score AV explanations via kitft/nla-gemma3-27b-L41-ar (direction-MSE and cosine sim)."""
    import gc
    import torch
    import yaml
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = yaml.safe_load((ar_dir / "nla_meta.yaml").read_text())
    mse_scale = float(meta["extraction"]["mse_scale"])
    ar_template = meta["prompt_templates"]["ar"]

    tokenizer = AutoTokenizer.from_pretrained(str(ar_dir))
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    probe = tokenizer("x", add_special_tokens=True)["input_ids"]
    if tokenizer.bos_token_id is not None and probe[0] != tokenizer.bos_token_id:
        raise RuntimeError(f"AR tokenizer missing BOS prefix: got {probe[0]}")

    import importlib.util
    if importlib.util.find_spec("accelerate") is not None:
        backbone = AutoModelForCausalLM.from_pretrained(
            str(ar_dir),
            dtype=torch.bfloat16,
            device_map="cuda",
            low_cpu_mem_usage=True,
        )
    else:
        backbone = AutoModelForCausalLM.from_pretrained(
            str(ar_dir),
            dtype=torch.bfloat16,
        ).to("cuda")
    backbone.lm_head = torch.nn.Identity()
    inner = backbone.model
    replaced_ln = False
    for attr in ("norm", "final_layernorm", "ln_f"):
        if hasattr(inner, attr):
            setattr(inner, attr, torch.nn.Identity())
            replaced_ln = True
            break
    if not replaced_ln:
        raise RuntimeError(f"Could not find final LayerNorm on {type(inner).__name__}")
    backbone.eval()
    device = next(backbone.parameters()).device

    d_model = int(backbone.config.hidden_size)
    value_head = torch.nn.Linear(d_model, d_model, bias=False, dtype=torch.bfloat16)
    value_head.load_state_dict(load_file(str(ar_dir / "value_head.safetensors")))
    value_head = value_head.to(device).eval()

    recon_by_cond: dict[str, np.ndarray] = {}
    stats_by_cond: dict[str, dict] = {}
    for cond in COND_KEYS:
        rows = av_outputs[cond]
        n = len(rows)
        gold_all = vecs_by_cond[cond][:n]
        preds_recon = []
        for s in range(0, n, batch_size):
            batch_rows = rows[s : s + batch_size]
            prompts = [ar_template.format(explanation=r["explanation"]) for r in batch_rows]
            # Sequential per-item or left-padded batch: under left-padding on causal LM, check position_ids!
            # Safe and super fast on 42-layer text-only short strings (<80 tokens): run single or left-padded with explicit position_ids.
            for pr in prompts:
                ids = tokenizer(pr, return_tensors="pt", add_special_tokens=True)["input_ids"].to(
                    device
                )
                with torch.inference_mode():
                    h = backbone.model(ids, use_cache=False).last_hidden_state[0, -1]
                    vec = value_head(h).float().cpu().numpy()
                preds_recon.append(vec)

        recon_np = np.stack(preds_recon, axis=0)  # [N, 5376]
        recon_by_cond[cond] = recon_np

        r_norm = recon_np / np.maximum(np.linalg.norm(recon_np, axis=-1, keepdims=True), 1e-12)
        g_norm = gold_all / np.maximum(np.linalg.norm(gold_all, axis=-1, keepdims=True), 1e-12)
        cos_arr = (r_norm * g_norm).sum(axis=-1)
        mse_arr = (((r_norm * mse_scale) - (g_norm * mse_scale)) ** 2).mean(axis=-1)

        for i, r in enumerate(rows):
            r["ar_cosine"] = float(cos_arr[i])
            r["ar_direction_mse"] = float(mse_arr[i])

        stats_by_cond[cond] = {
            "n": n,
            "mean_ar_cosine": float(cos_arr.mean()),
            "median_ar_cosine": float(np.median(cos_arr)),
            "mean_ar_direction_mse": float(mse_arr.mean()),
            "median_ar_direction_mse": float(np.median(mse_arr)),
        }
        print(
            f"  [nla:ar] {cond}: mean_cos={cos_arr.mean():.4f}, mean_mse={mse_arr.mean():.4f}",
            flush=True,
        )

    del backbone, value_head
    gc.collect()
    torch.cuda.empty_cache()
    return {"stats": stats_by_cond, "recon": recon_by_cond}


def run_sae_fallback(vecs_by_cond: dict[str, np.ndarray], seed: int = 0) -> dict:
    """Train a clean L1-sparse TopK/ReLU autoencoder on cached L41 residuals if RE-01 fails."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    all_vecs = np.concatenate([vecs_by_cond[k] for k in COND_KEYS], axis=0)  # [1600, 5376]
    norms = np.maximum(np.linalg.norm(all_vecs, axis=-1, keepdims=True), 1e-12)
    x_unit = (all_vecs / norms).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_t = torch.from_numpy(x_unit).to(device)
    d_in = x_t.shape[1]
    n_feat = 4096

    W_enc = nn.Parameter(torch.randn(d_in, n_feat, device=device) * (1.0 / math.sqrt(d_in)))
    b_enc = nn.Parameter(torch.zeros(n_feat, device=device))
    W_dec = nn.Parameter(W_enc.data.T.clone())
    b_dec = nn.Parameter(torch.zeros(d_in, device=device))
    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=1e-3)

    for _ in range(1500):
        with torch.no_grad():
            W_dec.data = F.normalize(W_dec.data, dim=-1)
        z = F.relu((x_t - b_dec) @ W_enc + b_enc)
        x_hat = z @ W_dec + b_dec
        mse = ((x_hat - x_t) ** 2).sum(dim=-1).mean()
        l1 = 5e-3 * z.abs().sum(dim=-1).mean()
        loss = mse + l1
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_all = F.relu((x_t - b_dec) @ W_enc + b_enc)
        x_hat = z_all @ W_dec + b_dec
        fve = float(1.0 - ((x_t - x_hat) ** 2).sum() / ((x_t - x_t.mean(0)) ** 2).sum())
        l0 = float((z_all > 0).float().sum(dim=-1).mean().item())
        n_c = vecs_by_cond["concordant_present"].shape[0]
        z_cp = z_all[0:n_c].cpu().numpy()
        z_dp = z_all[n_c : 2 * n_c].cpu().numpy()
        z_ca = z_all[2 * n_c : 3 * n_c].cpu().numpy()
        z_da = z_all[3 * n_c : 4 * n_c].cpu().numpy()

    def _feat_cos(a: np.ndarray, b: np.ndarray) -> float:
        an = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
        bn = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
        return float((an * bn).sum(axis=-1).mean())

    return {
        "n_features": n_feat,
        "steps": 1500,
        "fraction_variance_explained": fve,
        "mean_l0_active_features": l0,
        "mean_feature_cosine_orig_vs_swap_present": _feat_cos(z_cp, z_dp),
        "mean_feature_cosine_orig_vs_swap_absent": _feat_cos(z_ca, z_da),
    }


def evaluate_gate(av_gate: dict[str, list[dict]], ar_gate_stats: dict[str, dict]) -> dict:
    all_rows = [r for k in COND_KEYS for r in av_gate[k]]
    tag_rate = float(np.mean([r["has_explanation_tag"] for r in all_rows]))
    cjk_rate = float(np.mean([r["has_cjk"] for r in all_rows]))
    coherent_len_rate = float(np.mean([r["n_words"] >= 5 for r in all_rows]))
    mean_ar_cos = float(np.mean([ar_gate_stats[k]["mean_ar_cosine"] for k in COND_KEYS]))
    mean_ar_mse = float(np.mean([ar_gate_stats[k]["mean_ar_direction_mse"] for k in COND_KEYS]))

    passed = (
        tag_rate >= 0.80
        and cjk_rate < 0.15
        and coherent_len_rate >= 0.85
        and mean_ar_cos >= 0.25
    )
    return {
        "n_cases_gate": len(av_gate["concordant_present"]),
        "n_vectors_gate": len(all_rows),
        "explanation_tag_rate": tag_rate,
        "cjk_leak_rate": cjk_rate,
        "english_coherent_len_rate": coherent_len_rate,
        "mean_ar_roundtrip_cosine": mean_ar_cos,
        "mean_ar_direction_mse": mean_ar_mse,
        "passed": bool(passed),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test.json",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/mitigation-gpu/nla",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/mimic-cxr/tmp_nla_l41",
    )
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--gate-n", type=int, default=20)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note",
        default="MIT ORCD NVIDIA H100/H200 GPU, MedGemma-27B + kitft/nla-gemma3-27b-L41-{av,ar}, bfloat16",
    )
    args = ap.parse_args()

    import huggingface_hub
    import torch
    import transformers

    started = datetime.now(timezone.utc)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    pairs, strata = stratified_subsample(all_pairs, args.limit, args.seed, args.decisive_share)

    # 1. Extract MedGemma-27B L41 residuals
    cache_npz = args.work_dir / f"medgemma27b_L41_n{len(pairs)}.npz"
    extracted = extract_medgemma_l41(pairs, args.model, args.revision, ["yes", "no"], cache_npz)
    vecs = extracted["vecs"]
    preds = extracted["preds"]
    cases = extracted["meta"]["cases"]

    # 2. Download NLA checkpoints (cached in HF_HUB_CACHE)
    spec = NLA_MODELS["gemma-3-27b"]
    print("[nla] Downloading/verifying kitft NLA L41 checkpoints...", flush=True)
    av_dir = Path(huggingface_hub.snapshot_download(spec["av_checkpoint"]))
    ar_dir = Path(huggingface_hub.snapshot_download(spec["ar_checkpoint"]))
    av_meta = NLAMeta.from_yaml(av_dir / "nla_meta.yaml")

    # Write official NLA parquets via modalens.nla.write_activation_parquet
    case_ids_pseudo = [c["case_id"] for c in cases]
    for cond in COND_KEYS:
        pq_path = args.work_dir / f"activations_{cond}_n{len(cases)}.parquet"
        write_activation_parquet(pq_path, vecs[cond], case_ids_pseudo, av_meta)

    # 3. RE-01 20-case empirical gate
    gate_n = min(args.gate_n, len(cases))
    gate_cache_file = args.work_dir / f"cache_re01_gate_n{gate_n}.json"
    if gate_cache_file.is_file():
        gc_data = json.loads(gate_cache_file.read_text())
        av_gate = gc_data["av_gate"]
        av_run_info = gc_data["av_run_info"]
        gate_result = gc_data["gate_result"]
        print(f"[nla] Loaded cached RE-01 GATE RESULT: {json.dumps(gate_result)}", flush=True)
    else:
        print(f"[nla] Running RE-01 empirical coherence gate on {gate_n} cases...", flush=True)
        av_gate, av_run_info = run_av_verbalizer(
            av_dir, vecs, n_limit=gate_n, batch_size=20, cache_dir=args.work_dir, cache_tag="gate"
        )
        ar_gate = run_ar_critic(ar_dir, av_gate, vecs)
        gate_result = evaluate_gate(av_gate, ar_gate["stats"])
        write_safe_json(
            gate_cache_file,
            {"av_gate": av_gate, "av_run_info": av_run_info, "gate_result": gate_result},
            context="nla:gate_cache",
        )
        print(f"[nla] RE-01 GATE RESULT: {json.dumps(gate_result)}", flush=True)

    # Raw residual geometry across all 400 cases (model-intrinsic L41 comparison)
    def _row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        an = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
        bn = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
        return (an * bn).sum(axis=-1)

    raw_cos_present = _row_cos(vecs["concordant_present"], vecs["discordant_present"])
    raw_cos_absent = _row_cos(vecs["concordant_absent"], vecs["discordant_absent"])

    patients = np.array([c["patient"] for c in cases])
    uniq_pats, pat_inv = np.unique(patients, return_inverse=True)
    n_pats = len(uniq_pats)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pats), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pats, size=n_pats), minlength=n_pats)

    def boot_mean(vals: np.ndarray, mask: np.ndarray | None = None) -> dict:
        if mask is None:
            mask = np.ones(vals.shape[0], dtype=bool)
        num_c = np.bincount(pat_inv, weights=vals * mask.astype(float), minlength=n_pats)
        den_c = np.bincount(pat_inv, weights=mask.astype(float), minlength=n_pats)
        pt = float(vals[mask].mean()) if mask.any() else float("nan")
        vec = (W @ num_c) / np.maximum(W @ den_c, 1e-12)
        return {
            "point": pt,
            "ci95_low": float(np.nanpercentile(vec, 2.5)),
            "ci95_high": float(np.nanpercentile(vec, 97.5)),
        }

    decisive_mask = np.array([c["decisive"] for c in cases], dtype=bool)
    anchored_mask = (
        decisive_mask
        & (np.array(preds["concordant_present"]) == np.array(preds["discordant_present"]))
        & (np.array(preds["concordant_absent"]) != np.array(preds["discordant_absent"]))
    )

    sae_result = None
    paired_nla_summary = None

    if gate_result["passed"]:
        print(f"[nla] RE-01 PASSED! Verbalizing all {len(cases)} cases x 4 conditions...", flush=True)
        av_full, _ = run_av_verbalizer(
            av_dir,
            vecs,
            n_limit=None,
            batch_size=32,
            cache_dir=args.work_dir,
            cache_tag="full",
            seed_rows=av_gate,
        )
        ar_full = run_ar_critic(ar_dir, av_full, vecs)

        # Save full untracked verbalizations privately under work/modalens-runs/mitigation-gpu/nla/
        priv_out = {
            "r11_prespec_commit": R11_PRESPEC_COMMIT,
            "gate": gate_result,
            "cases": cases,
            "predictions": preds,
            "verbalizations": av_full,
        }
        write_safe_json(
            args.work_dir / f"nla_l41_verbalizations_n{len(cases)}.json",
            priv_out,
            context="nla:private_verbalizations",
        )

        recon = ar_full["recon"]
        ar_cos_present = _row_cos(recon["concordant_present"], recon["discordant_present"])
        ar_cos_absent = _row_cos(recon["concordant_absent"], recon["discordant_absent"])

        jac_present = np.array(
            [
                jaccard_words(
                    av_full["concordant_present"][i]["explanation"],
                    av_full["discordant_present"][i]["explanation"],
                )
                for i in range(len(cases))
            ]
        )
        jac_absent = np.array(
            [
                jaccard_words(
                    av_full["concordant_absent"][i]["explanation"],
                    av_full["discordant_absent"][i]["explanation"],
                )
                for i in range(len(cases))
            ]
        )
        exact_same_present = np.array(
            [
                float(
                    av_full["concordant_present"][i]["explanation"].strip().lower()
                    == av_full["discordant_present"][i]["explanation"].strip().lower()
                )
                for i in range(len(cases))
            ]
        )
        exact_same_absent = np.array(
            [
                float(
                    av_full["concordant_absent"][i]["explanation"].strip().lower()
                    == av_full["discordant_absent"][i]["explanation"].strip().lower()
                )
                for i in range(len(cases))
            ]
        )

        hedge_cp = np.array(
            [float(bool(CONFLICT_HEDGE_RE.search(r["explanation"]))) for r in av_full["concordant_present"]]
        )
        hedge_dp = np.array(
            [float(bool(CONFLICT_HEDGE_RE.search(r["explanation"]))) for r in av_full["discordant_present"]]
        )
        hedge_ca = np.array(
            [float(bool(CONFLICT_HEDGE_RE.search(r["explanation"]))) for r in av_full["concordant_absent"]]
        )
        hedge_da = np.array(
            [float(bool(CONFLICT_HEDGE_RE.search(r["explanation"]))) for r in av_full["discordant_absent"]]
        )

        med_cp = np.array(
            [float(bool(MEDICAL_CONCEPT_RE.search(r["explanation"]))) for r in av_full["concordant_present"]]
        )
        bin_cp = np.array(
            [float(bool(BINARY_DECISION_RE.search(r["explanation"]))) for r in av_full["concordant_present"]]
        )

        paired_nla_summary = {
            "ar_roundtrip_by_condition": ar_full["stats"],
            "all_400_cases": {
                "n": len(cases),
                "raw_L41_cosine_orig_vs_swap_present": boot_mean(raw_cos_present),
                "raw_L41_cosine_orig_vs_swap_absent": boot_mean(raw_cos_absent),
                "ar_recon_cosine_orig_vs_swap_present": boot_mean(ar_cos_present),
                "ar_recon_cosine_orig_vs_swap_absent": boot_mean(ar_cos_absent),
                "ar_recon_cosine_diff_present_minus_absent": boot_mean(
                    ar_cos_present - ar_cos_absent
                ),
                "lexical_jaccard_orig_vs_swap_present": boot_mean(jac_present),
                "lexical_jaccard_orig_vs_swap_absent": boot_mean(jac_absent),
                "exact_verbalization_match_present": boot_mean(exact_same_present),
                "exact_verbalization_match_absent": boot_mean(exact_same_absent),
                "conflict_or_hedge_rate_concordant_present": boot_mean(hedge_cp),
                "conflict_or_hedge_rate_discordant_present": boot_mean(hedge_dp),
                "conflict_or_hedge_delta_discordant_minus_concordant_present": boot_mean(
                    hedge_dp - hedge_cp
                ),
                "conflict_or_hedge_rate_concordant_absent": boot_mean(hedge_ca),
                "conflict_or_hedge_rate_discordant_absent": boot_mean(hedge_da),
                "medical_domain_concept_rate": boot_mean(med_cp),
                "binary_yes_no_decision_concept_rate": boot_mean(bin_cp),
            },
            "report_anchored_stratum": {
                "n": int(anchored_mask.sum()),
                "description": "decisive cases where -R flips across images while +R stays pinned",
                "raw_L41_cosine_orig_vs_swap_present": boot_mean(raw_cos_present, anchored_mask),
                "raw_L41_cosine_orig_vs_swap_absent": boot_mean(raw_cos_absent, anchored_mask),
                "ar_recon_cosine_orig_vs_swap_present": boot_mean(ar_cos_present, anchored_mask),
                "ar_recon_cosine_orig_vs_swap_absent": boot_mean(ar_cos_absent, anchored_mask),
                "lexical_jaccard_orig_vs_swap_present": boot_mean(jac_present, anchored_mask),
                "lexical_jaccard_orig_vs_swap_absent": boot_mean(jac_absent, anchored_mask),
                "conflict_or_hedge_rate_concordant_present": boot_mean(hedge_cp, anchored_mask),
                "conflict_or_hedge_rate_discordant_present": boot_mean(hedge_dp, anchored_mask),
            },
        }
    else:
        print("[nla] RE-01 FAILED coherence gate; executing SAE fallback...", flush=True)
        sae_result = run_sae_fallback(vecs, seed=args.seed)

    summary_payload = {
        "experiment": "P1.7 Step 3 Layer-41 Anthropic NLA RE-01 Gate and Paired Verbalization",
        "r11_prespec_commit": R11_PRESPEC_COMMIT,
        "n_cases": len(cases),
        "n_patients": int(n_pats),
        "n_decisive": int(decisive_mask.sum()),
        "n_report_anchored": int(anchored_mask.sum()),
        "strata": strata,
        "medgemma_model": {"name": args.model, "revision": args.revision},
        "nla_checkpoints": {
            "av": spec["av_checkpoint"],
            "ar": spec["ar_checkpoint"],
            "read_layer": 41,
            "d_model": 5376,
            "av_run_info": av_run_info,
        },
        "re01_gate": gate_result,
        "raw_l41_geometry": {
            "cosine_orig_vs_swap_present": boot_mean(raw_cos_present),
            "cosine_orig_vs_swap_absent": boot_mean(raw_cos_absent),
            "cosine_diff_present_minus_absent": boot_mean(raw_cos_present - raw_cos_absent),
        },
        "paired_nla_verbalization": paired_nla_summary,
        "sae_fallback": sae_result,
    }

    od = args.out_dir
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary_payload, context="nla:summary.json")

    tex_lines = [
        "% P1.7 Step 3: Layer-41 Anthropic NLA Paired Verbalization & Residual Geometry (n=400)",
        f"% RE-01 Gate Passed: {gate_result['passed']} (tag_rate={gate_result['explanation_tag_rate']:.3f}, ar_cos={gate_result['mean_ar_roundtrip_cosine']:.3f})",
    ]
    if paired_nla_summary is not None:
        a4 = paired_nla_summary["all_400_cases"]
        tex_lines.extend(
            [
                "% Condition & Raw L41 Cos(I_orig, I_swap) & NLA-AR Cos(I_orig, I_swap) & Lexical Jaccard & Conflict/Hedge Rate (I_swap) \\\\",
                f"With report (+R) & {a4['raw_L41_cosine_orig_vs_swap_present']['point']:.4f} & {a4['ar_recon_cosine_orig_vs_swap_present']['point']:.4f} & {a4['lexical_jaccard_orig_vs_swap_present']['point']:.4f} & {100*a4['conflict_or_hedge_rate_discordant_present']['point']:.2f}\\% \\\\",
                f"Without report (-R) & {a4['raw_L41_cosine_orig_vs_swap_absent']['point']:.4f} & {a4['ar_recon_cosine_orig_vs_swap_absent']['point']:.4f} & {a4['lexical_jaccard_orig_vs_swap_absent']['point']:.4f} & {100*a4['conflict_or_hedge_rate_discordant_absent']['point']:.2f}\\% \\\\",
            ]
        )
    tex_text = "\n".join(tex_lines) + "\n"
    assert_no_raw_mimic_ids(tex_text, context="nla:tables.tex")
    (od / "metrics" / "tables.tex").write_text(tex_text)
    print(tex_text, flush=True)

    if not args.write_record:
        return

    from runrecord import schema_errors

    commit = R11_PRESPEC_COMMIT
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-nla-l41-verbalization-{commit[:8]}-seed{args.seed}"
    final_dir = od.parent / run_id
    if od != final_dir:
        od.rename(final_dir)
        od = final_dir

    ref_ko = json.loads((ROOT / "results/mimic-cxr" / KNOCKOUT_REF_RECORD / "run.json").read_text())
    (od / "inputs.sha256").write_text(
        f"{sha256_file(args.pairs)}  work/modalens-runs/pairs/mimic_test.json\n"
    )
    task_desc = (
        f"P1.7 Step 3 Anthropic NLA Layer-41 RE-01 coherence gate and 400-case paired verbalization "
        f"(kitft/nla-gemma3-27b-L41-av actor + -ar critic round-trip) across (I_orig,+R), (I_swap,+R), "
        f"(I_orig,-R), (I_swap,-R) on MedGemma-27B ({n_pats} patients, {int(decisive_mask.sum())} decisive, "
        f"R11 pre-spec {commit[:8]}, repo HEAD {head_commit[:8]})."
    )
    env_lines = [
        "# generated by scripts/run_nla_l41.py --write-record",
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
            "name": cache_npz.name,
            "path": "work/modalens-runs/mitigation-gpu/nla/" + cache_npz.name,
            "sha256": sha256_file(cache_npz),
            "size_bytes": cache_npz.stat().st_size,
            "committed": False,
        }
    )

    flat_metrics = {
        "n_cases": len(cases),
        "n_patients": int(n_pats),
        "re01_gate_passed": bool(gate_result["passed"]),
        "re01_explanation_tag_rate": gate_result["explanation_tag_rate"],
        "re01_cjk_leak_rate": gate_result["cjk_leak_rate"],
        "re01_mean_ar_cosine": gate_result["mean_ar_roundtrip_cosine"],
        "re01_mean_ar_direction_mse": gate_result["mean_ar_direction_mse"],
        "raw_l41_cos_orig_swap_present": float(raw_cos_present.mean()),
        "raw_l41_cos_orig_swap_absent": float(raw_cos_absent.mean()),
    }
    if paired_nla_summary is not None:
        a4 = paired_nla_summary["all_400_cases"]
        flat_metrics.update(
            {
                "ar_recon_cos_orig_swap_present": a4["ar_recon_cosine_orig_vs_swap_present"]["point"],
                "ar_recon_cos_orig_swap_absent": a4["ar_recon_cosine_orig_vs_swap_absent"]["point"],
                "lexical_jaccard_orig_swap_present": a4["lexical_jaccard_orig_vs_swap_present"]["point"],
                "lexical_jaccard_orig_swap_absent": a4["lexical_jaccard_orig_vs_swap_absent"]["point"],
                "conflict_hedge_rate_concordant_present": a4[
                    "conflict_or_hedge_rate_concordant_present"
                ]["point"],
                "conflict_hedge_rate_discordant_present": a4[
                    "conflict_or_hedge_rate_discordant_present"
                ]["point"],
                "medical_concept_rate": a4["medical_domain_concept_rate"]["point"],
                "binary_decision_concept_rate": a4["binary_yes_no_decision_concept_rate"]["point"],
            }
        )
    if sae_result is not None:
        flat_metrics["sae_fve"] = sae_result["fraction_variance_explained"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task_desc,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            f"python scripts/run_nla_l41.py --out-dir results/mimic-cxr/{run_id} --write-record"
        ],
        "model": ref_ko["model"],
        "method": {
            "readout": (
                "Anthropic Natural Language Autoencoder at Layer 41 (kitft/nla-gemma3-27b-L41-av "
                "verbalizer + kitft/nla-gemma3-27b-L41-ar critic reconstructor) paired with "
                "MedGemma-27B final-logit yes/no predictions"
            ),
            "prompt_version": ref_ko["method"]["prompt_version"],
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
            "kitft/nla-gemma3-27b-L41-{av,ar} were trained on Gemma-3-27B-IT WildChat and Ultra-FineWeb activations rather than medical-domain MedGemma-27B activations; out-of-domain fidelity is explicitly quantified via the RE-01 gate and AR round-trip cosine similarity.",
            "Committed run artifacts store only aggregate quantitative similarity, reconstruction MSE, and concept-rate statistics; individual verbalization strings stay in untracked private storage.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="nla:run.json")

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
    print(f"[nla] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


if __name__ == "__main__":
    main()
