#!/usr/bin/env python3
"""Profile MedGemma tuned-lens training memory and throughput (GL-03).

Measures three regimes on one GPU:
  1) frozen model load
  2) one optimizer step on early/middle/late translators only
  3) one optimizer step on all layer translators

Does not write a trained lens. Emits JSON to stdout and optionally to --out.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor
from tuned_lens.nn.lenses import TunedLens, TunedLensConfig
from tuned_lens.nn.unembed import Unembed

from modalens.lens import TunedLensReadout

DEFAULT_MODEL = "google/medgemma-27b-it"
DEFAULT_REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
PROBE_LAYERS = (0, 31, 61)


def _bytes_to_gib(n: int) -> float:
    return n / (1024**3)


def _sync_peak() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}
    torch.cuda.synchronize()
    return {
        "peak_allocated_gib": _bytes_to_gib(torch.cuda.max_memory_allocated()),
        "peak_reserved_gib": _bytes_to_gib(torch.cuda.max_memory_reserved()),
    }


def _reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _unwrap_decoder(model):
    return TunedLensReadout._unwrap_text_decoder(model)


def _decoder_core(decoder):
    return getattr(decoder, "model", decoder)


def _build_medgemma_lens(model, revision: str) -> TunedLens:
    """Build a TunedLens without upstream model_surgery Gemma3 support.

    ``tuned_lens.model_surgery.get_final_norm`` does not recognize
    ``Gemma3TextModel``. Mirror the logit-lens path in ``modalens.render``:
    final RMSNorm on the unwrapped decoder core + the multimodal lm_head.
    """
    decoder = _unwrap_decoder(model)
    core = _decoder_core(decoder)
    final_norm = getattr(core, "norm", None)
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is None and hasattr(decoder, "get_output_embeddings"):
        output_embeddings = decoder.get_output_embeddings()
    if final_norm is None or output_embeddings is None:
        raise ValueError("could not locate MedGemma final norm / output embeddings")
    if not isinstance(output_embeddings, nn.Linear):
        raise TypeError(f"expected Linear unembedding, got {type(output_embeddings)}")

    hidden_size = int(getattr(core.config, "hidden_size", output_embeddings.in_features))
    n_layers = int(core.config.num_hidden_layers)

    unembed = Unembed.__new__(Unembed)
    nn.Module.__init__(unembed)
    unembed.final_norm = copy.deepcopy(final_norm)
    unembed.unembedding = copy.deepcopy(output_embeddings)
    unembed.requires_grad_(False)

    config = TunedLensConfig(
        base_model_name_or_path=getattr(model.config, "name_or_path", DEFAULT_MODEL),
        base_model_revision=revision,
        d_model=hidden_size,
        num_hidden_layers=n_layers,
        bias=True,
    )
    return TunedLens(unembed, config)


def _make_batch(processor, seq_len: int, batch_size: int, device: torch.device):
    # Text-only probe inputs: measure decoder training cost without image tokens.
    texts = ["Medical imaging question: is there consolidation? Answer briefly."] * batch_size
    encoded = processor.tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=seq_len,
    )
    return {k: v.to(device) for k, v in encoded.items()}


def _forward_text(model, batch):
    """Prefer the unwrapped causal LM/text path; fall back to the multimodal wrapper."""
    decoder = _unwrap_decoder(model)
    try:
        return decoder(**batch, output_hidden_states=True, use_cache=False)
    except TypeError:
        return model(**batch, output_hidden_states=True, use_cache=False)


def _train_step(model, lens, batch, layer_indices: list[int] | None, lr: float) -> dict:
    """One KL step against final-layer logits for selected translators.

    The frozen model forward is detached so the autograd graph only covers the
    translators. Layer KL terms are backward'd one at a time to avoid holding
    62 full-vocab logit graphs in memory on a single H100.
    """
    device = next(model.parameters()).device
    translators = list(lens.layer_translators)
    if layer_indices is None:
        trainable = translators
        selected = list(range(len(translators)))
    else:
        selected = list(layer_indices)
        trainable = [translators[i] for i in selected]

    for p in model.parameters():
        p.requires_grad_(False)
    for t in translators:
        for p in t.parameters():
            p.requires_grad_(False)
    for t in trainable:
        for p in t.parameters():
            p.requires_grad_(True)

    opt = torch.optim.Adam([p for t in trainable for p in t.parameters()], lr=lr)
    _reset_peak()
    t0 = time.perf_counter()

    with torch.no_grad():
        out = _forward_text(model, batch)
        # Drop embedding state; clone out of the no-grad region for translator training.
        hidden = [h.detach().clone() for h in out.hidden_states[1:]]
        if hasattr(out, "logits") and out.logits is not None:
            final_logits = out.logits.detach().clone()
        else:
            final_logits = lens.unembed(hidden[-1]).detach().clone()

    n_translators = len(translators)
    if len(hidden) < n_translators:
        raise ValueError(
            f"expected at least {n_translators} post-embed states, got {len(hidden)}"
        )
    final_log_probs = torch.log_softmax(final_logits[:, :-1].float(), dim=-1)

    opt.zero_grad(set_to_none=True)
    total_loss = 0.0
    scale = 1.0 / max(len(selected), 1)
    for i, idx in enumerate(selected):
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            pred = lens.forward(hidden[idx][:, :-1], idx=idx)
            log_pred = torch.log_softmax(pred.float(), dim=-1)
            layer_loss = scale * torch.nn.functional.kl_div(
                log_pred, final_log_probs, log_target=True, reduction="batchmean"
            )
        layer_loss.backward()
        total_loss += float(layer_loss.detach().cpu())
        del pred, log_pred, layer_loss
    opt.step()
    elapsed = time.perf_counter() - t0
    tokens = int(batch["input_ids"].numel())
    stats = _sync_peak()
    stats.update(
        {
            "loss": total_loss,
            "seconds": elapsed,
            "tokens": tokens,
            "tokens_per_second": tokens / elapsed if elapsed > 0 else 0.0,
            "n_translators": len(selected),
            "layers": selected,
            "grad_mode": "per_layer_backward_detached_teacher",
        }
    )
    return stats

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this profile")

    device = torch.device("cuda")
    report: dict = {
        "model": args.model,
        "revision": args.revision,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }

    _reset_peak()
    t0 = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    load_secs = time.perf_counter() - t0
    load_stats = _sync_peak()
    lens = _build_medgemma_lens(model, args.revision).to(device)

    report["load"] = {
        "seconds": load_secs,
        **load_stats,
        "n_layers": int(lens.config.num_hidden_layers),
        "d_model": int(lens.config.d_model),
        "n_translators": len(lens.layer_translators),
        "note": "TunedLens built via MedGemma unwrap; upstream surgery lacks Gemma3TextModel",
    }

    batch = _make_batch(processor, args.seq_len, args.batch_size, device)
    # Warmup forward without grads.
    with torch.inference_mode():
        _ = _forward_text(model, batch)

    # Probe early / middle / late translator indices (not the final identity layer).
    n_translators = len(lens.layer_translators)
    three = [i for i in PROBE_LAYERS if i < n_translators]
    if len(three) < 3:
        three = [0, n_translators // 2, n_translators - 1]

    report["profile_three_layers"] = _train_step(model, lens, batch, three, args.lr)
    report["profile_all_layers"] = _train_step(model, lens, batch, None, args.lr)

    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()