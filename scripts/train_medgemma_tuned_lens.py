#!/usr/bin/env python3
"""Train a MedGemma tuned lens on an independent text corpus (GL-03).

This is not a new MODALENS evaluation dataset. VQA-RAD remains evaluation-only.
Uses the multimodal MedGemma unwrap + Gemma3-compatible lens construction from
``profile_tuned_lens_memory.py`` because upstream ``tuned_lens train`` cannot
attach to ``Gemma3TextModel`` and currently breaks on torchdata imports.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from modalens.lens import TunedLensReadout

DEFAULT_MODEL = "google/medgemma-27b-it"
DEFAULT_REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
# Public non-VQA text corpus for lens fitting only (not a MODALENS eval dataset).
# Prefer the namespaced Hub id; bare "wikitext" breaks on newer huggingface_hub.
DEFAULT_DATASET = "Salesforce/wikitext"
DEFAULT_DATASET_CONFIG = "wikitext-2-raw-v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _unwrap_decoder(model):
    return TunedLensReadout._unwrap_text_decoder(model)


def _decoder_core(decoder):
    return getattr(decoder, "model", decoder)


def _build_medgemma_lens(model, revision: str) -> TunedLens:
    # These are model-stack dependencies. Keep them out of module import time so the
    # CPU-only order/audit helpers remain testable without the optional [models] extra.
    from tuned_lens.nn.lenses import TunedLens, TunedLensConfig
    from tuned_lens.nn.unembed import Unembed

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


def _forward_text(model, batch):
    decoder = _unwrap_decoder(model)
    try:
        return decoder(**batch, output_hidden_states=True, use_cache=False)
    except TypeError:
        return model(**batch, output_hidden_states=True, use_cache=False)


def order_train_rows(rows: list[str], seed: int, legacy: bool) -> tuple[list[str], dict]:
    """Return the training order and a record of how it was produced (#422).

    ``--seed`` used to be a no-op. It was passed to ``torch.manual_seed`` and recorded in
    ``run.json``, but this trainer has nothing stochastic for it to act on: the translators
    initialize to zero, the corpus is consumed in file order, and the batch index is a fixed
    modular sweep. #404 proved it on hardware, five seeds producing bit-identical checkpoints
    and readout stores, which made a seed-stability sweep vacuous rather than reassuring.

    Data order is the one degree of freedom a seed can honestly own here, so it now does.
    ``--legacy-order`` reproduces the pre-fix sequential order exactly, because the lenses
    already trained and reported were produced that way and must stay regenerable.
    """
    if legacy:
        return list(rows), {
            "data_order": "legacy-sequential",
            "seed_affects_order": False,
            "note": ("pre-#422 behaviour, kept so already-reported lenses stay reproducible. "
                     "--seed does NOT affect this run; do not use it for a seed sweep."),
        }
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    return [rows[i] for i in idx], {
        "data_order": "seeded-shuffle",
        "seed_affects_order": True,
        "first_row_indices": [int(i) for i in idx[:16]],
        "note": ("the seed permutes the training corpus. The first indices are recorded so two "
                 "runs can be shown to differ without diffing checkpoints, which is what #404 "
                 "had to do."),
    }


def _load_text_rows(dataset: str, config: str | None, split: str, text_column: str, limit: int | None):
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split=split) if config else load_dataset(dataset, split=split)
    rows = []
    for row in ds:
        text = str(row[text_column]).strip()
        if text:
            rows.append(text)
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError(f"no non-empty rows in {dataset}/{config} split={split}")
    return rows


def _tokenize_rows(tokenizer, rows: list[str], seq_len: int, device: torch.device):
    encoded = tokenizer(
        rows,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=seq_len,
    )
    return {k: v.to(device) for k, v in encoded.items()}


def _one_step(model, lens, batch, opt) -> float:
    translators = list(lens.layer_translators)
    for p in model.parameters():
        p.requires_grad_(False)
    for t in translators:
        for p in t.parameters():
            p.requires_grad_(True)

    with torch.no_grad():
        out = _forward_text(model, batch)
        hidden = [h.detach().clone() for h in out.hidden_states[1:]]
        if hasattr(out, "logits") and out.logits is not None:
            final_logits = out.logits.detach().clone()
        else:
            final_logits = lens.unembed(hidden[-1]).detach().clone()

    if len(hidden) < len(translators):
        raise ValueError(f"expected >= {len(translators)} residuals, got {len(hidden)}")

    final_log_probs = torch.log_softmax(final_logits[:, :-1].float(), dim=-1)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    scale = 1.0 / len(translators)
    device = final_log_probs.device
    for idx in range(len(translators)):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            pred = lens.forward(hidden[idx][:, :-1], idx=idx)
            log_pred = torch.log_softmax(pred.float(), dim=-1)
            layer_loss = scale * torch.nn.functional.kl_div(
                log_pred, final_log_probs, log_target=True, reduction="batchmean"
            )
        layer_loss.backward()
        total += float(layer_loss.detach().cpu())
        del pred, log_pred, layer_loss
    opt.step()
    return total


@torch.no_grad()
def _eval_mean_kl(model, lens, batches: list[dict]) -> float:
    translators = list(lens.layer_translators)
    losses = []
    for batch in batches:
        out = _forward_text(model, batch)
        hidden = [h.detach() for h in out.hidden_states[1:]]
        if hasattr(out, "logits") and out.logits is not None:
            final_logits = out.logits
        else:
            final_logits = lens.unembed(hidden[-1])
        final_log_probs = torch.log_softmax(final_logits[:, :-1].float(), dim=-1)
        total = 0.0
        for idx in range(len(translators)):
            pred = lens.forward(hidden[idx][:, :-1], idx=idx)
            log_pred = torch.log_softmax(pred.float(), dim=-1)
            total += float(
                torch.nn.functional.kl_div(
                    log_pred, final_log_probs, log_target=True, reduction="batchmean"
                ).cpu()
            )
        losses.append(total / len(translators))
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--dataset-config", default=DEFAULT_DATASET_CONFIG)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="validation")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--val-limit", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--legacy-order", action="store_true",
                        help="consume the corpus in file order, the pre-#422 behaviour, in "
                             "which --seed changes nothing. Use only to regenerate a lens "
                             "that was trained before the fix.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    # Import the heavyweight model stack only after the GPU guard. In particular,
    # AutoProcessor is not part of the core/dev dependency set, and importing it at
    # collection time made a pure CPU test fail before it could exercise --seed semantics.
    from transformers import AutoModelForImageTextToText, AutoProcessor

    # kept for any future stochastic op; on its own it changes nothing in this trainer, which
    # is what #422 was filed for. The seed's real effect is the data order set below.
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    out: Path = args.out
    ckpt_dir = out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run = {
        "schema_version": 1,
        "task": "GL-03 MedGemma tuned lens training",
        "status": "running",
        "started_at": started,
        "model": {"name": args.model, "revision": args.revision},
        "method": {
            "readout": "tuned_lens",
            "prompt_version": "text-corpus-v1",
            "answer_labels": ["n/a-next-token"],
        },
        "dataset": {
            "name": args.dataset,
            "config": args.dataset_config,
            "role": "lens_training_corpus_not_modalens_eval_dataset",
            "train_split": args.train_split,
            "val_split": args.val_split,
            "seed": args.seed,
            "note": "Independent of VQA-RAD evaluation pairs",
        },
        "hyperparameters": {
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "num_steps": args.num_steps,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "train_limit": args.train_limit,
            "val_limit": args.val_limit,
        },
        "environment": {
            "hardware": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "metrics": {},
        "limitations": [
            "Bounded first training run for GL-03; scale steps/corpus after validation.",
            "WikiText is a public text corpus for lens fitting, not a MODALENS dataset ownership claim.",
        ],
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    print("Loading model...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = processor.tokenizer
    lens = _build_medgemma_lens(model, args.revision).to(device)

    print("Loading text corpus...", flush=True)
    train_rows = _load_text_rows(
        args.dataset, args.dataset_config, args.train_split, args.text_column, args.train_limit
    )
    val_rows = _load_text_rows(
        args.dataset, args.dataset_config, args.val_split, args.text_column, args.val_limit
    )
    train_rows, order_record = order_train_rows(train_rows, args.seed, args.legacy_order)
    print(f"data order: {order_record['data_order']} "
          f"(seed {args.seed} {'affects' if order_record['seed_affects_order'] else 'does NOT affect'} it)",
          flush=True)
    (out / "train_texts.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in train_rows) + "\n")
    (out / "val_texts.jsonl").write_text("\n".join(json.dumps({"text": t}) for t in val_rows) + "\n")
    run["dataset"]["train_sha256"] = _sha256_file(out / "train_texts.jsonl")
    run["dataset"]["val_sha256"] = _sha256_file(out / "val_texts.jsonl")
    run["dataset"]["n_train_rows"] = len(train_rows)
    run["dataset"]["n_val_rows"] = len(val_rows)
    run["dataset"]["ordering"] = order_record

    opt = torch.optim.AdamW(
        [p for p in lens.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    val_batches = []
    for i in range(0, len(val_rows), args.batch_size):
        chunk = val_rows[i : i + args.batch_size]
        if len(chunk) < args.batch_size:
            break
        val_batches.append(_tokenize_rows(tokenizer, chunk, args.seq_len, device))

    metrics_path = out / "metrics" / "train.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_step = -1
    t0 = time.perf_counter()

    print(
        f"Training {args.num_steps} steps | layers={len(lens.layer_translators)} "
        f"d_model={lens.config.d_model} train_rows={len(train_rows)}",
        flush=True,
    )
    for step in range(1, args.num_steps + 1):
        start = ((step - 1) * args.batch_size) % max(len(train_rows) - args.batch_size + 1, 1)
        batch_rows = train_rows[start : start + args.batch_size]
        batch = _tokenize_rows(tokenizer, batch_rows, args.seq_len, device)
        loss = _one_step(model, lens, batch, opt)

        record = {"step": step, "train_kl": loss, "seconds": time.perf_counter() - t0}
        if step % args.checkpoint_every == 0 or step == args.num_steps:
            val_kl = _eval_mean_kl(model, lens, val_batches) if val_batches else float("nan")
            record["val_kl"] = val_kl
            ckpt = ckpt_dir / f"step_{step:05d}"
            ckpt.mkdir(parents=True, exist_ok=True)
            lens.save(ckpt)
            if val_kl < best_val:
                best_val = val_kl
                best_step = step
                best = ckpt_dir / "best"
                best.mkdir(parents=True, exist_ok=True)
                lens.save(best)
            print(
                f"step={step} train_kl={loss:.4f} val_kl={val_kl:.4f} best_step={best_step}",
                flush=True,
            )
        else:
            print(f"step={step} train_kl={loss:.4f}", flush=True)

        with metrics_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["status"] = "completed"
    run["finished_at"] = finished
    run["metrics"] = {
        "best_val_kl": best_val,
        "best_step": best_step,
        "num_steps": args.num_steps,
        "wall_seconds": time.perf_counter() - t0,
    }
    run["artifacts"] = [
        {
            "name": "best_lens",
            "path": str(ckpt_dir / "best"),
            "committed": False,
        },
        {
            "name": "train_metrics",
            "path": str(metrics_path),
            "sha256": _sha256_file(metrics_path),
            "committed": False,
        },
    ]
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
