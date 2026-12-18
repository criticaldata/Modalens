#!/usr/bin/env python3
"""Convert microsoft/llava-med-v1.5-mistral-7b (original LLaVA-codebase layout, class
LlavaMistralForCausalLM) into the transformers ``LlavaForConditionalGeneration`` layout so the
image-swap audit can run it through the same driver as the other families.

The checkpoint is a standard LLaVA-1.5 recipe: Mistral-7B-Instruct-v0.2 language model, the
openai/clip-vit-large-patch14-336 vision tower (its weights are inside the checkpoint), an
``mlp2x_gelu`` projector, penultimate-layer patch features (576 tokens per image) and padded
square images. The conversion is a key rename plus the ``<image>`` token (id 32000) with the
embedding and output rows extended to 32064 as transformers' own convert_llava_weights_to_hf.py
does (new rows drawn from a normal fit to the existing embedding). Tensors are streamed shard by
shard so the login node's memory slice is never exceeded. The converted weights are written OUTSIDE
the repository; nothing here touches the shared tree.

    python scripts/convert_llava_med_to_hf.py --out $WORK/hf-converted/llava-med-v1.5-mistral-7b-hf
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_ID = "microsoft/llava-med-v1.5-mistral-7b"
SRC_SHA = "91bb16c122001ddc9cf1fd36ce1dae09448943a2"
CLIP_ID = "openai/clip-vit-large-patch14-336"
TOK_ID = "llava-hf/llava-v1.6-mistral-7b-hf"
TOK_SHA = "2424fdd47412fccc66d91719126b420e9fbd7065"
IMAGE_TOKEN = "<image>"
PAD_TO = 64


def rename(key: str) -> str:
    if key.startswith("model.vision_tower.vision_tower."):
        return "model.vision_tower." + key[len("model.vision_tower.vision_tower."):]
    if key.startswith("model.mm_projector.0."):
        return "model.multi_modal_projector.linear_1." + key[len("model.mm_projector.0."):]
    if key.startswith("model.mm_projector.2."):
        return "model.multi_modal_projector.linear_2." + key[len("model.mm_projector.2."):]
    if key == "lm_head.weight":
        return key
    if key.startswith("model."):
        return "model.language_model." + key[len("model."):]
    raise KeyError(key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard-bytes", type=int, default=2_000_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig, LlavaConfig,
                              LlavaForConditionalGeneration, LlavaProcessor, MistralConfig)

    src = Path(snapshot_download(SRC_ID, revision=SRC_SHA))
    clip = Path(snapshot_download(CLIP_ID))
    src_cfg = json.loads((src / "config.json").read_text())
    clip_cfg = json.loads((clip / "config.json").read_text())["vision_config"]
    assert src_cfg["mm_projector_type"] == "mlp2x_gelu" and src_cfg["mm_vision_select_layer"] == -2
    assert src_cfg["mm_vision_select_feature"] == "patch" and src_cfg["mm_vision_tower"] == CLIP_ID
    assert src_cfg["image_aspect_ratio"] == "pad" and not src_cfg["mm_use_im_start_end"]

    # tokenizer. The checkpoint ships only the SentencePiece model (tokenizer.model) and this
    # environment has no sentencepiece, so the fast tokenizer of llava-hf/llava-v1.6-mistral-7b-hf
    # is used instead: both models are built on Mistral-7B-Instruct-v0.2 and the two
    # tokenizer.model files are byte-identical (sha256 checked below), and that tokenizer already
    # carries <image> as id 32000 (plus <pad> at 32001).
    tok_src = Path(snapshot_download(TOK_ID, revision=TOK_SHA,
                                     allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json"]))
    import hashlib
    h = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()
    assert h(src / "tokenizer.model") == h(tok_src / "tokenizer.model"), "tokenizer.model differs"
    tok = AutoTokenizer.from_pretrained(str(tok_src))
    image_token_id = tok.convert_tokens_to_ids(IMAGE_TOKEN)
    assert image_token_id == src_cfg["vocab_size"] == 32000, image_token_id
    old_vocab = src_cfg["vocab_size"]
    new_vocab = ((len(tok) + PAD_TO - 1) // PAD_TO) * PAD_TO   # 32064

    vision_config = CLIPVisionConfig(
        hidden_size=clip_cfg["hidden_size"], intermediate_size=clip_cfg["intermediate_size"],
        num_hidden_layers=clip_cfg["num_hidden_layers"], num_attention_heads=clip_cfg["num_attention_heads"],
        image_size=clip_cfg["image_size"], patch_size=clip_cfg["patch_size"],
        projection_dim=clip_cfg["projection_dim"], hidden_act=clip_cfg["hidden_act"],
        layer_norm_eps=clip_cfg["layer_norm_eps"])
    text_config = MistralConfig(
        vocab_size=new_vocab, hidden_size=src_cfg["hidden_size"], intermediate_size=src_cfg["intermediate_size"],
        num_hidden_layers=src_cfg["num_hidden_layers"], num_attention_heads=src_cfg["num_attention_heads"],
        num_key_value_heads=src_cfg["num_key_value_heads"], max_position_embeddings=src_cfg["max_position_embeddings"],
        rms_norm_eps=src_cfg["rms_norm_eps"], rope_theta=src_cfg["rope_theta"], sliding_window=src_cfg["sliding_window"],
        hidden_act=src_cfg["hidden_act"], tie_word_embeddings=False, bos_token_id=1, eos_token_id=2,
        pad_token_id=tok.pad_token_id)
    config = LlavaConfig(vision_config=vision_config, text_config=text_config, projector_hidden_act="gelu",
                         vision_feature_layer=-2, vision_feature_select_strategy="default",
                         image_token_id=image_token_id, image_seq_length=(clip_cfg["image_size"] // clip_cfg["patch_size"]) ** 2)
    config.architectures = ["LlavaForConditionalGeneration"]
    config.torch_dtype = "bfloat16"

    # expected keys, without allocating the model
    with torch.device("meta"):
        expected = set(LlavaForConditionalGeneration(config).state_dict().keys())

    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(index.values()))
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("model-*.safetensors"):
        old.unlink()

    written: dict[str, str] = {}
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    n_out = 0
    total_out = sum(1 for _ in expected)

    def flush() -> None:
        nonlocal buf, buf_bytes, n_out
        if not buf:
            return
        n_out += 1
        name = f"model-{n_out:05d}.safetensors"
        save_file(buf, str(a.out / name), metadata={"format": "pt"})
        for k in buf:
            written[k] = name
        buf, buf_bytes = {}, 0

    torch.manual_seed(a.seed)   # the new embedding rows are drawn from the global RNG
    seen: set[str] = set()
    for shard in shards:
        with safe_open(str(src / shard), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                new = rename(key)
                if new in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
                    assert t.shape[0] == old_vocab, (key, t.shape)
                    w = t.float()
                    mu = w.mean(dim=0)
                    sigma = ((w - mu).T @ (w - mu)) / w.shape[0]
                    dist = torch.distributions.MultivariateNormal(mu, covariance_matrix=1e-5 * sigma)
                    extra = torch.stack([dist.sample() for _ in range(new_vocab - old_vocab)]).to(t.dtype)
                    t = torch.cat([t, extra], dim=0)
                assert new in expected, f"unexpected key after rename: {key} -> {new}"
                assert new not in seen, new
                seen.add(new)
                buf[new] = t.contiguous()
                buf_bytes += t.numel() * t.element_size()
                if buf_bytes >= a.shard_bytes:
                    flush()
    flush()
    missing = expected - seen
    assert not missing, f"missing keys: {sorted(missing)[:10]}"

    # rename shards to the conventional N-of-M form and write the index
    total = n_out
    final_map: dict[str, str] = {}
    for i in range(1, total + 1):
        old_name = f"model-{i:05d}.safetensors"
        new_name = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.replace(a.out / old_name, a.out / new_name)
        for k, v in written.items():
            if v == old_name:
                final_map[k] = new_name
    size = sum((a.out / n).stat().st_size for n in set(final_map.values()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": size}, "weight_map": dict(sorted(final_map.items()))}, indent=2))
    config.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    image_processor = CLIPImageProcessor.from_pretrained(str(clip))
    processor = LlavaProcessor(tokenizer=tok, image_processor=image_processor, patch_size=clip_cfg["patch_size"],
                               vision_feature_select_strategy="default", image_token=IMAGE_TOKEN,
                               num_additional_image_tokens=1)
    processor.save_pretrained(a.out)
    (a.out / "CONVERSION.md").write_text(
        f"Converted from {SRC_ID} at {SRC_SHA} with scripts/convert_llava_med_to_hf.py (seed {a.seed}): "
        f"key rename to the transformers Llava layout, tokenizer taken from {TOK_ID} at {TOK_SHA} (byte-identical SentencePiece model, `<image>` id {image_token_id}), embedding and "
        f"lm_head rows extended from {old_vocab} to {new_vocab} with rows drawn from a normal fit to the "
        f"existing rows; vision tower weights taken from inside the checkpoint; image processor from {CLIP_ID}.\n")
    print(f"wrote {total} shards, {size / 1e9:.2f} GB, {len(final_map)} tensors, vocab {old_vocab} -> {new_vocab}, "
          f"image_token_id {image_token_id}, out {a.out}")


if __name__ == "__main__":
    main()
