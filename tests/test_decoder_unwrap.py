"""GL-05 #65: the multimodal loader's inner-decoder unwrap and the hidden_states convention.

``TunedLensReadout.load`` loads ``google/medgemma-27b-it`` through ``AutoModelForImageTextToText``
and attaches the tuned lens to ``_unwrap_text_decoder(model)``. Two things about that were
asserted in the issue and measured once on a GPU, but never pinned:

  * which module the unwrap returns, and that it has the 62 blocks and width 5376 the NLA
    sidecar and the lens translators are shaped for;
  * how ``output_hidden_states`` indexes that decoder: entry i+1 is decoder block i's own
    output for every block except the last, whose entry is the post-final-norm
    ``last_hidden_state`` (transformers ``capture_outputs``, ``tie_last_hidden_states=True``).

Both are pinned here from the pinned checkpoint's config alone, no weights. The module
structure is instantiated on the meta device from the real config, and the convention is
exercised on a 4-block random-init model built from that same config and the same classes,
because it is a property of the transformers forward path, not of the weights. The
measurement on the real checkpoint is ``results/mimic-cxr/20260905T225759Z-mimic-cxr-decoder-unwrap-check-a04742a-seed0``.

Shape tests only, per CONTRIBUTING section 3; the config is the real one. It is read from the
hub cache when the pinned snapshot is there, else from the committed fixture, and the first
test proves the two are the same bytes so the fixture cannot drift.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from modalens.checks import check_dims  # noqa: E402
from modalens.lens import TunedLensReadout, capture_residuals  # noqa: E402
from modalens.render import (  # noqa: E402
    DEFAULT_MODEL,
    MedGemmaLogitLens,
    _answer_position_residuals,
    _decoder_shape,
)

MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "medgemma-27b-it-2d3e00ea-config.json"
N_LAYERS, D_MODEL = 62, 5376
TINY_BLOCKS, TINY_WIDTH = 4, 32


def _hub_cache_config() -> Path | None:
    from huggingface_hub.constants import HF_HUB_CACHE

    path = (Path(HF_HUB_CACHE) / f"models--{MODEL.replace('/', '--')}" / "snapshots"
            / REVISION / "config.json")
    return path if path.is_file() else None


def pinned_config():
    """The pinned checkpoint's config: the hub-cache snapshot when present, else the fixture."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(str(_hub_cache_config() or FIXTURE))


def _wrapper_on_meta(cfg):
    """The multimodal wrapper with its real module tree and no weights allocated."""
    from transformers import AutoModelForImageTextToText

    with torch.device("meta"):
        return AutoModelForImageTextToText.from_config(cfg)


def _module_name(model, module) -> str:
    return {id(m): name for name, m in model.named_modules()}[id(module)]


def test_fixture_is_the_pinned_snapshot_config_byte_for_byte():
    cached = _hub_cache_config()
    if cached is None:
        pytest.skip("hub cache has no snapshot of the pinned revision; the fixture stands alone")
    assert (hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            == hashlib.sha256(cached.read_bytes()).hexdigest())


def test_unwrap_returns_the_inner_text_decoder_with_62_blocks_of_width_5376():
    cfg = pinned_config()
    assert cfg.architectures == ["Gemma3ForConditionalGeneration"]
    assert (cfg.text_config.num_hidden_layers, cfg.text_config.hidden_size) == (N_LAYERS, D_MODEL)

    model = _wrapper_on_meta(cfg)
    assert type(model).__name__ == cfg.architectures[0]
    decoder = TunedLensReadout._unwrap_text_decoder(model)

    # the lens attaches to the text decoder itself, never the multimodal wrapper around it
    assert decoder is not model
    assert type(decoder).__name__ == "Gemma3TextModel"
    # transformers 5.x nests it under .model; 4.5x exposed it one level up
    assert _module_name(model, decoder) in ("model.language_model", "language_model")
    # the checkpoint's own "language_model.model.*" tensors are mapped onto this module
    mod_name = _module_name(model, decoder)
    if hasattr(type(model), "_checkpoint_conversion_mapping"):
        assert mod_name in type(model)._checkpoint_conversion_mapping.values()
    else:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping

        rules = get_checkpoint_conversion_mapping(model.config.model_type) or []
        assert any(mod_name in getattr(r, "target_patterns", ()) for r in rules)

    assert len(decoder.layers) == N_LAYERS
    assert int(decoder.config.hidden_size) == D_MODEL
    assert _decoder_shape(model) == (N_LAYERS, D_MODEL)
    assert check_dims(N_LAYERS, D_MODEL).ok, "the NLA sidecar basis and the decoder disagree"


def test_hidden_states_on_the_wrapper_are_recorded_from_the_unwrapped_decoder_blocks():
    model = _wrapper_on_meta(pinned_config())
    decoder = TunedLensReadout._unwrap_text_decoder(model)
    block_type = type(decoder.layers[0])
    assert block_type.__name__ == "Gemma3DecoderLayer"
    # output_hidden_states is collected by hooks on exactly this block class, whether the
    # forward is asked of the wrapper or of the inner decoder
    assert model._can_record_outputs["hidden_states"] is block_type
    assert decoder._can_record_outputs["hidden_states"] is block_type


def test_loader_defaults_to_the_multimodal_checkpoint_and_refuses_the_text_only_one():
    assert inspect.signature(TunedLensReadout.load).parameters["model_name"].default == MODEL
    assert DEFAULT_MODEL == MODEL
    with pytest.raises(ValueError, match="text-only"):
        MedGemmaLogitLens.load(["yes", "no"], model_name="google/medgemma-27b-text-it")


def tiny_wrapper():
    """A 4-block random-init model of the pinned family, derived from the pinned config."""
    from transformers import AutoModelForImageTextToText

    cfg = copy.deepcopy(pinned_config())
    text = cfg.text_config
    for key, value in dict(num_hidden_layers=TINY_BLOCKS, hidden_size=TINY_WIDTH,
                           intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, vocab_size=512, sliding_window=8,
                           layer_types=list(text.layer_types[:TINY_BLOCKS])).items():
        setattr(text, key, value)
    vision = cfg.vision_config
    for key, value in dict(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                           num_hidden_layers=1, image_size=28, patch_size=14).items():
        setattr(vision, key, value)
    for key, value in dict(mm_tokens_per_image=4, image_token_index=500, boi_token_index=501,
                           eoi_token_index=502).items():
        setattr(cfg, key, value)
    torch.manual_seed(0)
    return AutoModelForImageTextToText.from_config(cfg).eval()


def test_entry_i_plus_1_is_block_i_except_the_last_which_is_the_post_norm_state():
    model = tiny_wrapper()
    decoder = TunedLensReadout._unwrap_text_decoder(model)
    n = len(decoder.layers)
    assert n == TINY_BLOCKS

    captured: dict[int, torch.Tensor] = {}

    def hook_for(i):
        def hook(module, args, output):
            captured[i] = (output[0] if isinstance(output, tuple) else output).detach().clone()
        return hook

    torch.manual_seed(1)
    ids = torch.randint(2, 400, (1, 7))
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
    handles = [block.register_forward_hook(hook_for(i)) for i, block in enumerate(decoder.layers)]
    with torch.no_grad():
        try:
            states = capture_residuals(model, inputs)
        finally:
            for handle in handles:
                handle.remove()
        inner = decoder(**inputs, output_hidden_states=True).hidden_states
        embeddings = decoder.embed_tokens(ids)
        post_norm_last = decoder.norm(captured[n - 1])

    assert len(states) == n + 1
    assert torch.equal(states[0], embeddings)
    for i in range(n - 1):
        assert torch.equal(states[i + 1], captured[i]), f"entry {i + 1} is not block {i}'s output"

    # the last entry is NOT block n-1's output: it is that output through the final norm
    assert not torch.equal(states[n], captured[n - 1])
    assert (states[n] - captured[n - 1]).abs().max().item() > 1e-3
    assert torch.equal(states[n], post_norm_last)

    # asking the unwrapped decoder directly gives the same tuple, same indexing
    assert len(inner) == len(states)
    assert all(torch.equal(a, b) for a, b in zip(inner, states))

    # so the renderer's row k (states[1:]) is block k's residual for k < n-1 and the post-norm
    # state at row n-1, for the tuned lens and the trainer alike
    rows = _answer_position_residuals(states, inputs["attention_mask"], (n, TINY_WIDTH))
    assert len(rows) == n
    assert torch.equal(rows[0], captured[0][0, -1, :])
    assert torch.equal(rows[n - 1], post_norm_last[0, -1, :])
