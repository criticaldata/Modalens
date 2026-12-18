"""Residual-alignment check (RE-01): can the NLA read MedGemma's residuals.

The released Gemma-3-27B NLA reads a specific residual basis (62 layers, d_model 5376,
read layer 41). MedGemma-27B is only NLA-compatible if its decoder is that same basis.
This confirms the shapes match before we trust a single verbalization. Needs the model
(the ``models`` extra); the pure check on already-known dims runs anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

from .nla import NLA_MODELS


@dataclass(frozen=True)
class AlignmentResult:
    ok: bool
    reasons: list[str]
    n_layers: int
    d_model: int
    read_layer: int


def check_dims(n_layers: int, d_model: int, base_model: str = "gemma-3-27b") -> AlignmentResult:
    """Compare a model's decoder dims against the NLA base it must match."""
    spec = NLA_MODELS[base_model]
    reasons = []
    if n_layers != spec["n_layers"]:
        reasons.append(f"n_layers {n_layers} != NLA base {spec['n_layers']}")
    if d_model != spec["d_model"]:
        reasons.append(f"d_model {d_model} != NLA base {spec['d_model']}")
    return AlignmentResult(
        ok=not reasons,
        reasons=reasons,
        n_layers=n_layers,
        d_model=d_model,
        read_layer=spec["layer"],
    )


def check_model(model_name: str, base_model: str = "gemma-3-27b") -> AlignmentResult:
    """Load the model config and run :func:`check_dims` against the NLA base."""
    from transformers import AutoConfig  # from the [models] extra

    cfg = AutoConfig.from_pretrained(model_name)
    # text config for multimodal models
    text_cfg = getattr(cfg, "text_config", cfg)
    n_layers = int(text_cfg.num_hidden_layers)
    d_model = int(text_cfg.hidden_size)
    return check_dims(n_layers, d_model, base_model)
