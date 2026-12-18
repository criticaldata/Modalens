"""NLA reuse wrapper (RE-02 / RE-03).

We do NOT re-implement Natural Language Autoencoders. We adapt our activations to the
format the released repo expects and call its self-contained inference file:

    https://github.com/kitft/natural_language_autoencoders  (Apache-2.0)
    inference:  https://github.com/kitft/nla-inference

The released NLA reads activations at ONE fixed layer per base model (roughly two-thirds
through): Gemma-3-27B-IT at layer 41, Gemma-3-12B-IT at layer 32. Verbalization is anchored
at that layer.

NOTE (per @maximinl #1/#3): these NLA are trained on the Gemma-3 BASE models. Reusing the
27B NLA on MedGemma-27B is gated on the RE-01 structural + empirical checks. There is NO
released NLA for MedGemma-4B, and the Gemma-3-12B NLA is NOT a drop-in for MedGemma-4B
(different base/width). So if the 27B empirical gate fails, the fallback is to train a
MedGemma-specific NLA or drop to the SAE (RE-05), not to run the 12B NLA on MedGemma-4B.

Upstream contract, verified against the real released sidecar
``kitft/nla-gemma3-27b-L41-av/nla_meta.yaml`` and ``kitft/natural_language_autoencoders``
``nla/config.py`` / ``nla/schema.py``:
  - actor/critic ids are ``kitft/nla-gemma3-27b-L41-av`` / ``-ar`` (``gemma3``, no hyphen).
  - ``nla_inference.py``'s positional checkpoint must be a LOCAL HF-format directory that
    contains ``nla_meta.yaml`` (use ``snapshot_download`` first).
  - the released model sidecar is ``kind: nla_model`` and carries: top-level ``d_model``, a
    release-scrubber-added top-level ``extraction_layer_index`` (the read layer; there is NO
    ``extraction.layer`` or top-level ``layer``), ``extraction.injection_scale``,
    ``tokens.injection_char``, and ``prompt_templates.av`` (or ``.actor``).
  - the input parquet has ONE column, ``activation_vector`` (fixed-size ``float32`` list);
    the upstream client normalizes/scales the vectors internally via ``normalize_activation``
    (to ``injection_scale`` L2-norm), so we write RAW residuals and must NOT pre-scale them.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Sentinel the sidecar may carry for extraction.injection_scale, resolved at load time to
# sqrt(d_model) (matches kitft nla/schema.py::resolve_target_scale). Explicit null / "raw"
# means "no normalization, use raw vectors".
_SCALE_SQRT_D = "sqrt_d_model"


def resolve_injection_scale(raw, d_model: int) -> float | None:
    """Resolve a sidecar/CLI injection-scale value to a concrete float or None.

    Mirrors kitft ``nla/schema.py::resolve_target_scale``: ``None``/``"raw"``/``"none"`` ->
    ``None`` (raw, no normalization); ``"sqrt_d_model"`` -> ``sqrt(d_model)``; a number or
    numeric string -> that exact L2 norm. Raises on an uninterpretable value.
    """
    if raw is None or raw in ("raw", "none"):
        return None
    if raw == _SCALE_SQRT_D:
        return math.sqrt(d_model)
    if isinstance(raw, str):
        return float(raw)  # ValueError on a bad string, loudly
    if isinstance(raw, (int, float)):
        return float(raw)
    raise ValueError(f"injection_scale must be null/'raw'/{_SCALE_SQRT_D!r}/number, got {raw!r}")

# Released checkpoints and their fixed read layer. IDs verified against kitft/nla-inference
# (note: "gemma3", not "gemma-3"). Re-verify the exact HF revision before a run.
NLA_MODELS = {
    "gemma-3-27b": {"layer": 41, "n_layers": 62, "d_model": 5376,
                    "av_checkpoint": "kitft/nla-gemma3-27b-L41-av",
                    "ar_checkpoint": "kitft/nla-gemma3-27b-L41-ar"},
    "gemma-3-12b": {"layer": 32, "n_layers": 48, "d_model": 3840,
                    "av_checkpoint": "kitft/nla-gemma3-12b-L32-av",
                    "ar_checkpoint": "kitft/nla-gemma3-12b-L32-ar"},
}


@dataclass(frozen=True)
class NLAMeta:
    """Fields from the NLA checkpoint's ``nla_meta.yaml`` sidecar; we match, not invent.

    Parsed fail-closed against the real released schema: the read ``layer`` comes from the
    top-level ``extraction_layer_index`` (the scrubber-added key on released actor
    checkpoints), NOT ``extraction.layer`` or a top-level ``layer``. ``d_model`` is top-level
    for a ``nla_model`` sidecar (nested under ``extraction`` for a ``nla_dataset`` one).
    ``injection_scale`` is resolved via :func:`resolve_injection_scale` and may legitimately
    be ``None`` (raw); every other field is mandatory and a missing one raises rather than
    silently defaulting to ``0`` / ``1.0`` / ``""``.
    """

    layer: int
    d_model: int
    injection_scale: float | None
    injection_token: str
    prompt_template: str
    kind: str

    @classmethod
    def from_yaml(cls, path: str | Path, role: str = "av") -> NLAMeta:
        import yaml  # from the [nla] extra

        p = Path(path)
        raw = yaml.safe_load(p.read_text())
        if not isinstance(raw, dict):
            raise TypeError(f"{p}: sidecar is not a mapping")

        def require(value, what: str):
            if value is None:
                raise ValueError(
                    f"{p}: missing required NLA sidecar field '{what}'. This does not look "
                    f"like a released kitft nla_meta.yaml; refusing to guess."
                )
            return value

        kind = require(raw.get("kind"), "kind")
        if kind not in ("nla_model", "nla_dataset"):
            raise ValueError(f"{p}: unknown sidecar kind {kind!r}")

        # d_model: top-level for nla_model, nested under extraction for nla_dataset.
        extraction = raw.get("extraction") or {}
        d_model = extraction.get("d_model") if kind == "nla_dataset" else raw.get("d_model")
        d_model = int(require(d_model, "d_model"))

        # read layer: released actor checkpoints carry a top-level extraction_layer_index;
        # tolerate a legacy top-level `layer` but never `extraction.layer` (it isn't written).
        layer = raw.get("extraction_layer_index", raw.get("layer"))
        layer = int(require(layer, "extraction_layer_index"))

        # injection_scale may resolve to None (raw); the KEY must still be present so we know
        # the vector convention this checkpoint was trained with.
        if "injection_scale" not in extraction:
            raise ValueError(f"{p}: missing required field 'extraction.injection_scale'")
        injection_scale = resolve_injection_scale(extraction["injection_scale"], d_model)

        injection_token = require((raw.get("tokens") or {}).get("injection_char"),
                                  "tokens.injection_char")

        templates = raw.get("prompt_templates") or {}
        prompt_template = templates.get(role) or templates.get("av") or templates.get("actor")
        prompt_template = require(prompt_template, f"prompt_templates.{role}")

        return cls(
            layer=layer,
            d_model=d_model,
            injection_scale=injection_scale,
            injection_token=str(injection_token),
            prompt_template=str(prompt_template),
            kind=str(kind),
        )


def ensure_local_checkpoint(repo_id_or_path: str) -> str:
    """Return a local HF-format directory for ``nla_inference.py``'s positional argument.

    If given a HF repo id, snapshot it (needs ``huggingface_hub``); if given an existing
    directory, return it unchanged. ``nla_inference.py`` requires a local dir with the
    ``nla_meta.yaml`` sidecar, not a bare repo id.
    """
    p = Path(repo_id_or_path)
    if p.exists():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id_or_path)


def write_activation_parquet(
    path: str | Path,
    vectors: np.ndarray,
    case_ids: list[str],
    meta: NLAMeta,
) -> Path:
    """Write the activation parquet in the layout ``nla_inference.py`` consumes.

    Vectors are written RAW. The upstream client (``normalize_activation``) rescales them to
    ``meta.injection_scale`` L2-norm internally, so pre-normalizing/scaling here would double
    apply it. We only validate width and row count and match the exact column layout.
    """
    import pyarrow as pa  # from the [models] extra
    import pyarrow.parquet as pq

    v = np.asarray(vectors, dtype="float32")
    if v.ndim != 2:
        raise ValueError(f"vectors must be (n, d_model), got {v.shape}")
    if v.shape[1] != meta.d_model:
        raise ValueError(f"d_model mismatch: vectors {v.shape[1]} vs sidecar {meta.d_model}")
    if len(case_ids) != v.shape[0]:
        raise ValueError("case_ids length must match number of vectors")
    # upstream nla_inference.py reads a fixed-size-list float32 column named
    # `activation_vector` (verified vs kitft nla/schema.py::ACTIVATION_COLUMN).
    activation_type = pa.list_(pa.float32(), v.shape[1])
    table = pa.table({
        "case_id": pa.array(case_ids),
        "activation_vector": pa.array(v.tolist(), type=activation_type),
        "layer": pa.array([meta.layer] * v.shape[0]),
    })
    out = Path(path)
    pq.write_table(table, out)
    return out


def run_av(
    av_checkpoint: str,
    parquet_path: str | Path,
    sglang_url: str = "http://localhost:30000",
    nla_inference_py: str | Path = "nla_inference.py",
) -> subprocess.CompletedProcess:
    """Call the released AV (activation verbalizer) on an activation parquet.

    ``av_checkpoint`` must be a LOCAL HF-format directory (see :func:`ensure_local_checkpoint`).
    The SGLang server at ``sglang_url`` must have been launched against that same actor dir
    with ``--disable-radix-cache``. Thin shell-out; we do not re-implement inference.
    """
    ckpt_dir = ensure_local_checkpoint(av_checkpoint)
    cmd = [
        "python", str(nla_inference_py), ckpt_dir,
        "--sglang-url", sglang_url,
        "--parquet", str(parquet_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nla_inference.py failed (exit {proc.returncode}).\nSTDERR:\n{proc.stderr}"
        )
    return proc
