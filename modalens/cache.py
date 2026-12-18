"""Residual / readout caching (TR-01) and the shared cache data contract.

For each pair we run the model on the concordant and discordant variant, capture the
decoder residual stream at every layer, decode per-layer implicit answers with a labelled
readout method (logit-lens baseline or trained tuned lens), and persist both so the numpy
analysis runs offline and resumably.

Data contract (see CONTRIBUTING.md §6). ``render_and_readout(pair, condition)`` returns:
    readout:            (n_layers, n_answers)   per-layer implicit-answer distribution
    all_layer_residual: (n_layers, d_model)     decoder residual at every layer

``ReadoutStore`` then holds, for N cases:
    concordant / discordant:  (N, n_layers, n_answers)  -> trajectory (TR-03/04/05)
    all_layer_residual:       (N, n_layers, d_model)    -> probe (PR), steering (IV)
    read_layer_residual:      (N, d_model)              -> NLA verbalization at L41 (NL)

Keeping all-layer residuals is what makes the probe and per-case commitment-layer steering
possible; caching only the NLA layer (the previous contract) could not feed them. Residuals
are large, so store fp16 and, if disk is tight, restrict to the probe/steer subset.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .residual_dtype import (
    STORAGE_KIND,
    decode_bf16,
    encode_bf16,
    refuse_untagged_uint16,
    warn_if_nonfinite,
)
from .schema import Condition, Pair


@dataclass
class ReadoutStore:
    """Per-dataset store of readouts, residuals, and model/readout provenance."""

    case_ids: list[str]
    concordant: np.ndarray            # (N, n_layers, n_answers)
    discordant: np.ndarray            # (N, n_layers, n_answers)
    all_layer_residual: np.ndarray | None = None  # (N, n_layers, d_model) concordant residuals
    read_layer: int | None = None     # the NLA read layer (e.g. 41 for Gemma-3-27B)
    answer_labels: list[str] | None = None
    readout_method: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    prompt_version: str | None = None
    residual_storage: str | None = None  # how all_layer_residual is encoded on disk (#403).
    # "bfloat16-as-uint16" is current. Absent/float16 means a LEGACY store written before
    # #403, whose late layers may hold inf: float16's 65504 ceiling sits below the
    # magnitudes the deep layers reach. Recorded explicitly so a reader never has to infer
    # from dtype whether the values it is about to fit on are trustworthy.
    render_config: str | None = None  # e.g. "preprocessing=downsample_2x" (EXP-M45 #100 /
    # EXP-M43 #98 review): a renderer-level knob (modality_order, preprocessing, ...) changes
    # what was actually cached without changing model/prompt_version, so two stores built
    # under different knob settings were otherwise indistinguishable from the store alone.
    # Free-form and additive on purpose -- new knobs append rather than growing the schema.

    def _decode_slice(self, raw: np.ndarray) -> np.ndarray:
        """Decode a slice of ``all_layer_residual`` to float32 (#403).

        Slice first, decode second: decoding the whole (N, n_layers, d_model) array to
        float32 to read one layer costs n_layers times the memory for no benefit.
        """
        # since #433 the residual is decoded once at load, so a slice of it is already
        # float32; decoding again here would reinterpret real floats as a bit pattern
        return np.asarray(raw, dtype=np.float32)

    @property
    def read_layer_residual(self) -> np.ndarray | None:
        """(N, d_model) residual at the NLA read layer, for verbalization (NL).

        Decoded, not raw. Under the #403 storage fix ``all_layer_residual`` holds the uint16
        bit pattern of a bfloat16, so slicing it directly returns integers in the thousands
        rather than residual values, and every downstream consumer silently gets garbage.
        """
        if self.all_layer_residual is None or self.read_layer is None:
            return None
        return self._decode_slice(self.all_layer_residual[:, self.read_layer, :])

    def commitment_layer_residual(self, commitment_layers: np.ndarray) -> np.ndarray:
        """(N, d_model) residual at each case's own commitment layer, for steering (IV).

        ``commitment_layers[i]`` is case i's commitment layer (from
        ``modalens.trajectory.commitment_layer``); cases whose layer is ``None`` must be
        dropped by the caller before calling this.
        """
        if self.all_layer_residual is None:
            raise ValueError("all_layer_residual not cached; re-run caching with residuals")
        cl = np.asarray(commitment_layers, dtype=int)
        if cl.shape[0] != self.all_layer_residual.shape[0]:
            raise ValueError("commitment_layers must have one entry per case")
        # decoded for the same reason as read_layer_residual: the stored dtype is a bit
        # pattern under #403, not a number to do arithmetic on
        return self._decode_slice(self.all_layer_residual[np.arange(cl.shape[0]), cl, :])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        payload: dict[str, np.ndarray] = {
            "case_ids": np.array(self.case_ids),
            "concordant": self.concordant,
            "discordant": self.discordant,
        }
        if self.all_layer_residual is not None:
            # in memory the residual is always float32 (see load); on disk it goes back to
            # whatever residual_storage says, so a load/save round trip is lossless
            payload["all_layer_residual"] = (
                encode_bf16(self.all_layer_residual)
                if self.residual_storage == STORAGE_KIND
                else self.all_layer_residual)
        if self.read_layer is not None:
            payload["read_layer"] = np.array(self.read_layer)
        if self.answer_labels is not None:
            payload["answer_labels"] = np.asarray(self.answer_labels)
        for key in ("readout_method", "model_name", "model_revision", "prompt_version",
                    "render_config", "residual_storage"):
            value = getattr(self, key)
            if value is not None:
                payload[key] = np.array(value)
        np.savez_compressed(out, **payload)
        return out.with_suffix(".npz") if out.suffix != ".npz" else out

    @classmethod
    def load(cls, path: str | Path) -> ReadoutStore:
        d = np.load(path, allow_pickle=True)
        return cls(
            case_ids=[str(x) for x in d["case_ids"]],
            concordant=d["concordant"],
            discordant=d["discordant"],
            all_layer_residual=_decode_on_load(d),
            read_layer=int(d["read_layer"]) if "read_layer" in d else None,
            answer_labels=(
                [str(value) for value in d["answer_labels"]]
                if "answer_labels" in d
                else None
            ),
            readout_method=_optional_scalar(d, "readout_method"),
            model_name=_optional_scalar(d, "model_name"),
            model_revision=_optional_scalar(d, "model_revision"),
            prompt_version=_optional_scalar(d, "prompt_version"),
            render_config=_optional_scalar(d, "render_config"),
            residual_storage=_optional_scalar(d, "residual_storage"),
        )

    def residuals_as_float32(self) -> np.ndarray | None:
        """``all_layer_residual`` as float32. Since #433 this is a passthrough.

        Residuals are decoded once at load, so ``all_layer_residual`` is already float32 and
        this returns it unchanged. Kept because it has many callers and because it documents
        the intent at the call site; new code can read the attribute directly.

        Original #403 contract, still true:

        Every consumer that does arithmetic on residuals should read them through here
        rather than touching the raw array, because the on-disk encoding differs between
        stores written before and after #403 and the raw dtype is not the whole story.

        A legacy float16 store is returned as-is, but only after a loud warning: those are
        the stores that can hold ``inf`` at the deep layers, and a probe fit there silently
        collapses to AUROC 0.5 rather than failing.
        """
        if self.all_layer_residual is None:
            return None

        # The non-finite warning moved to the decode point in #413, so it now fires for the
        # direct readers of all_layer_residual too rather than only for this accessor's
        # callers. Warning here as well would double it for anyone using both.
        return np.asarray(self.all_layer_residual, dtype=np.float32)


def cache_readouts(
    pairs: Iterable[Pair],
    render_and_readout,
    read_layer: int | None = None,
    keep_residuals: bool = True,
    *,
    answer_labels: list[str] | None = None,
    readout_method: str | None = None,
    model_name: str | None = None,
    model_revision: str | None = None,
    prompt_version: str | None = None,
    render_config: str | None = None,
) -> ReadoutStore:
    """Build a :class:`ReadoutStore` from pairs.

    Args:
        pairs: the concordant/discordant pairs to run.
        render_and_readout: callable ``(pair, condition) -> (readout, all_layer_residual)``
            where ``readout`` is ``(n_layers, n_answers)`` and ``all_layer_residual`` is
            ``(n_layers, d_model)``. On the GPU box this renders image+report, runs MedGemma
            with ``output_hidden_states``, and decodes with the selected readout method;
            kept injectable so caching is testable and model-agnostic.
        read_layer: the NLA read layer to expose via ``read_layer_residual`` (e.g. 41).
        keep_residuals: if False, drop the (large) all-layer residuals and keep only
            readouts (trajectory-only runs); the probe and steering then cannot run.
    """
    ids, con, dis, res = [], [], [], []
    for pair in pairs:
        c_read, c_res = render_and_readout(pair, Condition.CONCORDANT)
        d_read, _ = render_and_readout(pair, Condition.DISCORDANT)
        ids.append(pair.case_id)
        con.append(np.asarray(c_read))
        dis.append(np.asarray(d_read))
        if keep_residuals:
            # All-or-none: a single missing residual would desync residual rows from
            # case_ids/readouts and silently mislabel every downstream probe/steer row.
            if c_res is None:
                raise ValueError(
                    f"keep_residuals=True but render_and_readout returned no residual for "
                    f"case {pair.case_id!r}. Fix render_and_readout or pass keep_residuals=False."
                )
            res.append(np.asarray(c_res))

    if not ids:
        return ReadoutStore(
            case_ids=[],
            concordant=np.empty((0, 0, 0)),
            discordant=np.empty((0, 0, 0)),
            all_layer_residual=None,
            read_layer=read_layer,
            answer_labels=answer_labels,
            readout_method=readout_method,
            model_name=model_name,
            model_revision=model_revision,
            prompt_version=prompt_version,
            render_config=render_config,
        )

    concordant = np.stack(con)
    discordant = np.stack(dis)
    all_layer_residual = np.stack(res) if keep_residuals else None
    # The renderer hands back residuals already encoded (#403). Tag the store with the
    # encoding it actually holds, rather than assuming: an untagged store reads as legacy
    # float16, which is exactly the ambiguity this field exists to remove. uint16 is the
    # bfloat16 bit pattern and nothing else, so the dtype identifies the encoding.
    residual_storage = None
    if all_layer_residual is not None:
        residual_storage = (
            STORAGE_KIND if all_layer_residual.dtype == np.uint16
            else str(all_layer_residual.dtype)
        )
    _validate_store_shapes(ids, concordant, discordant, all_layer_residual, read_layer)
    if answer_labels is not None and len(answer_labels) != concordant.shape[2]:
        raise ValueError(
            f"{len(answer_labels)} answer labels for {concordant.shape[2]} readout columns"
        )
    return ReadoutStore(
        case_ids=ids,
        concordant=concordant,
        discordant=discordant,
        all_layer_residual=all_layer_residual,
        read_layer=read_layer,
        answer_labels=answer_labels,
        readout_method=readout_method,
        model_name=model_name,
        model_revision=model_revision,
        prompt_version=prompt_version,
        residual_storage=residual_storage,
        render_config=render_config,
    )



def _decode_on_load(data) -> np.ndarray | None:
    """Residuals, decoded to float32 at load time (#433).

    #403 fixed the two named accessors, but 29 call sites across 21 files read
    ``all_layer_residual`` directly, and on a bfloat16-as-uint16 store that is the raw bit
    pattern: integers in the thousands where residual values belong. Nothing was broken at the
    time only because the three bf16 stores happened to be consumed exclusively through
    ``residuals_as_float32``. That is correctness by coincidence of which store a script is
    pointed at, and those three are the corrected stores every lane is meant to migrate to.

    Decoding here makes every consumer correct without touching any of them, and ``save``
    re-encodes, so the on-disk format is unchanged. The cost is memory: the largest store is
    about 4 GB as float32 against 2 GB as uint16. That is the right trade against a corruption
    whose symptom is an unremarkable-looking AUROC near chance.
    """
    if "all_layer_residual" not in data:
        return None
    raw = data["all_layer_residual"]
    if _optional_scalar(data, "residual_storage") == STORAGE_KIND:
        return decode_bf16(raw)
    # One decode point means one place to refuse an undecodable store. Putting this on the
    # accessors instead left the 29 direct readers of all_layer_residual unguarded, which is
    # the same gap #433 closed for decoding. Raised by @duckyquang on #413.
    refuse_untagged_uint16(raw)
    # A legacy float16 store is readable but must not be read quietly, and putting this
    # on residuals_as_float32 left the direct readers of all_layer_residual unwarned.
    warn_if_nonfinite(raw, context='legacy float16 residual store')
    return raw

def _optional_scalar(data, key: str) -> str | None:
    return str(data[key].item()) if key in data else None


def _validate_store_shapes(
    case_ids: list[str],
    concordant: np.ndarray,
    discordant: np.ndarray,
    all_layer_residual: np.ndarray | None,
    read_layer: int | None,
) -> None:
    """Fail loudly if rows are misaligned or a shape/read-layer bound is violated."""
    n = len(case_ids)
    if concordant.shape[0] != n or discordant.shape[0] != n:
        raise ValueError(
            f"row mismatch: {n} cases but concordant={concordant.shape[0]}, "
            f"discordant={discordant.shape[0]}"
        )
    if concordant.ndim != 3 or discordant.ndim != 3:
        raise ValueError("readouts must be (N, n_layers, n_answers)")
    if concordant.shape[1] != discordant.shape[1]:
        raise ValueError("concordant and discordant must share n_layers")
    if all_layer_residual is not None:
        if all_layer_residual.ndim != 3:
            raise ValueError("all_layer_residual must be (N, n_layers, d_model)")
        if all_layer_residual.shape[0] != n:
            raise ValueError(
                f"residual rows ({all_layer_residual.shape[0]}) != cases ({n}); "
                f"all-or-none residuals violated"
            )
        n_layers = all_layer_residual.shape[1]
        if n_layers != concordant.shape[1]:
            raise ValueError(
                f"residual n_layers ({n_layers}) != readout n_layers ({concordant.shape[1]})"
            )
        if read_layer is not None and not 0 <= read_layer < n_layers:
            raise ValueError(f"read_layer {read_layer} out of bounds for {n_layers} layers")
