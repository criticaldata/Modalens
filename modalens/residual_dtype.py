"""bfloat16 residual storage, carried in a uint16 array (#403).

Why not float16: the decoder runs in bfloat16, and float16's 65504 ceiling is below the
magnitudes the late layers actually reach, so the cast silently produced ``inf`` in the
committed stores (27B layers 50-60; 4B layers 28-32 on 67% of cases).

Why not float32: correct, but doubles a residual store that is already the project's binding
disk constraint (~1.3 MB/case, quota already past half).

bfloat16 is the resolution: it keeps float32's exponent range, so these magnitudes cannot
overflow, at float16's 2 bytes per value, so the stores do not grow. numpy has no native
bfloat16 and ``ml_dtypes`` is not installed here, so the values travel as the raw uint16 bit
pattern and ``decode_bf16`` puts them back. The tradeoff bfloat16 makes is mantissa bits
(8 against float16's 11); that costs relative precision, which a probe standardizes away,
whereas the lost range destroyed the value outright.
"""

from __future__ import annotations

import warnings

import numpy as np

STORAGE_KIND = "bfloat16-as-uint16"


def encode_bf16(values: np.ndarray) -> np.ndarray:
    """float32/float64 -> the uint16 bit pattern of the round-to-nearest-even bfloat16.

    bfloat16 is the top 16 bits of a float32, so encoding is a shift. The added rounding
    term is what makes it round-to-nearest-even instead of truncate-toward-zero: truncation
    biases every stored value toward zero, and that bias would accumulate coherently across
    a 5376-dim residual rather than cancelling.
    """
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    bits = f32.view(np.uint32)
    # round-to-nearest-even: add half an ULP, biased by the retained low bit
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    # NaN must stay NaN: adding the rounding term to a NaN pattern can carry into the
    # exponent and produce an infinity, turning "missing" into a very large number.
    is_nan = np.isnan(f32)
    rounded = np.where(is_nan, bits, bits + rounding)
    encoded = (rounded >> np.uint32(16)).astype(np.uint16)

    # Validate the ENCODED representation, not just the input. bfloat16 keeps float32's
    # exponent range but not its mantissa, so the largest finite bfloat16 (~3.3895e38) sits
    # BELOW the largest finite float32 (~3.4028e38): a float32 in that band is finite going
    # in and rounds to inf coming out. assert_finite_residuals runs on the input and passes,
    # which is exactly the float16 failure this module exists to prevent, reintroduced one
    # step later. Found by @maximinl in review on #413.
    became_infinite = np.isinf(decode_bf16(encoded)) & np.isfinite(f32)
    if became_infinite.any():
        worst = float(np.abs(f32[became_infinite]).max())
        raise ValueError(
            f"encode_bf16: {int(became_infinite.sum())} finite float32 value(s) overflow to "
            f"infinity in bfloat16 (largest magnitude {worst:.6e}; the largest finite "
            f"bfloat16 is {float(decode_bf16(np.array([0x7F7F], dtype=np.uint16))[0]):.6e}). "
            f"Refusing to write a store whose values would decode to inf, which is the "
            f"#403/#400 failure mode this encoding exists to prevent."
        )
    return encoded


def refuse_untagged_uint16(raw) -> None:
    """Refuse a uint16 residual array that carries no ``residual_storage`` tag (#403).

    A uint16 residual can only be a bfloat16 bit pattern; float residuals are never stored as
    unsigned integers. Without the tag the decode path is skipped and ``astype(float32)``
    turns the bit patterns into integers in the thousands (1.0 reads back as 16256.0), which
    is a silent, plausible-looking corruption rather than an error: a probe fits it happily
    and reports a meaningless number. Refusing is the only safe reading, since guessing that
    an untagged store is bfloat16 would silently rewrite the meaning of any store that really
    did hold small unsigned integers. Found by @maximinl in review on #413.

    This lives here rather than in ``cache`` because both decode paths need it and only one
    had it: ``ReadoutStore.load`` refused an untagged uint16 store while
    ``load_residual_float32`` returned 16256.0 for 1.0 from the same file. One guard with one
    home is the only way those two cannot drift again. Second finding by @maximinl on #413.
    """
    if raw is not None and np.asarray(raw).dtype == np.uint16:
        raise ValueError(
            "residual store has dtype uint16 but no residual_storage tag, so it cannot be "
            f"decoded: expected residual_storage={STORAGE_KIND!r}. Reading it as plain "
            "integers would silently return bit patterns (1.0 reads back as 16256.0). "
            "Re-cache with the current code, or set residual_storage on the store if it is "
            "known to be a bfloat16 bit pattern."
        )


def warn_if_nonfinite(values: np.ndarray, *, context: str = "residual store") -> None:
    """Warn, naming the layers, when a legacy float16 store carries ``inf`` (#403/#400).

    A legacy store is returned rather than refused, because refusing would make every
    pre-#403 artifact unreadable and some of them are still the published number. But it must
    not be returned quietly: ``inf`` at the deep layers collapses a probe fit there to AUROC
    0.5, which reads as a real result. This is at the decode point rather than on the named
    accessor because the accessor is one caller of about thirty. Raised by @maximinl on #413.
    """
    array = np.asarray(values)
    if array.dtype == np.uint16 or np.isfinite(array).all():
        return
    layers: list[int] = []
    if array.ndim == 3:
        layers = [int(i) for i in range(array.shape[1])
                  if not np.isfinite(array[:, i, :]).all()]
    warnings.warn(
        f"{context} carries non-finite values at layers {layers} (#403/#400). Any probe fit "
        f"at those layers is invalid. Re-cache with the current code, which stores bfloat16 "
        f"and refuses to write inf.",
        RuntimeWarning,
        stacklevel=3,
    )


def decode_bf16(stored: np.ndarray) -> np.ndarray:
    """The uint16 bit pattern -> float32. Exact: bfloat16 is a subset of float32."""
    bits = np.ascontiguousarray(stored, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32)


def load_residual_float32(path, key: str = "all_layer_residual") -> np.ndarray:
    """Load a residual array from an ``.npz`` store and decode it correctly (#438).

    ``ReadoutStore`` decodes on load, but a script that reads a store's arrays straight off
    ``np.load`` bypasses that entirely -- ``np.asarray(uint16_bits, dtype=np.float32)`` casts
    the bfloat16 bit pattern to a float rather than decoding it, silently producing values in
    the thousands. Use this wherever a script needs the array without going through
    ``ReadoutStore``, so every raw reader gets the same conditional-decode ``ReadoutStore``
    itself uses rather than reimplementing (or omitting) the check.
    """
    with np.load(path, allow_pickle=True) as data:
        raw = data[key]
        storage = str(data["residual_storage"].item()) if "residual_storage" in data.files else None
    if storage == STORAGE_KIND:
        return decode_bf16(raw)
    # Same two guards ReadoutStore applies, for the same store. Without them this helper
    # returned 16256.0 for a stored 1.0 on an untagged uint16 file that ReadoutStore.load
    # refuses outright, and nine scripts read through here rather than through the store.
    refuse_untagged_uint16(raw)
    values = np.asarray(raw, dtype=np.float32)
    warn_if_nonfinite(values, context=f"legacy float16 residual store {path}")
    return values


def assert_finite_residuals(array: np.ndarray, *, context: str = "residual") -> None:
    """Fail loudly if any value is non-finite, naming the layers responsible.

    This is the guard that was missing. The float16 cast produced ``inf`` silently, the
    stores were written and committed, and the corruption only surfaced much later as an
    unremarkable-looking AUROC 0.5 at the affected layers. A store that cannot be trusted
    should refuse to be written rather than be discovered months downstream.
    """
    finite = np.isfinite(array)
    if finite.all():
        return

    bad_fraction = float((~finite).mean())
    detail = ""
    if array.ndim >= 2:
        # layer is axis 0 for a single case's (layers, dim) stack
        per_layer = [int(i) for i in range(array.shape[0]) if not np.isfinite(array[i]).all()]
        detail = f" layers with non-finite values: {per_layer}."
    raise ValueError(
        f"{context}: {bad_fraction:.4%} of values are non-finite (inf/nan).{detail} "
        f"This is the #403/#400 failure mode: refusing to write a store that would "
        f"silently degrade any probe fit at those layers to AUROC 0.5."
    )
