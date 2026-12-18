"""Residual storage must not overflow (#403, MIMIC instance of #400).

The decoder runs in bfloat16, whose exponent range matches float32. Storing the residual
stream as float16 narrows that range to a 65504 ceiling, and late-layer residual outliers
exceed it: measured on the committed MIMIC stores, the 27B carries non-finite values at
layers 50-60 and the 4B at layers 28-32 on 67% of cases. An ``inf`` standardizes to ``nan``
and silently degrades a probe fit at that layer to AUROC 0.5, with no error raised anywhere.

These tests pin the storage contract, not any particular experiment's numbers.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest


def test_float16_storage_would_overflow_late_layer_magnitudes():
    """The bug, stated as a test: real late-layer magnitudes do not survive float16.

    This is not testing our code, it is pinning WHY the storage dtype had to change, so the
    next person to propose "just use float16, it is half the disk" sees the counterexample.
    """
    # 65280 is the largest finite magnitude actually observed in the committed 27B store,
    # sitting just under the float16 ceiling; values above it are what became inf.
    observed_max = np.float32(65280.0)
    assert np.isfinite(np.float16(observed_max))

    # anything past the ceiling is lost outright, which is the failure that reached the stores
    beyond = np.float32(70000.0)
    assert not np.isfinite(np.float16(beyond)), "float16 should overflow here, that is the bug"


def test_bf16_round_trip_survives_what_float16_loses():
    """The magnitudes that became inf in the committed stores must round-trip finite."""
    from modalens.residual_dtype import decode_bf16, encode_bf16

    values = np.array([65280.0, 70000.0, 1e30, -1e30, 1e38], dtype=np.float32)
    out = decode_bf16(encode_bf16(values))
    assert np.isfinite(out).all(), "bfloat16 must not overflow where float16 did"
    # within bfloat16's 8 mantissa bits, so ~1% relative, not exact
    assert np.allclose(out, values, rtol=0.01)


def test_bf16_preserves_zero_and_sign():
    from modalens.residual_dtype import decode_bf16, encode_bf16

    values = np.array([0.0, -0.0, 1.0, -1.0, -2.5], dtype=np.float32)
    out = decode_bf16(encode_bf16(values))
    assert np.array_equal(out, values), "these are exactly representable in bfloat16"


def test_bf16_keeps_nan_as_nan():
    """Rounding must not carry a NaN pattern into the exponent and produce an infinity,
    which would turn a missing value into a very large real one."""
    from modalens.residual_dtype import decode_bf16, encode_bf16

    out = decode_bf16(encode_bf16(np.array([np.nan, np.inf, -np.inf], dtype=np.float32)))
    assert np.isnan(out[0])
    assert out[1] == np.inf and out[2] == -np.inf


def test_bf16_storage_is_two_bytes_per_value():
    """The whole reason bfloat16 was chosen over float32: the stores must not grow."""
    from modalens.residual_dtype import encode_bf16

    encoded = encode_bf16(np.zeros((10, 64), dtype=np.float32))
    assert encoded.dtype == np.uint16
    assert encoded.nbytes == 10 * 64 * 2


def test_bf16_codec_matches_torch_native_bfloat16():
    """Cross-validate the hand-rolled codec against torch's own bfloat16.

    The codec exists only because numpy has no bfloat16 and ``ml_dtypes`` is not installed
    here, so it is hand-written bit manipulation on the critical path of every residual ever
    stored. Checking it against an independent implementation is what turns "the round-trip
    looks right" into "the round-trip is right", and it is the difference between catching a
    rounding error now and finding it in a probe six weeks from now.

    Skipped where torch is absent, per this project's run-anywhere testing policy.
    """
    torch = pytest.importorskip("torch")
    from modalens.residual_dtype import decode_bf16, encode_bf16

    rng = np.random.default_rng(0)
    values = np.concatenate([
        rng.normal(0, 1e4, 20000).astype(np.float32),   # late-layer magnitudes
        rng.normal(0, 1, 20000).astype(np.float32),     # ordinary activations
        # the boundaries: signed zero, unit, the observed max, past the f16 ceiling,
        # denormal-ish, and just under bfloat16's own ceiling
        np.array([0.0, -0.0, 1.0, -1.0, 65280.0, 70000.0, 1e-30, -1e-30, 3.3e38],
                 dtype=np.float32),
    ])

    mine = decode_bf16(encode_bf16(values))
    truth = torch.from_numpy(values).to(torch.bfloat16).to(torch.float32).numpy()

    assert np.array_equal(mine, truth), "codec must be bit-identical to torch bfloat16"
    assert np.isfinite(mine).all()


def test_every_residual_accessor_decodes_rather_than_returning_the_bit_pattern(tmp_path):
    """The reader half of the #403 fix, now exercised through the real load path (#433).

    The write side stored bfloat16 as uint16, but ``read_layer_residual`` and
    ``commitment_layer_residual`` sliced ``all_layer_residual`` directly, so on a fixed store
    they returned the raw bit pattern: integers in the thousands where residual values were
    expected. Late-layer magnitudes are ~1e3 and bit patterns ~1.6e4, so the bug does not
    announce itself by producing obvious nonsense.

    Since #433 the decode happens once at load rather than per accessor, so this constructs
    the store the way real code gets one, through save and load, instead of hand-building a
    store whose in-memory array is still encoded. That state no longer exists: in memory the
    residual is always float32.
    """
    import numpy as np

    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import STORAGE_KIND, decode_bf16, encode_bf16

    n_cases, n_layers, d_model = 4, 6, 8
    rng = np.random.default_rng(0)
    true_values = (rng.standard_normal((n_cases, n_layers, d_model)) * 500.0).astype(np.float32)
    expected = decode_bf16(encode_bf16(true_values))

    path = tmp_path / "bf16_store.npz"
    ReadoutStore(
        case_ids=[f"c{i}" for i in range(n_cases)],
        concordant=np.zeros((n_cases, n_layers, 2), dtype=np.float32),
        discordant=np.zeros((n_cases, n_layers, 2), dtype=np.float32),
        all_layer_residual=expected,
        read_layer=3,
        residual_storage=STORAGE_KIND,
    ).save(path)
    store = ReadoutStore.load(path)

    np.testing.assert_allclose(store.read_layer_residual, expected[:, 3, :])
    assert store.read_layer_residual.dtype == np.float32

    layers = np.array([0, 2, 4, 5])
    np.testing.assert_allclose(store.commitment_layer_residual(layers),
                               expected[np.arange(n_cases), layers, :])

    # and the whole-array accessor agrees with the per-layer ones
    np.testing.assert_allclose(store.residuals_as_float32()[:, 3, :], store.read_layer_residual)


def test_legacy_float16_stores_still_read_as_plain_floats():
    """The decode must be conditional on residual_storage, not applied unconditionally."""
    import numpy as np

    from modalens.cache import ReadoutStore

    values = np.array([[[1.5, -2.5]], [[3.0, 4.0]]], dtype=np.float16)
    store = ReadoutStore(
        case_ids=["a", "b"],
        concordant=np.zeros((2, 1, 2), dtype=np.float32),
        discordant=np.zeros((2, 1, 2), dtype=np.float32),
        all_layer_residual=values,
        read_layer=0,
    )
    np.testing.assert_allclose(store.read_layer_residual,
                               np.array([[1.5, -2.5], [3.0, 4.0]], dtype=np.float32))


def test_load_decodes_so_a_direct_attribute_read_is_safe(tmp_path):
    """#433: 29 call sites read all_layer_residual directly. They must all be safe.

    #403 fixed the two named accessors, but direct attribute reads bypassed them. Decoding at
    load makes every consumer correct without touching any of them.
    """
    import numpy as np

    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import STORAGE_KIND, decode_bf16, encode_bf16

    n, layers, d = 3, 5, 8
    rng = np.random.default_rng(0)
    true_values = (rng.standard_normal((n, layers, d)) * 800.0).astype(np.float32)
    path = tmp_path / "store.npz"
    ReadoutStore(
        case_ids=[f"c{i}" for i in range(n)],
        concordant=np.zeros((n, layers, 2), dtype=np.float32),
        discordant=np.zeros((n, layers, 2), dtype=np.float32),
        all_layer_residual=decode_bf16(encode_bf16(true_values)),
        read_layer=2,
        residual_storage=STORAGE_KIND,
    ).save(path)

    loaded = ReadoutStore.load(path)
    expected = decode_bf16(encode_bf16(true_values))
    # the direct read, the one 29 call sites do
    assert loaded.all_layer_residual.dtype == np.float32
    np.testing.assert_allclose(loaded.all_layer_residual, expected)
    # and the accessors agree with it
    np.testing.assert_allclose(loaded.residuals_as_float32(), expected)
    np.testing.assert_allclose(loaded.read_layer_residual, expected[:, 2, :])


def test_the_on_disk_format_is_unchanged_by_the_decode(tmp_path):
    """save must re-encode, or #433 would silently double every store on disk."""
    import numpy as np

    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import STORAGE_KIND, decode_bf16, encode_bf16

    values = decode_bf16(encode_bf16(
        (np.random.default_rng(1).standard_normal((2, 3, 4)) * 500).astype(np.float32)))
    kw = {
        "case_ids": ["a", "b"],
        "concordant": np.zeros((2, 3, 2), dtype=np.float32),
        "discordant": np.zeros((2, 3, 2), dtype=np.float32),
        "all_layer_residual": values,
        "read_layer": 1,
        "residual_storage": STORAGE_KIND,
    }
    p1 = tmp_path / "a.npz"
    ReadoutStore(**kw).save(p1)
    assert np.load(p1)["all_layer_residual"].dtype == np.uint16, "must stay 2 bytes on disk"

    # load -> save -> load is lossless
    p2 = tmp_path / "b.npz"
    ReadoutStore.load(p1).save(p2)
    np.testing.assert_array_equal(np.load(p1)["all_layer_residual"],
                                  np.load(p2)["all_layer_residual"])


def test_a_legacy_float16_store_is_untouched_by_the_decode(tmp_path):
    import numpy as np

    from modalens.cache import ReadoutStore

    values = np.array([[[1.5, -2.5]], [[3.0, 4.0]]], dtype=np.float16)
    path = tmp_path / "legacy.npz"
    ReadoutStore(case_ids=["a", "b"],
                 concordant=np.zeros((2, 1, 2), dtype=np.float32),
                 discordant=np.zeros((2, 1, 2), dtype=np.float32),
                 all_layer_residual=values, read_layer=0).save(path)
    loaded = ReadoutStore.load(path)
    np.testing.assert_allclose(loaded.all_layer_residual,
                               np.array([[[1.5, -2.5]], [[3.0, 4.0]]], dtype=np.float32))


def test_load_residual_float32_decodes_a_bf16_store_from_a_raw_npz(tmp_path):
    """Regression for #438: 9 scripts read a store's array straight off ``np.load`` and
    never construct a ``ReadoutStore``, so the decode-on-load fix never reached them. This is
    the shared helper that closes that gap without requiring a full ``ReadoutStore``."""
    import numpy as np

    from modalens.residual_dtype import STORAGE_KIND, encode_bf16, load_residual_float32

    true_values = np.array([[[125.73, -132.10, 640.42]]], dtype=np.float32)
    path = tmp_path / "bf16_raw.npz"
    np.savez(path, all_layer_residual=encode_bf16(true_values),
             residual_storage=np.array(STORAGE_KIND), case_ids=np.array(["c0"], dtype=object))

    loaded = load_residual_float32(path)
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, true_values, atol=0.5)  # bf16 round-trip precision
    # the exact failure this closes: casting the bit pattern instead of decoding it
    naive = np.asarray(np.load(path)["all_layer_residual"], dtype=np.float32)
    assert not np.allclose(naive, true_values), "fixture must reproduce the garbage read"


def test_load_residual_float32_reads_a_legacy_store_as_plain_floats(tmp_path):
    """An untagged (legacy float16) store must NOT be run through decode_bf16."""
    import numpy as np

    from modalens.residual_dtype import load_residual_float32

    values = np.array([[[1.5, -2.5]], [[3.0, 4.0]]], dtype=np.float16)
    path = tmp_path / "legacy_raw.npz"
    np.savez(path, all_layer_residual=values, case_ids=np.array(["a", "b"], dtype=object))

    loaded = load_residual_float32(path)
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, values.astype(np.float32))


def test_bf16_has_its_own_ceiling_and_refuses_rather_than_silently_overflowing():
    """bfloat16's largest finite value is ~3.3895e38, just under float32's 3.4028e38.

    An earlier version of this test asserted only that a value in that sliver comes back
    non-finite, and called that "correct IEEE behaviour rather than a codec bug". That was
    the wrong bar. ``assert_finite_residuals`` runs on the INPUT, which is finite, so
    nothing anywhere caught the overflow: a finite float32 went in and an ``inf`` was
    written to the store. That is precisely the float16 failure this whole module exists to
    prevent, reintroduced one step later in the pipeline.

    The contract is now that the codec refuses. Residual magnitudes observed on real MIMIC
    data peak around 65280, some 33 orders of magnitude below this ceiling, so no real store
    is affected; the point is that if one ever is, it fails loudly instead of being
    discovered months downstream as an unremarkable AUROC 0.5.

    Found by @maximinl in review on #413.
    """
    from modalens.residual_dtype import decode_bf16, encode_bf16

    assert np.isfinite(decode_bf16(encode_bf16(np.array([3.3e38], dtype=np.float32)))[0])

    with pytest.raises(ValueError, match="overflow to infinity in bfloat16"):
        encode_bf16(np.array([3.4e38], dtype=np.float32))
    with pytest.raises(ValueError, match="overflow to infinity in bfloat16"):
        encode_bf16(np.array([np.finfo(np.float32).max], dtype=np.float32))


def test_an_infinite_input_is_not_treated_as_an_encoding_overflow():
    """The guard must fire on values the CODEC breaks, not on values that arrived broken.

    An input that is already inf is a caller problem for ``assert_finite_residuals`` to
    report, with its layer detail. If ``encode_bf16`` also raised on it, the caller would
    get the less informative of the two messages, and a legitimate round-trip of an already
    non-finite array (a legacy store being re-encoded for inspection) would become
    impossible.
    """
    from modalens.residual_dtype import decode_bf16, encode_bf16

    for value in (np.inf, -np.inf):
        out = decode_bf16(encode_bf16(np.array([value], dtype=np.float32)))
        assert out[0] == value


def test_real_residual_magnitudes_are_nowhere_near_the_refusal_boundary():
    """The guard must not fire on anything this project actually stores."""
    from modalens.residual_dtype import decode_bf16, encode_bf16

    observed = np.array([[0.0, 1.5, -2.25, 65280.0, -65280.0, 1e30, -3.3e38]],
                        dtype=np.float32)
    out = decode_bf16(encode_bf16(observed))
    assert np.isfinite(out).all()


def test_an_untagged_uint16_store_refuses_rather_than_returning_bit_patterns(tmp_path):
    """The gap the tagging fix left open, found by @maximinl in review on #413.

    Tagging the ProbMed store fixed the store that was known to be wrong. It did not change
    what happens to a uint16 store whose tag is missing for any other reason: the decode
    branch is skipped and the array is handed back as raw bit patterns. 1.0 reads back as
    16256.0, which is a plausible late-layer magnitude, so nothing downstream notices and a
    probe reports a meaningless number rather than failing.

    The refusal lives at ``_decode_on_load``, not on the accessors, per @duckyquang's review
    on this PR: since #433 that is the single decode point, so it also covers the 29 call
    sites that read ``all_layer_residual`` directly. Guarding the accessors alone would have
    left exactly the gap #433 closed for decoding still open for refusing.
    """
    import numpy as np

    from modalens.cache import ReadoutStore

    path = tmp_path / "untagged.npz"
    np.savez(
        path,
        case_ids=np.array(["a", "b"]),
        concordant=np.zeros((2, 1, 2), dtype=np.float32),
        discordant=np.zeros((2, 1, 2), dtype=np.float32),
        # a bfloat16 bit pattern, with no residual_storage tag beside it
        all_layer_residual=np.array([[[16256, 49024]], [[16384, 16448]]], dtype=np.uint16),
        read_layer=np.array(0),
    )
    with pytest.raises(ValueError, match="no residual_storage tag"):
        ReadoutStore.load(path)


def test_the_refusal_does_not_fire_on_a_correctly_tagged_store(tmp_path):
    """Narrow by construction: a tagged bf16 store decodes, it does not raise."""
    import numpy as np

    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import STORAGE_KIND, decode_bf16, encode_bf16

    values = np.array([[[1.0, -2.5, 0.25]]], dtype=np.float32)
    path = tmp_path / "tagged.npz"
    ReadoutStore(case_ids=["a"],
                 concordant=np.zeros((1, 1, 2), dtype=np.float32),
                 discordant=np.zeros((1, 1, 2), dtype=np.float32),
                 all_layer_residual=decode_bf16(encode_bf16(values)),
                 read_layer=0,
                 residual_storage=STORAGE_KIND).save(path)
    loaded = ReadoutStore.load(path)
    np.testing.assert_allclose(loaded.all_layer_residual, decode_bf16(encode_bf16(values)))


def test_a_legacy_float16_store_still_loads_after_the_refusal(tmp_path):
    """The refusal must not catch float16, which is a real legacy encoding (#403), not a
    bit pattern. Reading it as plain floats is correct and must keep working."""
    import numpy as np

    from modalens.cache import ReadoutStore

    path = tmp_path / "legacy16.npz"
    ReadoutStore(case_ids=["a"],
                 concordant=np.zeros((1, 1, 2), dtype=np.float32),
                 discordant=np.zeros((1, 1, 2), dtype=np.float32),
                 all_layer_residual=np.array([[[1.5, -2.5]]], dtype=np.float16),
                 read_layer=0).save(path)
    loaded = ReadoutStore.load(path)
    np.testing.assert_allclose(loaded.all_layer_residual,
                               np.array([[[1.5, -2.5]]], dtype=np.float32))


def _write_store(path, residual, **extra):
    """A minimal store on disk, so both decode paths can be pointed at the same file."""
    np.savez(path, all_layer_residual=residual, case_ids=np.array(["c0"]),
             concordant=np.zeros((1, 1, 2), dtype=np.float32),
             discordant=np.zeros((1, 1, 2), dtype=np.float32), **extra)


def test_both_decode_paths_refuse_the_same_untagged_uint16_store(tmp_path):
    """The two paths disagreed, and that is worse than either being wrong alone (#413).

    `ReadoutStore.load` refused an untagged uint16 store while `load_residual_float32`
    returned 16256.0 for a stored 1.0 from the same file, and nine scripts read through the
    helper rather than the store. The guard now has one home, so they cannot drift again.
    """
    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import encode_bf16, load_residual_float32

    path = tmp_path / "untagged.npz"
    _write_store(path, encode_bf16(np.array([[[1.0, -2.5, 100.0]]], dtype=np.float32)))

    with pytest.raises(ValueError, match="no residual_storage tag"):
        load_residual_float32(path)
    with pytest.raises(ValueError, match="no residual_storage tag"):
        ReadoutStore.load(path)


def test_both_decode_paths_warn_on_a_legacy_float16_store_holding_inf(tmp_path):
    """A legacy store stays readable, since some are still the published number, but a probe
    fit on an `inf` layer silently collapses to AUROC 0.5, so it must not be read quietly.

    The warning was on `residuals_as_float32`, which is one caller of about thirty; it is now
    at the decode point, which is why this asserts on `load` rather than on the accessor.
    """
    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import load_residual_float32

    path = tmp_path / "legacy.npz"
    _write_store(path, np.array([[[1.0, np.inf, 3.0]]], dtype=np.float16))

    with pytest.warns(RuntimeWarning, match="non-finite values at layers"):
        load_residual_float32(path)
    with pytest.warns(RuntimeWarning, match="non-finite values at layers"):
        ReadoutStore.load(path)


def test_a_tagged_store_round_trips_without_warning_or_refusal(tmp_path):
    """The guards must not fire on the format every lane is migrating to."""
    from modalens.cache import ReadoutStore
    from modalens.residual_dtype import STORAGE_KIND, encode_bf16, load_residual_float32

    values = np.array([[[1.0, -2.5, 100.0]]], dtype=np.float32)
    path = tmp_path / "tagged.npz"
    _write_store(path, encode_bf16(values), residual_storage=np.array(STORAGE_KIND))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(load_residual_float32(path), values, rtol=0, atol=0.5)
        store = ReadoutStore.load(path)
    assert store.all_layer_residual.dtype == np.float32
