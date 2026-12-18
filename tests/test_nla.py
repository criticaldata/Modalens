"""NLA sidecar + activation-parquet contract tests.

The sidecar fixture (`tests/fixtures/nla_meta_gemma3_27b_L41_av.yaml`) is the REAL released
`kitft/nla-gemma3-27b-L41-av/nla_meta.yaml`, vendored verbatim, not synthetic. These tests
pin our parser and parquet writer to the released upstream contract so a schema drift fails
loudly here instead of at inference time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from modalens.nla import NLAMeta, write_activation_parquet

yaml = pytest.importorskip("yaml")  # [nla] extra
FIXTURE = Path(__file__).parent / "fixtures" / "nla_meta_gemma3_27b_L41_av.yaml"


def test_parses_real_released_sidecar():
    meta = NLAMeta.from_yaml(FIXTURE)
    assert meta.kind == "nla_model"
    assert meta.layer == 41           # from top-level extraction_layer_index
    assert meta.d_model == 5376       # top-level d_model
    assert meta.injection_scale == 60000.0  # extraction.injection_scale, resolved
    assert meta.injection_token == "㈜"  # tokens.injection_char (㈜)
    assert "activation vector" in meta.prompt_template.lower()  # prompt_templates.av


def test_sqrt_d_model_scale_resolves(tmp_path):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw["extraction"]["injection_scale"] = "sqrt_d_model"
    p = tmp_path / "sidecar.yaml"
    p.write_text(yaml.safe_dump(raw))
    meta = NLAMeta.from_yaml(p)
    assert meta.injection_scale == pytest.approx(np.sqrt(5376))


def test_fail_closed_on_missing_layer(tmp_path):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw.pop("extraction_layer_index")
    p = tmp_path / "no_layer.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="extraction_layer_index"):
        NLAMeta.from_yaml(p)


def test_fail_closed_on_missing_d_model(tmp_path):
    raw = yaml.safe_load(FIXTURE.read_text())
    raw.pop("d_model")
    p = tmp_path / "no_dmodel.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="d_model"):
        NLAMeta.from_yaml(p)


def test_fail_closed_on_stale_nested_layer_schema(tmp_path):
    # the OLD (wrong) assumption: layer nested under extraction, no extraction_layer_index.
    stale = {
        "kind": "nla_model", "d_model": 5376,
        "extraction": {"layer": 41, "injection_scale": 1.0},
        "tokens": {"injection_char": "x"}, "prompt_templates": {"av": "t"},
    }
    p = tmp_path / "stale.yaml"
    p.write_text(yaml.safe_dump(stale))
    with pytest.raises(ValueError, match="extraction_layer_index"):
        NLAMeta.from_yaml(p)


def test_activation_parquet_is_raw_and_correct_schema(tmp_path):
    pa = pytest.importorskip("pyarrow")  # [models] extra
    import pyarrow.parquet as pq

    meta = NLAMeta.from_yaml(FIXTURE)
    # small toy d_model to keep the test light: override via a resized sidecar copy
    vectors = np.array([[3.0, 4.0], [1.0, 0.0]], dtype="float32")
    small = NLAMeta(layer=meta.layer, d_model=2, injection_scale=meta.injection_scale,
                    injection_token=meta.injection_token, prompt_template=meta.prompt_template,
                    kind=meta.kind)
    out = write_activation_parquet(tmp_path / "act.parquet", vectors, ["a", "b"], small)

    table = pq.read_table(out)
    assert table.column_names == ["case_id", "activation_vector", "layer"]
    col = table.schema.field("activation_vector").type
    assert pa.types.is_fixed_size_list(col) and col.list_size == 2
    assert col.value_type == pa.float32()
    # RAW: vectors must NOT be pre-normalized/scaled (client does that internally)
    back = np.array(table.column("activation_vector").to_pylist(), dtype="float32")
    assert np.allclose(back, vectors)
    assert table.column("layer").to_pylist() == [41, 41]


def test_activation_parquet_rejects_dmodel_mismatch(tmp_path):
    pytest.importorskip("pyarrow")
    meta = NLAMeta(layer=41, d_model=5376, injection_scale=60000.0,
                   injection_token="x", prompt_template="t", kind="nla_model")
    with pytest.raises(ValueError, match="d_model mismatch"):
        write_activation_parquet(tmp_path / "bad.parquet",
                                 np.zeros((2, 3), dtype="float32"), ["a", "b"], meta)
