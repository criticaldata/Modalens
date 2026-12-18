"""Import smoke test: the numpy-only core must import without the model extras."""

from __future__ import annotations

import pytest


def test_core_modules_import():
    import modalens
    import modalens.cli
    import modalens.data
    import modalens.eval
    import modalens.pairing
    import modalens.probe
    import modalens.steer
    import modalens.trajectory

    assert modalens.__version__


def test_cli_parser_builds():
    from modalens.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["nla-models"])
    assert args.cmd == "nla-models"


def test_cli_cache_parser_pins_model_revision():
    from modalens.cli import build_parser
    from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION

    args = build_parser().parse_args(
        ["cache", "--dataset", "vqa-rad", "--pairs", "pairs.json", "--out", "store.npz"]
    )
    assert args.model == DEFAULT_MODEL
    assert args.revision == DEFAULT_REVISION
    assert args.read_layer == 41
    assert args.answers is None
    assert args.lens is None

    overridden = build_parser().parse_args(
        [
            "cache",
            "--dataset",
            "vqa-rad",
            "--pairs",
            "pairs.json",
            "--out",
            "store.npz",
            "--answers",
            "yes",
            "no",
            "--lens",
            "/tmp/lens",
        ]
    )
    assert overridden.answers == ["yes", "no"]
    assert overridden.lens == "/tmp/lens"


def test_cli_datasets_command_lists_every_registered_dataset(capsys):
    from modalens.cli import main
    from modalens.datasets import REGISTRY

    assert main(["datasets"]) == 0
    out = capsys.readouterr().out
    for name in REGISTRY:
        assert name in out  # each dataset is listed
    assert "smoke_env=MODALENS_" in out  # env var hint is shown


def test_cli_ingest_unknown_dataset_errors():
    import pytest

    from modalens.cli import main

    with pytest.raises(KeyError, match="unknown dataset"):
        main(["ingest", "--dataset", "nope", "--raw", "/x", "--out", "/y.csv"])


def test_cli_ingest_dispatches_to_adapter(tmp_path):
    """ingest routes to the named adapter; unimplemented adapters raise a clear TODO."""
    import pytest

    from modalens.cli import main

    # Paths must be pytest-scoped, not hardcoded /tmp: ORCD is a shared multi-user node, and
    # the probmed case below asserts on a MISSING raw path. A literal /tmp/x left behind by
    # any other user on the machine makes it exist, and the adapter then fails parsing it as
    # JSON instead of raising FileNotFoundError. Observed for real on 2026-08-01.
    raw = tmp_path / "x"
    out = tmp_path / "y.csv"

    # a still-stubbed adapter must surface its TODO (proves dispatch wiring + points the owner
    # at what to implement); medsyn is unimplemented so it still raises NotImplementedError.
    with pytest.raises(NotImplementedError):
        main(["ingest", "--dataset", "medsyn", "--raw", str(raw), "--out", str(out)])

    # probmed is implemented (DA-03), so dispatch reaches the real adapter, which fails on a
    # missing raw file rather than NotImplementedError.
    with pytest.raises(FileNotFoundError):
        main(["ingest", "--dataset", "probmed", "--raw", str(raw), "--out", str(out)])


def test_model_extra_imports():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tuned_lens")

    from transformers import AutoModelForImageTextToText

    import modalens.lens

    assert AutoModelForImageTextToText is not None
    assert modalens.lens is not None