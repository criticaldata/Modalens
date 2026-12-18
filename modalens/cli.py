"""MODALENS command-line entry point.

Subcommands that need no model run locally on real manifests/arrays:
    datasets          list the registered datasets, owners, and smoke env vars
    ingest            run a dataset adapter (raw -> shared Case manifest.csv)
    pair              build concordant/discordant pairs from a real case manifest
    cache             run MedGemma and cache readouts/residuals (logit or tuned lens; GPU)
    resample          repeated-sampling decoding driver for the noise-floor correction (GPU)
    commitment-test   one-sided Mann-Whitney test of earlier commitment (EV-01)
    abstention        AURC / risk-coverage for the grounded-abstention trigger (EV-02)
    nla-models        print the released NLA checkpoints and their fixed read layers
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np


def _smoke_env_var(name: str) -> str:
    """The env var the per-dataset smoke reads (mirror of tests/test_dataset_smoke._env_for)."""
    return "MODALENS_" + name.upper().replace("-", "_") + "_MANIFEST"


def _cmd_datasets(_args) -> int:
    from .datasets import REGISTRY

    for name in sorted(REGISTRY):
        spec = REGISTRY[name].SPEC
        answers = "free-text" if spec.answer_space is None else "|".join(spec.answer_space)
        print(f"{name:12} owner=@{spec.owner:16} answers={answers}")
        print(f"{'':12} smoke_env={_smoke_env_var(name)}")
        print(f"{'':12} raw={spec.raw_hint}")
    return 0


def _cmd_ingest(args) -> int:
    from .datasets import get

    module = get(args.dataset)  # KeyError (clear message) on an unknown dataset
    out = module.build_manifest(args.raw, args.out, limit=args.limit)
    print(f"wrote manifest -> {out}")
    return 0


def _cmd_pair(args) -> int:
    from .data import load_cases
    from .pairing import build_pairs

    cases = load_cases(args.manifest)
    pairs, report = build_pairs(cases, seed=args.seed,
                                allow_random_fallback=not args.no_random_fallback)
    with open(args.out, "w") as f:
        json.dump([asdict(p) for p in pairs], f, indent=2)
    print(report.summary())
    print(f"wrote {len(pairs)} pairs -> {args.out}")
    return 0


def _cmd_cache(args) -> int:
    from .cache import cache_readouts
    from .datasets import get
    from .render import MedGemmaLogitLens, MedGemmaTunedLens
    from .schema import Pair

    spec = get(args.dataset).SPEC
    answer_labels = args.answers or spec.answer_space
    if not answer_labels:
        raise ValueError(
            f"dataset {args.dataset!r} has no closed answer space; "
            "pass --answers or set SPEC.answer_space before running the cache command"
        )
    with open(args.pairs) as handle:
        records = json.load(handle)
    pairs = [Pair(**record) for record in records]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >=1")
        pairs = pairs[: args.limit]
    if not pairs:
        raise ValueError("pairs file contains no cases to cache")

    if args.lens:
        renderer = MedGemmaTunedLens.load(
            answer_labels,
            lens_resource=args.lens,
            model_name=args.model,
            revision=args.revision,
            device_map=args.device_map,
            # default to the convention this dataset's published numbers were produced under
            # (DatasetSpec, #391); an explicit --modality-order still wins
            modality_order=args.modality_order or spec.modality_order,
            preprocessing=args.preprocessing,
            system_prompt=spec.system_prompt,
            drop_report=args.drop_report,
        )
    else:
        renderer = MedGemmaLogitLens.load(
            answer_labels,
            model_name=args.model,
            revision=args.revision,
            device_map=args.device_map,
            # default to the convention this dataset's published numbers were produced under
            # (DatasetSpec, #391); an explicit --modality-order still wins
            modality_order=args.modality_order or spec.modality_order,
            preprocessing=args.preprocessing,
            system_prompt=spec.system_prompt,
            drop_report=args.drop_report,
        )
    renderer.validate_pair_inputs(pairs[0])
    store = cache_readouts(
        pairs,
        renderer,
        read_layer=args.read_layer,
        keep_residuals=not args.no_residuals,
        answer_labels=renderer.answer_labels,
        readout_method=renderer.readout_method,
        model_name=renderer.model_name,
        model_revision=renderer.model_revision,
        prompt_version=renderer.prompt_version,
        render_config=(f"modality_order={renderer.modality_order};"
                       f"preprocessing={renderer.preprocessing};"
                       f"system_prompt={'yes' if renderer.system_prompt else 'no'};"
                       f"report={'dropped' if renderer.drop_report else 'present'}"),
    )
    out = store.save(args.out)
    print(
        f"wrote {len(store.case_ids)} {renderer.readout_method} cases "
        f"with shape {store.concordant.shape} -> {out}"
    )
    return 0


def _cmd_resample(args) -> int:
    from .datasets import get
    from .decode import generate_answer
    from .render import MedGemmaLogitLens
    from .schema import Condition, Pair

    spec = get(args.dataset).SPEC
    answer_labels = args.answers or spec.answer_space
    if not answer_labels:
        raise ValueError(
            f"dataset {args.dataset!r} has no closed answer space; "
            "pass --answers or set SPEC.answer_space before running the resample command"
        )
    with open(args.pairs) as handle:
        records = json.load(handle)
    pairs = [Pair(**record) for record in records]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >=1")
        pairs = pairs[: args.limit]
    if not pairs:
        raise ValueError("pairs file contains no cases to resample")

    renderer = MedGemmaLogitLens.load(
        answer_labels,
        model_name=args.model,
        revision=args.revision,
        device_map=args.device_map,
    )
    conditions = [Condition[c.upper()] for c in args.conditions]
    records_out = []
    for pair in pairs:
        for condition in conditions:
            for temperature in args.temperatures:
                answers = [
                    generate_answer(renderer, pair, condition, temperature)
                    for _ in range(args.n_samples)
                ]
                records_out.append(
                    {
                        "case_id": pair.case_id,
                        "condition": condition.name,
                        "temperature": temperature,
                        "answers": answers,
                    }
                )
    with open(args.out, "w") as handle:
        json.dump(records_out, handle, indent=2)
    print(f"wrote {len(records_out)} case/condition/temperature samples -> {args.out}")
    return 0


def _cmd_commitment_test(args) -> int:
    from .eval import earlier_commitment_test

    ignoring = np.load(args.ignoring)
    grounded = np.load(args.grounded)
    res = earlier_commitment_test(ignoring, grounded)
    print(f"U={res.u:.1f} z={res.z:.3f} p(image-ignoring commit earlier)={res.p_less:.4g}")
    return 0


def _cmd_abstention(args) -> int:
    from .eval import risk_coverage_curve

    confidence = np.load(args.confidence)
    correct = np.load(args.correct).astype(bool)
    rc = risk_coverage_curve(confidence, correct)
    print(f"AURC={rc.aurc:.4f} (lower is better) over n={correct.size}")
    return 0


def _cmd_nla_models(_args) -> int:
    from .nla import NLA_MODELS

    for name, m in NLA_MODELS.items():
        print(f"{name}: read layer L{m['layer']}/{m['n_layers']} d_model={m['d_model']} "
              f"AV={m['av_checkpoint']}")
    return 0


def _cmd_run(args) -> int:
    from .runner import load_config, run_pipeline

    config = load_config(args.config)
    results = run_pipeline(config, resume=not args.no_resume)
    print(json.dumps(results, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .render import DEFAULT_MODEL, DEFAULT_REVISION

    p = argparse.ArgumentParser(prog="modalens", description="modality-grounding lens for medical VLMs")
    sub = p.add_subparsers(dest="cmd", required=True)

    sd = sub.add_parser("datasets", help="list registered datasets, owners, and smoke env vars")
    sd.set_defaults(func=_cmd_datasets)

    si = sub.add_parser("ingest", help="run a dataset adapter: raw -> shared Case manifest.csv")
    si.add_argument("--dataset", required=True, help="registered dataset name (see `modalens datasets`)")
    si.add_argument("--raw", required=True, help="path/root of the raw dataset")
    si.add_argument("--out", required=True, help="output manifest .csv")
    si.add_argument("--limit", type=int, default=None, help="cap rows (e.g. 1 for the smoke run)")
    si.set_defaults(func=_cmd_ingest)

    sp = sub.add_parser("pair", help="build concordant/discordant pairs from a manifest")
    sp.add_argument("--manifest", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--no-random-fallback", action="store_true")
    sp.set_defaults(func=_cmd_pair)

    sr = sub.add_parser("cache", help="run MedGemma and cache readouts (GPU)")
    sr.add_argument("--dataset", required=True, help="dataset supplying the closed answer space")
    sr.add_argument("--pairs", required=True, help="pair JSON produced by `modalens pair`")
    sr.add_argument("--out", required=True, help="output ReadoutStore .npz")
    sr.add_argument("--limit", type=int, default=None, help="cap cases; use 1 for GPU smoke")
    sr.add_argument("--model", default=DEFAULT_MODEL)
    sr.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="pinned Hugging Face model revision",
    )
    sr.add_argument(
        "--lens",
        default=None,
        help="path to a trained tuned-lens checkpoint (GL-03); omit for logit-lens baseline",
    )
    sr.add_argument("--device-map", default="auto")
    sr.add_argument("--read-layer", type=int, default=41)
    sr.add_argument(
        "--answers",
        nargs="+",
        default=None,
        help="closed answer labels; overrides the dataset SPEC (e.g. --answers yes no)",
    )
    sr.add_argument("--no-residuals", action="store_true")
    sr.add_argument(
        "--modality-order",
        choices=["image_first", "text_first"],
        default=None,
        help="render order of the image/text blocks (EXP-M43 #98); default matches existing behavior",
    )
    sr.add_argument(
        "--preprocessing",
        choices=["native", "downsample_2x", "downsample_4x"],
        default="native",
        help="reduce visual detail reaching the model before caching (EXP-M45 #100)",
    )
    sr.add_argument(
        "--drop-report",
        action="store_true",
        help="render 'Question: {question}' with the image and no report, the image_only "
             "prompt of scripts/run_modality_ablation.py, for the report-absent side of the "
             "all-14-findings factorial; needs pairs with an explicit question",
    )
    sr.set_defaults(func=_cmd_cache)

    srs = sub.add_parser("resample", help="repeated-sampling decoding driver (EXP-M48 #103, GPU)")
    srs.add_argument("--dataset", required=True, help="dataset supplying the closed answer space")
    srs.add_argument("--pairs", required=True, help="pair JSON produced by `modalens pair`")
    srs.add_argument("--out", required=True, help="output JSON of per-case sampled answers")
    srs.add_argument("--limit", type=int, default=None, help="cap cases; use 1 for GPU smoke")
    srs.add_argument("--model", default=DEFAULT_MODEL)
    srs.add_argument("--revision", default=DEFAULT_REVISION, help="pinned Hugging Face model revision")
    srs.add_argument("--device-map", default="auto")
    srs.add_argument(
        "--answers",
        nargs="+",
        default=None,
        help="closed answer labels; overrides the dataset SPEC (e.g. --answers yes no)",
    )
    srs.add_argument(
        "--conditions",
        nargs="+",
        default=["concordant"],
        help="Condition names to sample (e.g. concordant discordant blank_image)",
    )
    srs.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.0, 0.7, 1.0],
        help="0.0 = greedy; any positive value samples",
    )
    srs.add_argument("--n-samples", type=int, default=5, help="repeated generations per case/condition/temperature")
    srs.set_defaults(func=_cmd_resample)

    sc = sub.add_parser("commitment-test", help="test that image-ignoring cases commit earlier")
    sc.add_argument("--ignoring", required=True, help=".npy of commitment layers (image-ignoring)")
    sc.add_argument("--grounded", required=True, help=".npy of commitment layers (grounded)")
    sc.set_defaults(func=_cmd_commitment_test)

    sa = sub.add_parser("abstention", help="AURC for the grounded-abstention trigger")
    sa.add_argument("--confidence", required=True, help=".npy, higher = keep")
    sa.add_argument("--correct", required=True, help=".npy bool of answer correctness")
    sa.set_defaults(func=_cmd_abstention)

    sn = sub.add_parser("nla-models", help="list released NLA checkpoints and read layers")
    sn.set_defaults(func=_cmd_nla_models)

    srun = sub.add_parser(
        "run", help="run pair -> cache -> probe -> eval from one YAML config (IN-03 #54)"
    )
    srun.add_argument("--config", required=True, help="YAML pipeline config")
    srun.add_argument("--no-resume", action="store_true",
                       help="rerun every stage even if its output+flag already exist")
    srun.set_defaults(func=_cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
