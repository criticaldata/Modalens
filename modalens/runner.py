"""IN-03 #54: one command per stage (pair -> cache -> probe -> eval), driven by a YAML
config, with seeds and resume, so a full run reproduces end-to-end from one command on a
small real subset (this issue's own DoD), rather than a chain of ad-hoc scripts.

SCOPE. ``ingest`` is a prerequisite (the per-dataset adapter that produces the shared
``Case`` manifest, CONTRIBUTING.md Sec.6) and stays its own separate ``modalens ingest``
call, not a stage here. ``verbalize``/``steer`` are NOT wired into this runner: they depend
on infra this project has not stood up yet (an NLA inference server, NL-01 #24/RE-02 #2; a
single canonical steering config, IV block) that are tracked as their own separate, still-
open issues -- wiring them in here would either silently no-op or duplicate that open work
under a different name, so this runner covers exactly the stage chain with a real, working
single-call equivalent today: pair -> cache -> probe -> eval (CONTRIBUTING.md Sec.6's own
"does the repo support an end-to-end run today" answer is "baseline only", this runner
orchestrates that baseline).

RESUME. Each stage checks BOTH its own output artifact AND a ``.done`` flag before
skipping; either missing means the stage reruns from scratch, so an interrupted stage
(killed mid-write) can never leave a half-written artifact that a later resume trusts as
complete.

PATIENT GROUPING. The generic ``probe`` stage here treats every PAIR as its own "patient"
(no dataset-specific patient_id is threaded through the shared ``Pair`` schema), which is
NOT the leakage-safe patient-grouped split MIMIC-CXR's own dedicated analysis scripts use
(those key off the real ``subject_id`` in the image path). This runner is a
dataset-agnostic smoke/reproducibility harness, not a replacement for a project's own
scientific analysis scripts; treat its probe AUROC as a plumbing check, not a reportable
number.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


def load_config(path: str | Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def _stage_flag(work_dir: Path, stage: str) -> Path:
    return work_dir / "flags" / f"{stage}.done"


def _stage_ready(work_dir: Path, stage: str, artifact: Path) -> bool:
    return _stage_flag(work_dir, stage).exists() and artifact.exists()


def _mark_done(work_dir: Path, stage: str) -> None:
    flag = _stage_flag(work_dir, stage)
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.touch()


def run_pair_stage(config: dict, work_dir: Path, resume: bool) -> dict[str, Any]:
    from .data import load_cases
    from .pairing import build_pairs

    cfg = config["stages"]["pair"]
    out = work_dir / cfg["out"]
    if resume and _stage_ready(work_dir, "pair", out):
        n_pairs = len(json.loads(out.read_text()))
        print(f"[pair] resuming, {n_pairs} pairs already at {out}", flush=True)
        return {"stage": "pair", "resumed": True, "n_pairs": n_pairs, "out": str(out)}

    cases = load_cases(config["manifest"])
    pairs, report = build_pairs(
        cases, seed=config.get("seed", 0),
        allow_random_fallback=not cfg.get("no_random_fallback", False),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(p) for p in pairs], indent=2))
    _mark_done(work_dir, "pair")
    print(f"[pair] {report.summary()}", flush=True)
    return {"stage": "pair", "resumed": False, "n_pairs": len(pairs), "out": str(out)}


def run_cache_stage(config: dict, work_dir: Path, resume: bool) -> dict[str, Any]:
    from .cache import cache_readouts
    from .datasets import get
    from .render import MedGemmaLogitLens, MedGemmaTunedLens
    from .schema import Pair

    cfg = config["stages"]["cache"]
    out = work_dir / cfg["out"]
    if resume and _stage_ready(work_dir, "cache", out):
        data = np.load(out, allow_pickle=True)
        n = len(data["case_ids"])
        print(f"[cache] resuming, {n} cases already at {out}", flush=True)
        return {"stage": "cache", "resumed": True, "n_cases": int(n), "out": str(out)}

    spec = get(config["dataset"]).SPEC
    answer_labels = cfg.get("answers") or spec.answer_space
    if not answer_labels:
        raise ValueError(
            f"dataset {config['dataset']!r} has no closed answer space; set 'answers' in "
            f"the cache stage config"
        )

    pairs_path = work_dir / config["stages"]["pair"]["out"]
    pairs = [Pair(**r) for r in json.loads(pairs_path.read_text())]
    limit = cfg.get("limit")
    if limit:
        pairs = pairs[:limit]
    if not pairs:
        raise ValueError("no pairs to cache; check the pair stage's output and 'limit'")

    lens_resource = cfg.get("lens")
    load_kwargs = {
        "model_name": cfg.get("model", "google/medgemma-27b-it"),
        "device_map": cfg.get("device_map", "auto"),
    }
    if cfg.get("revision"):
        load_kwargs["revision"] = cfg["revision"]
    if lens_resource:
        renderer = MedGemmaTunedLens.load(answer_labels, lens_resource=lens_resource,
                                           **load_kwargs)
    else:
        renderer = MedGemmaLogitLens.load(answer_labels, **load_kwargs)
    renderer.validate_pair_inputs(pairs[0])

    store = cache_readouts(
        pairs, renderer, read_layer=cfg.get("read_layer", 41),
        keep_residuals=not cfg.get("no_residuals", False),
        answer_labels=renderer.answer_labels, readout_method=renderer.readout_method,
        model_name=renderer.model_name, model_revision=renderer.model_revision,
        prompt_version=renderer.prompt_version,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    store.save(out)
    _mark_done(work_dir, "cache")
    print(f"[cache] wrote {len(store.case_ids)} {renderer.readout_method} cases -> {out}",
          flush=True)
    return {"stage": "cache", "resumed": False, "n_cases": len(store.case_ids), "out": str(out)}


def run_probe_stage(config: dict, work_dir: Path, resume: bool) -> dict[str, Any]:
    from .cache import ReadoutStore
    from .probe import fit_layer_probes, patient_grouped_split
    from .trajectory import label_image_ignoring

    cfg = config["stages"]["probe"]
    out = work_dir / cfg["out"]
    if resume and _stage_ready(work_dir, "probe", out):
        payload = json.loads(out.read_text())
        print(f"[probe] resuming, already at {out}", flush=True)
        return {"stage": "probe", "resumed": True, **payload}

    store_path = work_dir / config["stages"]["cache"]["out"]
    store = ReadoutStore.load(store_path)
    if store.all_layer_residual is None:
        raise ValueError(
            f"{store_path} has no all_layer_residual; the cache stage needs "
            f"no_residuals: false for the probe stage to have anything to fit"
        )

    layer = cfg.get("layer", 20)
    n = len(store.case_ids)
    y = np.array([
        label_image_ignoring(store.concordant[i], store.discordant[i]) for i in range(n)
    ], dtype=int)

    if n < 2 or len(set(y.tolist())) < 2:
        # A tiny real smoke subset (this issue's own DoD bar) can easily land single-class;
        # report that honestly rather than crash a demonstration run on a real 2-3 case pool.
        payload = {"n_cases": n, "auroc": None, "layer": layer,
                   "note": "fewer than 2 image-ignoring classes in this subset; probe not fit"}
    else:
        seed = config.get("seed", 0)
        test_fraction = cfg.get("test_fraction", 0.3)
        # Placeholder per-case "patient" ids (see module docstring's PATIENT GROUPING note):
        # this generic runner has no dataset-specific subject_id to group by.
        patients = np.array([f"case{i}" for i in range(n)], dtype=object)
        train_idx, test_idx = patient_grouped_split(patients, test_fraction=test_fraction,
                                                      seed=seed)
        X = store.all_layer_residual[:, layer:layer + 1, :].astype(np.float32)
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(set(y_tr.tolist())) < 2 or len(set(y_te.tolist())) < 2:
            payload = {"n_cases": n, "auroc": None, "layer": layer,
                       "note": "train or test split landed single-class on this tiny "
                                "subset; probe not fit"}
        else:
            probes = fit_layer_probes(X[train_idx], y_tr)
            scores = probes.probes[0].predict_proba(X[test_idx, 0, :])
            # Tie-averaged rank-sum AUROC (matches the tie-averaging convention this
            # project's own scripts use elsewhere, kept self-contained here rather than
            # importing a scripts/ module from the installed package).
            order = np.argsort(scores)
            ranks = np.empty(len(scores))
            ranks[order] = np.arange(1, len(scores) + 1)
            s_sorted = scores[order]
            i = 0
            while i < len(s_sorted):
                j = i
                while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
                    j += 1
                if j > i:
                    ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
                i = j + 1
            n_pos, n_neg = int(y_te.sum()), int((y_te == 0).sum())
            auroc = float(
                (ranks[y_te == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            )
            payload = {"n_cases": n, "n_train": len(train_idx), "n_test": len(test_idx),
                       "layer": layer, "auroc": auroc}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    _mark_done(work_dir, "probe")
    print(f"[probe] {payload}", flush=True)
    return {"stage": "probe", "resumed": False, **payload}


def run_eval_stage(config: dict, work_dir: Path, resume: bool) -> dict[str, Any]:
    from .cache import ReadoutStore
    from .trajectory import label_image_ignoring

    cfg = config["stages"]["eval"]
    out = work_dir / cfg["out"]
    if resume and _stage_ready(work_dir, "eval", out):
        payload = json.loads(out.read_text())
        print(f"[eval] resuming, already at {out}", flush=True)
        return {"stage": "eval", "resumed": True, **payload}

    store_path = work_dir / config["stages"]["cache"]["out"]
    store = ReadoutStore.load(store_path)
    ignoring = np.array([
        label_image_ignoring(store.concordant[i], store.discordant[i])
        for i in range(len(store.case_ids))
    ], dtype=bool)
    payload = {"n_cases": int(len(ignoring)), "image_ignoring_rate": float(ignoring.mean())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    _mark_done(work_dir, "eval")
    print(f"[eval] {payload}", flush=True)
    return {"stage": "eval", "resumed": False, **payload}


STAGE_ORDER = ("pair", "cache", "probe", "eval")
STAGE_RUNNERS = {
    "pair": run_pair_stage,
    "cache": run_cache_stage,
    "probe": run_probe_stage,
    "eval": run_eval_stage,
}


def run_pipeline(config: dict, resume: bool = True) -> dict[str, Any]:
    """Run every stage in ``config.get("run_stages", STAGE_ORDER)`` in order.

    Each stage's own function decides independently whether to resume (skip) or rerun; a
    later stage always reruns if an earlier one did NOT resume, since its own input then
    changed, even if the later stage's own output+flag exist. Callers that want strict skip-
    if-present for every stage regardless should not rely on this: it deliberately favors
    correctness (never scoring stale downstream output against fresh upstream input) over
    minimizing reruns.
    """
    work_dir = Path(config["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    stages = config.get("run_stages", list(STAGE_ORDER))
    unknown = [s for s in stages if s not in STAGE_RUNNERS]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; known stages are {list(STAGE_RUNNERS)}")

    results: dict[str, Any] = {}
    upstream_reran = False
    for stage in stages:
        stage_resume = resume and not upstream_reran
        result = STAGE_RUNNERS[stage](config, work_dir, stage_resume)
        results[stage] = result
        if not result.get("resumed", False):
            upstream_reran = True
    return results
