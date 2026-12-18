#!/usr/bin/env python3
"""Is the commitment layer the best injection point? (EXP-M53 #407)

Every MIMIC steering result so far injects at one fixed layer, and the commitment-layer story
asserts that depth is special. That assertion has never been tested against the alternative
that any sufficiently deep layer works equally well, which would make "commitment layer" a
descriptive label rather than a causal locus. This sweeps the injection layer and asks where,
if anywhere, the difference-of-means direction actually moves answers.

Mirrors OmniMedVQA's #330 on the best-powered lane, and is built around the three mistakes
that lane and ours have already made:

SUB-SATURATION SCALES. #405's saturation check found that 0.25x, 0.5x and 1.0x of a layer's
median residual norm produce IDENTICAL predictions, and #408's first pass read an ordering off
a grid where every arm, including the random null, was degrading 0.47 to 0.51. A grid that only
samples the collapse regime measures collapse asymmetry, not steering. Scales here are
0.03/0.125/0.25 of each layer's OWN median norm, and per-cell degradation is reported so the
regime is visible rather than assumed.

NORM-RELATIVE PER LAYER, not globally. Residual norms grow by orders of magnitude with depth
(#94), so one absolute scale is a huge perturbation early and a rounding error late. Each cell
is scaled by the median norm at ITS layer.

THE GATE IS THE MAX RANDOM CELL, NOT THE SAME-CELL RANDOM. Comparing the best dom cell against
the random arm at that same cell lets selection pick the dom grid's luckiest cell and compare
it to an unlucky null. With L layers times S scales cells, the honest null for "the best cell
we found" is the best cell the random arm found. The margin carries a paired bootstrap CI and
must clear NULL_MARGIN, which is 0.10 as of the 2026-09-03 cross-lane decision:
the only null-control bar on main, shared with the OmniMedVQA mirror.

Readout is ``out.logits`` directly, never ``head(norm(hidden_states[-1]))`` (#382/#388/#390).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from modalens.cache import ReadoutStore
from modalens.controls import (
    COLLAPSE_NEW_ERROR,
    NULL_MARGIN,
    passes_null_control,
    random_unit_direction,
)
from modalens.stats import bootstrap_ci
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case, partition_commitment

MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
ANSWERS = ["yes", "no"]
# Named in modalens.controls, not here: OmniMedVQA's mirror (#431) gates the identical
# quantity at different bars, and reconciling the two lanes is an open cross-author call
# (#437 review), not something to decide silently in this script.
# One shared pair with one name each, after #431 landed its own. The lane-prefixed
# aliases are retired: two names for one bar is the drift both PRs set out to remove.
COLLAPSE_DEGRADATION = COLLAPSE_NEW_ERROR


def swept_layers(n_layers: int, stride: int, pinned: list[int]) -> list[int]:
    """Strided layers plus the ones the paper already makes claims about.

    A stride keeps the sweep affordable, but dropping the layers this project has published
    numbers at would make the sweep unable to answer its own question, so they are forced in.
    """
    layers = set(range(0, n_layers, stride)) | {n_layers - 1}
    layers |= {p for p in pinned if p is not None and 0 <= p < n_layers}
    return sorted(layers)


def fit_directions(train_store: str, layers: list[int]) -> tuple[dict, dict]:
    """Difference-of-means direction and median residual norm at each swept layer.

    Fitted on the TRAIN store so the direction is disjoint from the steered TEST cases; fitting
    on the cases being steered would leak. Reads through ``residuals_as_float32`` because a
    #403 store holds a bfloat16 bit pattern, not floats (see #433 for the wider trap).
    """
    store = ReadoutStore.load(train_store)
    residual = store.residuals_as_float32()
    if residual is None:
        raise SystemExit(f"{train_store} has no residuals")
    con, dis = np.asarray(store.concordant), np.asarray(store.discordant)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(store.case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(store.case_ids))]
    ignoring = np.array([t.image_ignoring for t in traj], dtype=bool)

    dirs, norms = {}, {}
    for layer in layers:
        block = residual[:, layer, :]
        if not np.isfinite(block).all():
            print(f"  layer {layer}: non-finite residuals, skipped (#403)", flush=True)
            continue
        dirs[layer] = difference_of_means_direction(block, ignoring).unit.astype(np.float32)
        norms[layer] = float(np.median(np.linalg.norm(block, axis=-1)))
    return dirs, norms


@torch.inference_mode()
def predict(model, inputs, answer_ids, inner=None, layer=None, vec=None) -> int:
    """Answer index, optionally with a vector added at the answer position of ``layer``."""
    handle = None
    if vec is not None:
        param = next(inner.layers[layer].parameters())
        tensor = torch.tensor(vec, dtype=param.dtype, device=param.device)

        def hook(_m, _i, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden[:, -1, :] = hidden[:, -1, :] + tensor
            return output

        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        return int(out.logits[0, -1][answer_ids].argmax())
    finally:
        if handle is not None:
            handle.remove()


def score_cell(records: list[dict]) -> dict:
    """Flip among image-ignoring cases, degradation among already-correct, and the difference.

    Flip is measured against the case's OWN unsteered prediction, not against a ground truth,
    because #392 showed an accuracy-shaped "flip rate" sits near 0.5 before anything is
    injected and cannot move far in either direction by construction.
    """
    if not records:
        return {}
    ignoring = [r for r in records if r["was_ignoring"]]
    correct = [r for r in records if r["was_correct"]]
    flips = np.array([r["changed"] for r in ignoring], dtype=float)
    degraded = np.array([(not r["now_correct"]) for r in correct], dtype=float)

    def ci(v):
        if v.size == 0:
            return None
        c = bootstrap_ci(v, statistic=np.mean, seed=0)
        return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
                "n": int(v.size)}

    f, d = ci(flips), ci(degraded)
    return {
        "flip_rate_ignoring": f,
        "degradation_rate_correct": d,
        "selective": round((f["point"] if f else 0.0) - (d["point"] if d else 0.0), 4),
        "collapsed": bool(d and d["point"] > COLLAPSE_DEGRADATION),
    }



def margin_ci(dom_recs: dict, rnd_recs: dict, seed: int = 0,
              n_boot: int = 2000) -> tuple[float, float]:
    """Case-level bootstrap of the margin that is actually reported.

    The margin is (flip_dom - degradation_dom) - (flip_rnd - degradation_rnd), and flip is
    measured over image-ignoring cases while degradation is measured over already-correct
    cases: two different denominators drawn from the same cohort. The interval therefore has
    to be built by resampling CASES and recomputing both composite rates on each draw.

    The first version of this harness bootstrapped a per-case indicator instead, which is a
    different statistic, and it showed: the run reported a point margin of +0.0859 next to an
    interval of [-0.11, -0.02] that could not contain it. An interval that does not describe
    the number it sits beside is exactly the artifact-versus-claim defect this project has
    blocked three PRs for, so it is fixed here rather than explained in prose.
    """
    shared = sorted(set(dom_recs) & set(rnd_recs))
    ign = np.array([dom_recs[c]["was_ignoring"] for c in shared], dtype=bool)
    cor = np.array([dom_recs[c]["was_correct"] for c in shared], dtype=bool)

    def rates(recs):
        changed = np.array([recs[c]["changed"] for c in shared], dtype=float)
        broke = np.array([not recs[c]["now_correct"] for c in shared], dtype=float)
        return changed, broke

    dom_changed, dom_broke = rates(dom_recs)
    rnd_changed, rnd_broke = rates(rnd_recs)

    def selective(changed, broke, idx):
        i_ign, i_cor = idx[ign[idx]], idx[cor[idx]]
        flip = changed[i_ign].mean() if i_ign.size else 0.0
        deg = broke[i_cor].mean() if i_cor.size else 0.0
        return flip - deg

    rng = np.random.default_rng(seed)
    n = len(shared)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = (selective(dom_changed, dom_broke, idx)
                    - selective(rnd_changed, rnd_broke, idx))
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))



def cell_selective(scored: dict, layer: int, scale: float, name: str) -> float:
    return (scored.get(f"L{layer}|x{scale}|{name}") or {}).get("selective", 0.0)


def cell_collapsed(scored: dict, layer: int, scale: float, name: str) -> bool:
    return bool((scored.get(f"L{layer}|x{scale}|{name}") or {}).get("collapsed"))


def pick_best_cells(scored: dict, grid: list[tuple[int, float]]
                    ) -> tuple[tuple[int, float], tuple[int, float], float]:
    """Best (layer, scale) for each arm, restricted to that arm's OWN non-collapsed cells.

    A collapsed cell measures forward-pass breakage, not the arm's effect. Picking the
    grid-wide best without this filter can hand the null arm a collapsed cell as its "best",
    which is the same gate defect #431 was blocked for: comparing a real effect against a
    null that is itself broken rather than a genuinely inert one. Found on #407's own first
    graded run, where the winning random cell (layer 27, x0.25, selective 0.2943) had
    degradation 0.3474, above the 0.20 collapse bar.

    Each arm collapses independently at different cells, so the filter is applied per arm
    rather than to one shared "readable" grid.
    """
    dom_readable = [c for c in grid if not cell_collapsed(scored, *c, "dom")]
    rnd_readable = [c for c in grid if not cell_collapsed(scored, *c, "random")]
    if not dom_readable or not rnd_readable:
        raise SystemExit(
            "every cell for one arm is collapsed; this scale grid cannot answer the "
            "question, re-run at smaller scales")
    best_dom = max(dom_readable, key=lambda c: cell_selective(scored, *c, "dom"))
    best_rnd = max(rnd_readable, key=lambda c: cell_selective(scored, *c, "random"))
    margin = cell_selective(scored, *best_dom, "dom") - cell_selective(scored, *best_rnd, "random")
    return best_dom, best_rnd, margin



def rescore_file(summary_path: Path) -> str:
    """Recompute best_dom_cell, best_random_cell, margin and verdict from a summary's own
    per_case.json, sitting beside it, without a GPU."""
    summary = json.loads(summary_path.read_text())
    per_case_path = summary_path.parent / "per_case.json"
    per_case = json.loads(per_case_path.read_text())
    cells = {}
    for key, recs in per_case.items():
        layer_str, scale_str, name = key.split("|")
        cells[(int(layer_str[1:]), float(scale_str[1:]), name)] = recs
    scored = {f"L{layer}|x{scale}|{name}": score_cell(recs)
              for (layer, scale, name), recs in sorted(cells.items())}
    layers = summary["layers_swept"]
    grid = [(layer, scale) for layer in layers for scale in summary["scales_relative"]]
    best_dom, best_rnd, margin = pick_best_cells(scored, grid)

    dom_recs = {r["case_id"]: r for r in cells[(best_dom[0], best_dom[1], "dom")]}
    rnd_recs = {r["case_id"]: r for r in cells[(best_rnd[0], best_rnd[1], "random")]}
    lo, hi = margin_ci(dom_recs, rnd_recs, seed=summary.get("seed", 0))
    readable = [c for c in grid
                if not cell_collapsed(scored, *c, "dom") and not cell_collapsed(scored, *c, "random")]
    commitment_median = summary.get("trajectory_commitment_median")

    # margin is already the real-minus-null gap; route the comparison through the
    # shared gate so MIMIC's bar and OmniMedVQA's use the identical comparison logic.
    clears = passes_null_control(margin, 0.0, margin=NULL_MARGIN) and lo > 0
    summary["cells"] = scored
    summary["best_dom_cell"] = {"layer": best_dom[0], "scale": best_dom[1],
                                "selective": cell_selective(scored, *best_dom, "dom")}
    summary["best_random_cell"] = {"layer": best_rnd[0], "scale": best_rnd[1],
                                   "selective": cell_selective(scored, *best_rnd, "random")}
    summary["margin_over_max_random"] = round(margin, 4)
    summary["margin_paired_ci95"] = [round(lo, 4), round(hi, 4)]
    summary["clears_null"] = bool(clears)
    summary["n_readable_cells"] = len(readable)
    summary["verdict"] = build_verdict({**summary, "trajectory_commitment_median": commitment_median})
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary["verdict"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-store", required=False, help="#403-clean TRAIN residual store")
    ap.add_argument("--test-store", required=False, help="TEST store, for ignoring labels")
    ap.add_argument("--pairs", required=False)
    ap.add_argument("--manifest", required=False, help="TEST manifest, for gold answers")
    ap.add_argument("--scales", nargs="+", type=float, default=[0.03, 0.125, 0.25])
    ap.add_argument("--layer-stride", type=int, default=3)
    ap.add_argument("--pinned", nargs="*", type=int, default=[20, 41],
                    help="layers the paper already makes claims at; always swept")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rescore", type=Path, default=None,
                    help="recompute best cells, margin and verdict from an existing "
                         "summary.json's own per_case.json, then exit; no GPU needed")
    ap.add_argument("--out", required=False)
    args = ap.parse_args()

    if args.rescore is not None:
        print(rescore_file(args.rescore))
        return
    if not args.out:
        raise SystemExit("--out is required unless --rescore is given")
    if not args.train_store or not args.test_store or not args.pairs or not args.manifest:
        raise SystemExit("--train-store, --test-store, --pairs and --manifest are required "
                         "unless --rescore is given")

    test = ReadoutStore.load(args.test_store)
    con, dis = np.asarray(test.concordant), np.asarray(test.discordant)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(test.case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(test.case_ids))]
    ignoring_of = {test.case_ids[i]: bool(traj[i].image_ignoring) for i in range(len(traj))}
    part = partition_commitment(traj)
    commitment_median = part.median   # None when no case carries a real depth
    n_layers = con.shape[1]

    pinned = list(args.pinned)
    if isinstance(commitment_median, (int, float)):
        pinned.append(int(commitment_median))
    layers = swept_layers(n_layers, args.layer_stride, pinned)
    print(f"{n_layers} layers, sweeping {len(layers)}: {layers}", flush=True)

    print("fitting difference-of-means at each swept layer from TRAIN", flush=True)
    dirs, norms = fit_directions(args.train_store, layers)
    layers = [layer for layer in layers if layer in dirs]
    rnd = random_unit_direction(next(iter(dirs.values())).shape[0], seed=args.seed)
    rnd = rnd.unit.astype(np.float32)

    gold = {}
    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            answer = str(row.get("answer", "")).strip().lower()
            if answer:
                gold[str(row["case_id"])] = answer

    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import (
        default_image_loader,
        messages_for,
        prompt_context_for,
        question_for,
    )
    from modalens.schema import Pair

    pairs = [Pair(**rec) for rec in json.loads(Path(args.pairs).read_text())]
    pairs = [p for p in pairs if p.case_id in gold and p.case_id in ignoring_of]
    rng = np.random.default_rng(args.seed)
    if len(pairs) > args.sample:
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), args.sample, replace=False))]
    print(f"steering {len(pairs)} test cases", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    inner = model.model.language_model
    answer_ids = answer_token_ids_for(
        ANSWERS, processor, prompt_context=prompt_context_for(processor))

    cells: dict[tuple[int, float, str], list[dict]] = {}
    for k, pair in enumerate(pairs):
        try:
            image = default_image_loader(pair.concordant_image_id)
            inputs = processor.apply_chat_template(
                messages_for(image, question_for(pair)), add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        except Exception:                                        # noqa: BLE001
            continue
        base = predict(model, inputs, answer_ids)
        was_correct = ANSWERS[base] == gold[pair.case_id]
        was_ignoring = ignoring_of[pair.case_id]
        for layer in layers:
            for scale in args.scales:
                magnitude = scale * norms[layer]
                for name, unit in (("dom", dirs[layer]), ("random", rnd)):
                    got = predict(model, inputs, answer_ids, inner=inner, layer=layer,
                                  vec=magnitude * unit)
                    cells.setdefault((layer, scale, name), []).append({
                        "case_id": pair.case_id,
                        "was_ignoring": was_ignoring,
                        "was_correct": was_correct,
                        "changed": bool(got != base),
                        "now_correct": bool(ANSWERS[got] == gold[pair.case_id]),
                    })
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(pairs)} cases", flush=True)

    scored = {f"L{layer}|x{scale}|{name}": score_cell(recs)
              for (layer, scale, name), recs in sorted(cells.items())}

    grid = [(layer, scale) for layer in layers for scale in args.scales]
    best_dom, best_rnd, margin = pick_best_cells(scored, grid)

    dom_recs = {r["case_id"]: r for r in cells[(best_dom[0], best_dom[1], "dom")]}
    rnd_recs = {r["case_id"]: r for r in cells[(best_rnd[0], best_rnd[1], "random")]}
    lo, hi = margin_ci(dom_recs, rnd_recs, seed=args.seed)
    readable = [c for c in grid
                if not cell_collapsed(scored, *c, "dom") and not cell_collapsed(scored, *c, "random")]

    # margin is already the real-minus-null gap; route the comparison through the
    # shared gate so MIMIC's bar and OmniMedVQA's use the identical comparison logic.
    clears = passes_null_control(margin, 0.0, margin=NULL_MARGIN) and lo > 0
    summary = {
        "task": "EXP-M53 per-layer steering efficacy sweep on MIMIC (#407)",
        "model": MODEL, "revision": REVISION,
        "n_cases": len(pairs), "n_layers": n_layers,
        "layers_swept": layers, "scales_relative": args.scales,
        "trajectory_commitment_median": commitment_median,
        "median_residual_norm_by_layer": {str(k): round(v, 1) for k, v in norms.items()},
        "cells": scored,
        "best_dom_cell": {"layer": best_dom[0], "scale": best_dom[1],
                          "selective": cell_selective(scored, *best_dom, "dom")},
        "best_random_cell": {"layer": best_rnd[0], "scale": best_rnd[1],
                             "selective": cell_selective(scored, *best_rnd, "random")},
        "margin_over_max_random": round(margin, 4),
        "margin_paired_ci95": [round(lo, 4), round(hi, 4)],
        "required_margin": NULL_MARGIN,
        "clears_null": bool(clears),
        "n_readable_cells": len(readable),
        "n_cells": len(grid),
        "gate": ("best dom cell against the MAX random cell across the whole grid, not the "
                 "same-cell random: with this many cells, selection would otherwise pick the "
                 "dom grid's luckiest cell and compare it to an unlucky null"),
    }
    summary["verdict"] = build_verdict(summary)

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    # per-case records, so the gate can be rescored without spending the GPU again. #428 had
    # to re-run because its verdict could not be re-derived from what was committed.
    per_case = {f"L{layer}|x{scale}|{name}": recs
                for (layer, scale, name), recs in sorted(cells.items())}
    (dest.parent / "per_case.json").write_text(json.dumps(per_case) + "\n")
    print("\n" + summary["verdict"])
    print(f"wrote {dest}")


def build_verdict(s: dict) -> str:
    best, rnd = s["best_dom_cell"], s["best_random_cell"]
    commitment = s["trajectory_commitment_median"]
    head = (f"Best dom cell is layer {best['layer']} at x{best['scale']} "
            f"(selective {best['selective']}) against a MAX random cell of {rnd['selective']} "
            f"(layer {rnd['layer']}, x{rnd['scale']}): margin {s['margin_over_max_random']}, "
            f"paired CI {s['margin_paired_ci95']}, required {s['required_margin']}. ")
    if not s["clears_null"]:
        return head + (
            "DOES NOT CLEAR the null, so this sweep does not identify any layer as an "
            "effective injection point, and the question of whether the commitment layer is "
            "special does not arise: no layer is. Read this as an absence of power, not as "
            "evidence that the commitment layer is ordinary. "
            f"{s['n_readable_cells']} of {s['n_cells']} cells are below the "
            f"{COLLAPSE_DEGRADATION} degradation bar.")
    # The null-control gate compares the best dom cell against the max RANDOM cell. Clearing
    # it establishes that steering at that layer is a real effect; it says nothing about that
    # layer beating another layer. Reading it as the latter is the overclaim @maximinl caught
    # on #437, and the old text here would have regenerated it on the next --rescore, undoing
    # a hand-corrected record. The best-vs-deepest contrast is the comparison that bears on
    # it, so the verdict reads that rather than comparing layer indices.
    contrast = s.get("best_vs_deepest_layer") or {}
    head += "Clears the null, so steering at this layer is a real effect rather than a null artifact. "

    if not contrast:
        return head + (
            f"No best-vs-commitment contrast was computed, so whether layer {best['layer']} "
            "is better than the commitment depth is UNTESTED here. It is the observed grid "
            "maximum and nothing more.")

    separates = bool(contrast.get("separates"))
    verdict = (
        f"Layer {best['layer']} is the OBSERVED GRID MAXIMUM. Against {contrast.get('b')} "
        f"(selective {contrast.get('b_selective')}) the difference is "
        f"{contrast.get('difference')} with a paired 95% CI of {contrast.get('paired_ci95')}, "
        f"which {'excludes' if separates else 'covers'} zero. ")
    if separates:
        return head + verdict + (
            "So this grid does identify a layer that beats the deepest real proxy for the "
            "commitment depth.")
    return head + verdict + (
        f"The trajectory commitment median of {commitment} is n_layers, a ceiling sentinel "
        "that is never injected, so there is no commitment-layer cell to compare against "
        "directly. What the evidence supports is that the best injection point on this grid "
        "is not at the commitment depth AND that the two are not separable at this sample "
        "size. That is weaker than 'the best layer beats the commitment layer', and it is "
        "what the numbers say.")


if __name__ == "__main__":
    main()
