#!/usr/bin/env python3
"""OmniMedVQA per-layer steering efficacy sweep (#330; mirrors VQA-RAD #345 / EXP-M39 #94).

Is the lane's pinned commitment layer (45) actually the best injection point? The
"look at the image" direction -- diff-of-means(grounded - image-ignoring) over the cached
all-layer residual -- is rebuilt at EVERY decoder layer and injected at that layer alone via
the last-token residual-add hook. Read against the intervention layer: flip rate among the
image-ignoring cases and new-error rate among the already-correct cases.

Scale is norm-relative (multiples of the MEDIAN residual norm at the injection layer; the #94
lesson -- residual norms grow orders of magnitude with depth, so an absolute grid is a huge
perturbation early and a rounding error late). A magnitude-matched random unit direction runs
at every layer as the null. Non-finite residual layers are skipped and named.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from omnimedvqa_steering_poscontrol import _letter_ids, _load, _predict

from modalens.controls import random_unit_direction, steering_grid_gate
from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets.omnimedvqa_cache import load_omnimedvqa_cache
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case

ROOT = Path("/data/PROJECTS/modalens/data/omnimedvqa/extracted/OmniMedVQA")
MANIFEST = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_full/manifest.csv")
OUT = Path("/data/PROJECTS/modalens/outputs/omnimedvqa_steering_layer_sweep")
MODEL = "google/medgemma-27b-it"
LETTERS = "ABCD"
SCALES = [0.03, 0.125, 0.25]  # sub-saturation multiples of the per-layer median residual norm
# (the #405/#408 lesson: 1x-2x sits in the collapse regime where the forward pass degrades
# 0.6-1.0 of correct answers and the selective metric measures collapse asymmetry, not
# steering; 0.25x is the boundary MIMIC measured, 0.03x/0.125x are clearly below it)
PINNED = 45          # the lane's commitment layer, the reference this curve judges
NULL_MARGIN = 0.1    # the repo-wide null-control bar (modalens.controls)


def main():
    d = load_omnimedvqa_cache()
    cids = [str(c) for c in d["case_ids"]]
    con, dis = d["concordant_readout"], d["discordant_readout"]
    X = np.asarray(d["concordant_residual"], dtype=np.float32)
    n = len(cids)
    as_logits = bool(d["as_logits"])
    gt = np.array([str(g).strip().upper() for g in d["gt_con"]])

    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=as_logits) for i in range(n)]
    ign = np.array([t.image_ignoring for t in traj])
    base_pred = np.array([LETTERS[int(con[i][-1].argmax())] for i in range(n)])
    correct = base_pred == gt

    O.build_manifest(ROOT, MANIFEST)
    pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(MANIFEST), seed=0)
    by_id = {p.case_id: p for p in pairs}

    n_layers = X.shape[1]
    usable = [li for li in range(n_layers) if np.isfinite(X[:, li, :]).all()]
    skipped = sorted(set(range(n_layers)) - set(usable))

    dom = {li: difference_of_means_direction(X[:, li, :], ign) for li in usable}
    rnd = random_unit_direction(X.shape[-1], seed=0).unit.astype(np.float32)  # one draw, swept
    med_norm = {li: float(np.median(np.linalg.norm(X[:, li, :], axis=-1))) for li in usable}

    model, proc, inner, norm, head = _load(MODEL)
    lids = _letter_ids(proc)
    images = {c: Image.open(by_id[c].concordant_image_id).convert("RGB") for c in cids}

    def run(li, vec):
        preds = np.empty(n, object)
        for i, c in enumerate(cids):
            preds[i] = LETTERS[int(_predict(model, proc, inner, norm, head,
                                            by_id[c].report, images[c], lids,
                                            layer=li, vec=vec))]
        return preds

    # zero-scale control: the same hooked path with a zero vector has to reproduce the cached
    # readout exactly. Without it every flip rate carries an unmeasured floor of readout-vs-fresh
    # disagreement (the sibling #331 run measures 0.9906 agreement), which is not small against
    # the margins this grid is judged on -- the inert-hook lesson from the #328 patching arm.
    zero_pred = run(usable[0], np.zeros(X.shape[-1], dtype=np.float32))
    readout_floor = round(float((zero_pred != base_pred).mean()), 4)
    print(f"zero-scale readout floor: {readout_floor}", flush=True)

    curve = []
    preds = {}
    for li in usable:
        row = {"layer": li, "median_residual_norm": round(med_norm[li], 1)}
        for s in SCALES:
            for label, unit in (("dom", dom[li].unit.astype(np.float32)), ("random", rnd)):
                p = run(li, (s * med_norm[li] * unit))
                preds[(li, label, s)] = p
                flips_ign = float((p[ign] != base_pred[ign]).mean())
                new_err = float((p[correct] != gt[correct]).mean())
                row[f"{label}_x{s}"] = {"flip_rate_ignoring": round(flips_ign, 4),
                                       "new_error_rate_correct": round(new_err, 4)}
        curve.append(row)
        print(f"layer {li} done", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "curve_partial.json").write_text(json.dumps(curve) + "\n")

    pinned_row = next((r for r in curve if r["layer"] == PINNED), None)
    n_ign, n_cor = int(ign.sum()), int(correct.sum())
    out = {"model": MODEL, "n": n, "n_ignoring": n_ign, "n_correct_baseline": n_cor,
           "source_cache": d.source_readouts, "scales_relative": SCALES,
           "pinned_layer": PINNED, "skipped_nonfinite_layers": skipped,
           "zero_scale_readout_floor": readout_floor,
           "curve": curve,
           "pinned_cell": ({s: pinned_row[f"dom_x{s}"] for s in SCALES}
                            if pinned_row else "pinned layer skipped (non-finite)"),
           **steering_grid_gate(curve, SCALES, n_ign, n_cor, PINNED, NULL_MARGIN)}
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    # per-case rows mirror the VQA-RAD sweep so the max-to-max margin can be resampled rather
    # than read off a normal approximation
    rows = [{"case_id": cids[i], "gt": gt[i], "baseline": base_pred[i],
             "image_ignoring": bool(ign[i]), "baseline_correct": bool(correct[i]),
             "steered": {f"{label}_x{s}": [preds[(li, label, s)][i] for li in usable]
                         for label in ("dom", "random") for s in SCALES}}
            for i in range(n)]
    (OUT / "per_case.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps({k: out[k] for k in out if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
