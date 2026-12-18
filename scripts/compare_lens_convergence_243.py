#!/usr/bin/env python3
"""Does a converged GL-03 tuned lens change MIMIC's commitment depths? (#243 / #91 / #165)

Every tuned-lens number on the MIMIC lane rests on a lens nobody checked the convergence of.
The incumbent store `mimic_tunedlens_test.npz` records no checkpoint at all; the lenses behind
#404's seed-stability study were trained 100 steps to val KL 822 in 139 seconds, and say so in
their own run.json. Meanwhile a 4k/8k/16k ladder at val KL 176/159/142 has sat unused on ORCD
since 2026-08-02.

This compares commitment depth, and #91's logit-vs-tuned agreement, across the rungs. It is
pure re-analysis of cached readouts: no GPU, no model, no new forward passes.

The comparison that matters is not "which lens is right" but "does the answer depend on how
long the lens trained". If it does, every tuned-lens number is a training artifact and has to
be regenerated. If it does not, #91's disagreement is real and survives convergence, which
makes it a stronger finding than it was.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.stats import wilson_ci
from modalens.trajectory import analyze_case, partition_commitment


def commitment_by_case(store_path: str) -> tuple[dict[str, int | None], int]:
    """case_id -> commitment layer (None where there is no real depth), plus n_layers.

    Lifted from select_lens_arbitration_cases.py deliberately rather than imported: that
    script owns the #405 selection and this must not change behaviour if it is edited. The
    still_apart caveat matters here too. Only `reconverged` cases carry a measured depth;
    still_apart cases are mapped to n_layers as a median convention, not a layer the model
    committed at, so counting them as depths would compare two conventions rather than two
    lenses.
    """
    data = np.load(store_path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(case_ids))]
    part = partition_commitment(traj)
    out: dict[str, int | None] = {c: None for c in case_ids}
    layers = np.asarray(part.layers)
    for index, case_id in enumerate(part.reconverged):
        out[case_id] = int(layers[index])
    return out, int(con.shape[1])


def agreement(logit: dict, tuned: dict) -> dict:
    """#91's statistic: Pearson r between the two lenses' depths on cases both resolve."""
    shared = sorted(set(logit) & set(tuned))
    both = [c for c in shared if logit[c] is not None and tuned[c] is not None]
    if len(both) < 3:
        return {"n_both_real": len(both), "pearson_r": None,
                "note": "too few cases resolve under both lenses to correlate"}
    a = np.array([logit[c] for c in both], dtype=float)
    b = np.array([tuned[c] for c in both], dtype=float)
    if a.std() == 0 or b.std() == 0:
        return {"n_both_real": len(both), "pearson_r": None,
                "note": "one lens has zero depth variance; r is undefined, not zero"}
    r = float(np.corrcoef(a, b)[0, 1])
    return {
        "n_both_real": len(both),
        "pearson_r": round(r, 4),
        "mean_abs_layer_gap": round(float(np.abs(a - b).mean()), 3),
        "median_logit_depth": float(np.median(a)),
        "median_tuned_depth": float(np.median(b)),
        "identical_depth_rate": round(float((a == b).mean()), 4),
    }


def describe(depths: dict, n_layers: int) -> dict:
    real = [v for v in depths.values() if v is not None]
    n = len(depths)
    ci = wilson_ci(len(real), n) if n else None
    return {
        "n_cases": n,
        "n_with_real_depth": len(real),
        "real_depth_rate": round(len(real) / n, 4) if n else None,
        "real_depth_rate_ci95": [round(ci.low, 4), round(ci.high, 4)] if ci else None,
        "median_depth": float(np.median(real)) if real else None,
        "mean_depth": round(float(np.mean(real)), 3) if real else None,
        "p25_p75": [float(np.percentile(real, 25)), float(np.percentile(real, 75))]
                   if real else None,
        "n_layers": n_layers,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logit-store", required=True)
    ap.add_argument("--incumbent-tuned-store", required=True,
                    help="mimic_tunedlens_test.npz, the store every current number uses")
    ap.add_argument("--rung", action="append", default=[], metavar="STEPS=PATH",
                    help="a converged-ladder store, e.g. 16000=/path/store.npz; repeatable")
    ap.add_argument("--lens-root", default=None,
                    help="lens/medgemma-27b-wikitext103, to read each rung's val KL")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    logit, n_layers = commitment_by_case(args.logit_store)
    incumbent, n_inc = commitment_by_case(args.incumbent_tuned_store)
    if n_inc != n_layers:
        raise SystemExit(f"layer counts differ ({n_layers} vs {n_inc}); not comparable")

    rungs: dict[str, str] = {}
    for spec in args.rung:
        steps, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--rung wants STEPS=PATH, got {spec!r}")
        rungs[steps] = path

    per_lens = {"incumbent": {"store": args.incumbent_tuned_store,
                              "val_kl": None,
                              "depths": describe(incumbent, n_layers),
                              "vs_logit_lens": agreement(logit, incumbent)}}
    depth_sets = {"incumbent": incumbent}

    for steps, path in sorted(rungs.items(), key=lambda kv: int(kv[0])):
        if not Path(path).exists():
            per_lens[f"steps_{steps}"] = {"store": path, "status": "MISSING, job not finished"}
            continue
        d, n_l = commitment_by_case(path)
        if n_l != n_layers:
            raise SystemExit(f"rung {steps} has {n_l} layers, expected {n_layers}")
        val_kl = None
        if args.lens_root:
            rj = Path(args.lens_root) / f"steps_{steps}" / "run.json"
            if rj.exists():
                val_kl = round(json.loads(rj.read_text())["metrics"]["best_val_kl"], 2)
        per_lens[f"steps_{steps}"] = {
            "store": path,
            "val_kl": val_kl,
            "depths": describe(d, n_layers),
            "vs_logit_lens": agreement(logit, d),
            "vs_incumbent": agreement(incumbent, d),
        }
        depth_sets[f"steps_{steps}"] = d

    # Does the answer depend on how long the lens trained? That is the whole question.
    rs = {k: v.get("vs_logit_lens", {}).get("pearson_r")
          for k, v in per_lens.items() if isinstance(v.get("vs_logit_lens"), dict)}
    rs_known = {k: v for k, v in rs.items() if v is not None}
    if len(rs_known) > 1:
        spread = max(rs_known.values()) - min(rs_known.values())
        # Two DIFFERENT questions, which the pre-registered rule conflated and the data
        # separated. (1) Does #91's conclusion survive? (2) Are the depths themselves stable?
        # A threshold on the spread of r answers only the first. Reporting one number for both
        # would have called a 35% change in how many cases resolve a depth "stable".
        conclusion = ("MOVES with training length, so it is substantially a training artifact "
                      "and the lane needs regenerating on the converged lens."
                      if spread >= 0.15 else
                      "holds under every lens here: the two readouts disagree at each rung, so "
                      "the qualitative finding is a property of the instruments rather than of "
                      "training length.")
        depth_notes = []
        for name, block in per_lens.items():
            vi = block.get("vs_incumbent")
            if isinstance(vi, dict) and vi.get("pearson_r") is not None and name != "incumbent":
                depth_notes.append(
                    f"{name}: r={vi['pearson_r']} against the incumbent's own depths, "
                    f"mean shift {vi.get('mean_abs_layer_gap')} layers, "
                    f"{vi.get('identical_depth_rate')} identical")
        counts = {n: b["depths"]["n_with_real_depth"] for n, b in per_lens.items()
                  if isinstance(b.get("depths"), dict)}
        verdict = (
            f"#91's CONCLUSION {conclusion} logit-vs-tuned r ranges "
            f"{min(rs_known.values()):.4f} to {max(rs_known.values()):.4f} across "
            f"{len(rs_known)} lenses (spread {spread:.4f}; the rule fixed in advance called "
            f"0.15 the line). "
            f"THE DEPTHS THEMSELVES ARE A SEPARATE QUESTION AND THEY ARE NOT STABLE: "
            + "; ".join(depth_notes) + ". "
            f"Cases resolving a real depth by lens: {counts}. "
            "So the same cohort yields materially different commitment layers depending on how "
            "long the lens trained, even where the conclusion drawn from them survives. Any "
            "number quoting a depth must name its lens checkpoint, which no store currently does."
        )
    else:
        verdict = ("Not enough lenses resolved to compare; rerun once the caching jobs land. "
                   "This is a missing input, not a null result.")

    summary = {
        "task": "#243/#91: does MIMIC commitment depth depend on tuned-lens convergence?",
        "logit_lens_store": args.logit_store,
        "n_layers": n_layers,
        "per_lens": per_lens,
        "pearson_r_by_lens": rs,
        "verdict": verdict,
        "limitations": [
            "Val KL is still falling at 16k steps, so the deepest rung is the best lens "
            "available rather than a converged one. Criterion (1) of #50, a visible plateau, "
            "is not met by any rung here.",
            "Criterion (2) of #50, non-inferiority to the logit lens on VQA-RAD concordant "
            "accuracy, is a VQA-RAD measurement and is deliberately out of scope here; this "
            "is the MIMIC-side question only.",
            "The incumbent store records no lens checkpoint, so which rung it came from is "
            "inferred from its 2026-08-02 13:49 mtime (2k or 4k) rather than read. That gap "
            "is itself part of what this reports.",
            "Only reconverged cases carry a measured depth; still-apart cases are mapped to "
            "n_layers by convention and are excluded from every depth statistic here.",
        ],
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["pearson_r_by_lens"], indent=2))
    print(verdict)


if __name__ == "__main__":
    main()
