#!/usr/bin/env python3
"""Summarize the reversed answer order run (slurm/41-answer-order.sh).

Second external review, item 10: answer order as a prompt factor. The readout validation
appended "Answer with exactly Yes or No." to the question; the answer-order run repeats its
four with-instruction passes with "Answer with exactly No or Yes." and nothing else changed.

Inputs, all on the same 3,199 cases (293 patients), arm in {full, image_only}, side in
{concordant, discordant}:
  * reversed order  $WORK/answer-order/<arm>_<side>_instr_noyes.json
  * default order   $WORK/readout-validation/<arm>_<side>_instr.json (the readout validation
                    outputs; not rerun)

The three readouts of scripts/summarize_readout_validation.py are carried through (its
condition, flip and paired-difference code is reused): ``readout`` (the paper's argmax over the
exact `yes`/`no` token logits), ``family`` (argmax over the yes-family and no-family first-position
mass) and ``generated`` (the parsed greedy generation).

Per condition (order, arm, side): compliance, agreement between readouts, family masses,
accuracy and balanced accuracy.
Per (order, arm): flip rate between the concordant and the substituted image under each readout.
Paired differences, per case, same cases:
  * report present minus report absent (full minus image_only) under each order
  * reversed minus default order per arm (the answer-order effect on the flip rate)
  * the report-presence difference under the reversed order minus under the default order
    (a difference in differences: does the order change the paper's central comparison)
Order agreement per (arm, side): share of cases answered the same under both orders per readout,
the yes rate under each order and its paired difference, and the balanced-accuracy difference.

Every interval is a patient-clustered percentile bootstrap (2,000 draws, seed 0), the same draws
for every statistic so paired differences are computed on matched resamples.

    python scripts/summarize_answer_order.py --out summary.json --per-case per_case.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_readout_validation as srv  # noqa: E402

ARMS = ("full", "image_only")
SIDES = ("concordant", "discordant")
ORDERS = ("reversed", "default")
WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
DEFAULT_REVERSED_DIR = WORK / "answer-order"
DEFAULT_DEFAULT_DIR = WORK / "readout-validation"
EXPECTED_INSTRUCTION = {"reversed": "Answer with exactly No or Yes.",
                        "default": "Answer with exactly Yes or No."}


def load(dirs: dict[str, Path], patterns: dict[str, str]) -> tuple[dict, dict, list[str], dict]:
    runs, files, instructions = {}, {}, {}
    for order in ORDERS:
        for arm in ARMS:
            for side in SIDES:
                p = dirs[order] / patterns[order].format(arm=arm, side=side)
                if not p.exists():
                    continue
                run = json.loads(p.read_text())
                runs[(order, arm, side)] = run
                files[str(p)] = srv.sha256(p)
                instr = run.get("answer_instruction")
                if instr is None:
                    raise SystemExit(f"{p}: no answer instruction recorded")
                instructions.setdefault(order, instr)
                if instructions[order] != instr:
                    raise SystemExit(f"{p}: instruction {instr!r} differs from {instructions[order]!r}")
    if not runs:
        raise SystemExit("no condition files found")
    ids_ref = None
    for key, run in runs.items():
        ids = [r["case_id"] for r in run["per_case"]]
        if ids_ref is None:
            ids_ref = ids
        elif ids != ids_ref:
            raise SystemExit(f"{key}: case order differs from the first condition")
    for order, text in instructions.items():
        if text != EXPECTED_INSTRUCTION[order]:
            print(f"WARNING: {order} order instruction is {text!r}, expected "
                  f"{EXPECTED_INSTRUCTION[order]!r}", flush=True)
    return runs, files, ids_ref, instructions


def order_agreement(rev: dict, dft: dict, truth: np.ndarray, boot: srv.ClusterBoot) -> dict:
    """Reversed against default order on the same cases, one (arm, side)."""
    both = (rev["gen"] != None) & (dft["gen"] != None)  # noqa: E711
    out: dict = {"n_both_scoreable": int(both.sum())}
    for name, key in (("readout", "readout"), ("family", "family")):
        same = (rev[key] == dft[key]).astype(float)
        yes_r = (rev[key] == "yes").astype(float)
        yes_d = (dft[key] == "yes").astype(float)
        out[f"{name}_same_answer"] = srv.mean(same)
        out[f"{name}_same_answer_ci95"] = boot.mean_ci(same)
        out[f"{name}_n_changed"] = int((same == 0).sum())
        out[f"{name}_yes_rate_reversed"] = srv.mean(yes_r)
        out[f"{name}_yes_rate_default"] = srv.mean(yes_d)
        ci = boot.mean_ci(yes_r - yes_d)
        out[f"{name}_yes_rate_reversed_minus_default"] = srv.mean(yes_r - yes_d)
        out[f"{name}_yes_rate_reversed_minus_default_ci95"] = ci
        out[f"{name}_yes_rate_significant"] = not (ci[0] <= 0.0 <= ci[1])
        ba_diff = srv.balanced_accuracy(rev[key], truth) - srv.balanced_accuracy(dft[key], truth)
        ci_ba = boot.ci(lambda a, b, t: srv.balanced_accuracy(a, t) - srv.balanced_accuracy(b, t),
                        rev[key], dft[key], truth)
        out[f"{name}_balanced_accuracy_reversed_minus_default"] = float(ba_diff)
        out[f"{name}_balanced_accuracy_reversed_minus_default_ci95"] = ci_ba
        out[f"{name}_balanced_accuracy_significant"] = not (ci_ba[0] <= 0.0 <= ci_ba[1])
    same_g = ((rev["gen"] == dft["gen"]) & both).astype(float)
    yes_rg = ((rev["gen"] == "yes") & both).astype(float)
    yes_dg = ((dft["gen"] == "yes") & both).astype(float)
    out["generated_same_answer"] = float(same_g.sum() / both.sum()) if both.any() else float("nan")
    out["generated_same_answer_ci95"] = boot.ratio_ci(same_g, both)
    out["generated_n_changed"] = int((both & (same_g == 0)).sum())
    out["generated_yes_rate_reversed"] = float(yes_rg.sum() / both.sum()) if both.any() else float("nan")
    out["generated_yes_rate_default"] = float(yes_dg.sum() / both.sum()) if both.any() else float("nan")
    ci_g = boot.ratio_ci(yes_rg - yes_dg, both)
    out["generated_yes_rate_reversed_minus_default"] = (
        float((yes_rg - yes_dg).sum() / both.sum()) if both.any() else float("nan"))
    out["generated_yes_rate_reversed_minus_default_ci95"] = ci_g
    out["generated_yes_rate_significant"] = not (ci_g[0] <= 0.0 <= ci_g[1])
    ba_g = (srv.balanced_accuracy(rev["gen"][both], truth[both])
            - srv.balanced_accuracy(dft["gen"][both], truth[both]))
    ci_bag = boot.ci(lambda a, b, t, s: srv.balanced_accuracy(a[s], t[s]) - srv.balanced_accuracy(b[s], t[s]),
                     rev["gen"], dft["gen"], truth, both)
    out["generated_balanced_accuracy_reversed_minus_default"] = float(ba_g)
    out["generated_balanced_accuracy_reversed_minus_default_ci95"] = ci_bag
    out["generated_balanced_accuracy_significant"] = not (ci_bag[0] <= 0.0 <= ci_bag[1])
    # first-position mass moved between orders
    d_yes = rev["p_yes"] - dft["p_yes"]
    out["p_yes_family_reversed_minus_default"] = srv.mean(d_yes)
    out["p_yes_family_reversed_minus_default_ci95"] = boot.mean_ci(d_yes)
    return out


def difference_in_differences(rev_full: dict, rev_io: dict, dft_full: dict, dft_io: dict,
                              boot: srv.ClusterBoot) -> dict:
    """(full minus image_only) under the reversed order minus the same under the default order,
    per case. Same keys as srv.paired so srv.flatten can carry it."""
    both = rev_full["_both"] & rev_io["_both"] & dft_full["_both"] & dft_io["_both"]
    d_r = (rev_full["_flip_r"] - rev_io["_flip_r"]) - (dft_full["_flip_r"] - dft_io["_flip_r"])
    d_f = (rev_full["_flip_f"] - rev_io["_flip_f"]) - (dft_full["_flip_f"] - dft_io["_flip_f"])
    d_g = ((rev_full["_flip_g"] - rev_io["_flip_g"]) - (dft_full["_flip_g"] - dft_io["_flip_g"])) * both
    d_3 = (rev_full["_flip_3"] - rev_io["_flip_3"]) - (dft_full["_flip_3"] - dft_io["_flip_3"])
    ci_r, ci_f, ci_g, ci_3 = boot.mean_ci(d_r), boot.mean_ci(d_f), boot.ratio_ci(d_g, both), boot.mean_ci(d_3)
    return {
        "readout_difference": srv.mean(d_r), "readout_difference_ci95": ci_r,
        "readout_significant": not (ci_r[0] <= 0.0 <= ci_r[1]),
        "family_difference": srv.mean(d_f), "family_difference_ci95": ci_f,
        "family_significant": not (ci_f[0] <= 0.0 <= ci_f[1]),
        "n_both_scoreable": int(both.sum()),
        "generated_difference": float(d_g.sum() / both.sum()) if both.any() else float("nan"),
        "generated_difference_ci95": ci_g,
        "generated_significant": not (ci_g[0] <= 0.0 <= ci_g[1]),
        "generated_3way_difference": srv.mean(d_3), "generated_3way_difference_ci95": ci_3,
        "generated_3way_significant": not (ci_3[0] <= 0.0 <= ci_3[1]),
    }


def flatten(summary: dict) -> dict:
    flat = srv.flatten(summary)
    for name, s in summary["order_agreement"].items():
        for k, v in s.items():
            if k.endswith("_ci95"):
                flat[f"{name}_{k[:-5]}_ci95_low"], flat[f"{name}_{k[:-5]}_ci95_high"] = v
            else:
                flat[f"{name}_{k}"] = v
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in flat.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reversed-dir", type=Path, default=DEFAULT_REVERSED_DIR)
    ap.add_argument("--reversed-pattern", default="{arm}_{side}_instr_noyes.json")
    ap.add_argument("--default-dir", type=Path, default=DEFAULT_DEFAULT_DIR)
    ap.add_argument("--default-pattern", default="{arm}_{side}_instr.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-case", type=Path, default=None,
                    help="CSV of per-case readouts, parsed answers, family masses and top-1 ids "
                         "under both orders (no generated text, so it can be committed)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dirs = {"reversed": args.reversed_dir, "default": args.default_dir}
    patterns = {"reversed": args.reversed_pattern, "default": args.default_pattern}
    runs, files, ids, instructions = load(dirs, patterns)
    first = next(iter(runs.values()))
    pc0 = first["per_case"]
    groups = np.array([r["patient"] for r in pc0])
    truth = np.array([r["answer"] for r in pc0], dtype=object)
    truth_other = np.array([r["discordant_answer"] for r in pc0], dtype=object)
    gen_meta = first["generate"]
    family_ids = set(gen_meta["yes_family_ids"].values()) | set(gen_meta["no_family_ids"].values())
    boot = srv.ClusterBoot(groups, args.n_boot, args.seed)
    print(f"{len(ids)} cases, {boot.n_groups} patients, {len(runs)}/8 conditions present; "
          f"instructions {instructions}", flush=True)

    cols = {key: srv.columns(run, key[1]) for key, run in runs.items()}
    summary = {
        "experiment": "MIMIC-CXR answer order in the instruction (second external review, item 10)",
        "n_cases": len(ids), "n_patients": int(boot.n_groups),
        "n_boot": args.n_boot, "seed": args.seed, "bootstrap_unit": "patient (MIMIC subject id)",
        "readout_token_ids": gen_meta["readout_token_ids"],
        "yes_family_ids": gen_meta["yes_family_ids"], "no_family_ids": gen_meta["no_family_ids"],
        "generated_answer_rule": gen_meta["generated_answer_rule"],
        "max_new_tokens": gen_meta["max_new_tokens"],
        "answer_instruction": instructions,
        "prompt_templates": {f"{k[0]}_{k[1]}": run["prompt_templates"][k[1]] for k, run in runs.items()},
        "conditions": {}, "flips": {}, "paired_differences": {}, "order_agreement": {},
        "inputs": files, "missing_conditions": [],
    }
    for order in ORDERS:
        for arm in ARMS:
            for side in SIDES:
                key = (order, arm, side)
                if key not in cols:
                    summary["missing_conditions"].append("_".join(key))
                    continue
                s = srv.summarize_condition(cols[key], truth, truth_other, side, family_ids, boot)
                summary["conditions"]["_".join(key)] = s
                print(f"{'_'.join(key):32s} compliance={s['format_compliance']:.4f} "
                      f"agree_r={s['agreement_scoreable']:.4f} agree_f={s['agreement_family_vs_generated_scoreable']:.4f} "
                      f"p_yes={s['p_yes_family_mean']:.4f} p_no={s['p_no_family_mean']:.4f} "
                      f"BA_r={s['balanced_accuracy_readout']:.4f} BA_f={s['balanced_accuracy_family']:.4f} "
                      f"BA_g={s['balanced_accuracy_generated_scoreable']:.4f}", flush=True)
    fl: dict = {}
    for order in ORDERS:
        for arm in ARMS:
            kc, kd = (order, arm, "concordant"), (order, arm, "discordant")
            if kc in cols and kd in cols:
                name = f"{order}_{arm}"
                fl[name] = srv.flips(cols[kc], cols[kd], boot)
                f = fl[name]
                print(f"flips {name:20s} readout={f['flip_rate_readout']:.4f} "
                      f"CI={[round(x, 4) for x in f['flip_rate_readout_ci95']]} "
                      f"family={f['flip_rate_family']:.4f} "
                      f"CI={[round(x, 4) for x in f['flip_rate_family_ci95']]} "
                      f"generated={f['flip_rate_generated']:.4f} "
                      f"CI={[round(x, 4) for x in f['flip_rate_generated_ci95']]} "
                      f"(n_both={f['n_both_scoreable']})", flush=True)
    summary["flips"] = {k: srv.public(v) for k, v in fl.items()}
    pd = summary["paired_differences"]
    for order in ORDERS:
        a, b = f"{order}_full", f"{order}_image_only"
        if a in fl and b in fl:
            pd[f"report_present_minus_absent_{order}"] = srv.paired(fl[a], fl[b], boot)
    for arm in ARMS:
        a, b = f"reversed_{arm}", f"default_{arm}"
        if a in fl and b in fl:
            pd[f"{arm}_reversed_minus_default"] = srv.paired(fl[a], fl[b], boot)
    if all(k in fl for k in ("reversed_full", "reversed_image_only", "default_full", "default_image_only")):
        pd["report_presence_difference_reversed_minus_default"] = difference_in_differences(
            fl["reversed_full"], fl["reversed_image_only"], fl["default_full"], fl["default_image_only"], boot)
    for name, p in pd.items():
        print(f"paired {name:52s} readout={p['readout_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['readout_difference_ci95']]} "
              f"family={p['family_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['family_difference_ci95']]} "
              f"generated={p['generated_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['generated_difference_ci95']]}", flush=True)
    for arm in ARMS:
        for side in SIDES:
            kr, kd = ("reversed", arm, side), ("default", arm, side)
            if kr in cols and kd in cols:
                name = f"{arm}_{side}"
                o = order_agreement(cols[kr], cols[kd], truth, boot)
                summary["order_agreement"][name] = o
                print(f"order {name:24s} same_r={o['readout_same_answer']:.4f} "
                      f"same_f={o['family_same_answer']:.4f} same_g={o['generated_same_answer']:.4f} "
                      f"yes_rate_diff_r={o['readout_yes_rate_reversed_minus_default']:+.4f} "
                      f"CI={[round(x, 4) for x in o['readout_yes_rate_reversed_minus_default_ci95']]} "
                      f"yes_rate_diff_g={o['generated_yes_rate_reversed_minus_default']:+.4f} "
                      f"CI={[round(x, 4) for x in o['generated_yes_rate_reversed_minus_default_ci95']]} "
                      f"BA_diff_g={o['generated_balanced_accuracy_reversed_minus_default']:+.4f}", flush=True)
    if summary["missing_conditions"]:
        print("missing:", summary["missing_conditions"])
    summary["metrics_scalars"] = flatten(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")

    if args.per_case:
        keys = sorted(cols)
        header = ["case_id", "patient", "answer", "discordant_answer"]
        for k in keys:
            name = "_".join(k)
            header += [f"{name}_readout", f"{name}_family", f"{name}_gen", f"{name}_p_yes_family",
                       f"{name}_p_no_family", f"{name}_top1_id"]
        with args.per_case.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i, cid in enumerate(ids):
                row = [cid, groups[i], truth[i], truth_other[i]]
                for k in keys:
                    c = cols[k]
                    row += [c["readout"][i], c["family"][i], c["gen"][i] or "unscoreable", f"{c['p_yes'][i]:.6f}",
                            f"{c['p_no'][i]:.6f}", int(c["top1_id"][i])]
                w.writerow(row)
        print(f"wrote {args.per_case}")


if __name__ == "__main__":
    main()
