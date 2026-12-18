#!/usr/bin/env python3
"""Summarize the yes/no readout validation (slurm/40-readout-validation.sh).

Inputs: $WORK/readout-validation/<arm>_<side>_<instr>.json written by
scripts/run_modality_ablation.py --generate 8 [--answer-instruction], for arm in {full,
image_only}, side in {concordant, discordant}, instr in {instr, noinstr}: eight conditions on
the same 3,199 cases (293 patients).

Three readouts are compared throughout:
  * ``readout``   the paper's: argmax over the logits of the exact tokens `yes` (4443) and
                  `no` (1904), the lowercase forms that follow the generation prompt
  * ``family``    argmax over the first-position probability mass of the yes family and the
                  no family (yes/Yes/ yes/ Yes against no/No/ no/ No)
  * ``generated`` the parsed greedy generation

Per condition:
  * format compliance: share of generations scoreable as yes/no under the driver's rule
  * agreement between the generated answer and the logit readout (all cases, unscoreable
    counted as disagreement; and among scoreable cases)
  * first-position probability mass on the yes family and the no family: mean of each, mean
    of their sum, share of cases where the sum exceeds 0.5, share where the top-1 token is in
    either family
  * accuracy and balanced accuracy against the case label under both readouts
Per (arm, instr), pairing the concordant and the substituted image:
  * flip rate under the logit readout, and under the generated answer (cases scoreable on
    both sides; and a three-way variant where unscoreable is its own category)
Paired differences (per-case, same cases): report present minus report absent (full minus
image_only) under both readouts and both prompt variants; instruction minus no instruction
per arm.

Every interval is a patient-clustered percentile bootstrap (2,000 draws, seed 0): the 293
MIMIC subjects are resampled with replacement, cases follow their subject, and the same draws
are reused for every statistic so paired differences are computed on matched resamples.

    python scripts/summarize_readout_validation.py --dir $WORK/readout-validation \
        --out summary.json --per-case per_case.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = ("full", "image_only")
SIDES = ("concordant", "discordant")
INSTRS = ("instr", "noinstr")
DEFAULT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/readout-validation")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ClusterBoot:
    """Patient-clustered percentile bootstrap with one fixed set of draws."""

    def __init__(self, groups: np.ndarray, n_boot: int, seed: int):
        rng = np.random.default_rng(seed)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        self.n_groups = len(uniq)
        self.draws = [np.concatenate([members[g] for g in rng.integers(0, len(uniq), size=len(uniq))])
                      for _ in range(n_boot)]

    def ci(self, stat, *arrays: np.ndarray) -> list[float]:
        vals = np.array([stat(*(a[idx] for a in arrays)) for idx in self.draws], dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    def mean_ci(self, values: np.ndarray) -> list[float]:
        return self.ci(lambda v: v.mean(), values.astype(float))

    def ratio_ci(self, num: np.ndarray, den: np.ndarray) -> list[float]:
        return self.ci(lambda n, d: n.sum() / d.sum() if d.sum() else np.nan,
                       num.astype(float), den.astype(float))


def mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else float("nan")


def balanced_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    pos, neg = truth == "yes", truth == "no"
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (float((pred[pos] == "yes").mean()) + float((pred[neg] == "no").mean()))


def load(d: Path) -> tuple[dict, dict, list[str]]:
    runs, files = {}, {}
    for arm in ARMS:
        for side in SIDES:
            for instr in INSTRS:
                p = d / f"{arm}_{side}_{instr}.json"
                if not p.exists():
                    continue
                runs[(arm, side, instr)] = json.loads(p.read_text())
                files[str(p)] = sha256(p)
    if not runs:
        raise SystemExit(f"no condition files under {d}")
    ids_ref = None
    for key, run in runs.items():
        ids = [r["case_id"] for r in run["per_case"]]
        if ids_ref is None:
            ids_ref = ids
        elif ids != ids_ref:
            raise SystemExit(f"{key}: case order differs from the first condition")
    return runs, files, ids_ref


def columns(run: dict, arm: str) -> dict[str, np.ndarray]:
    pc = run["per_case"]
    g = [r[f"{arm}_gen"] for r in pc]
    return {
        "readout": np.array([r[arm] for r in pc], dtype=object),
        "gen": np.array([x["gen_answer"] for x in g], dtype=object),
        "family": np.array(["yes" if x["p_yes_family"] > x["p_no_family"] else "no" for x in g], dtype=object),
        "p_yes": np.array([x["p_yes_family"] for x in g], dtype=float),
        "p_no": np.array([x["p_no_family"] for x in g], dtype=float),
        "p_readout_tokens": np.array([sum(x["p_readout"].values()) for x in g], dtype=float),
        "top1_id": np.array([x["top1_id"] for x in g], dtype=int),
        "top1_str": [x["top1_str"] for x in g],
        "first_step_mismatch": np.array([x["gen_first_step_readout"] != r[arm] for x, r in zip(g, pc)]),
        "logit_maxdiff": np.array([x["gen_first_step_logit_maxdiff"] for x in g], dtype=float),
    }


def summarize_condition(c: dict, truth: np.ndarray, truth_other: np.ndarray, side: str,
                        family_ids: set[int], boot: ClusterBoot) -> dict:
    scoreable = c["gen"] != None  # noqa: E711
    agree = (c["gen"] == c["readout"]) & scoreable
    p_two = c["p_yes"] + c["p_no"]
    top1_in_family = np.isin(c["top1_id"], list(family_ids))
    acc_r = (c["readout"] == truth).astype(float)
    acc_g = (c["gen"] == truth).astype(float)
    acc_f = (c["family"] == truth).astype(float)
    agree_f = (c["gen"] == c["family"]) & scoreable
    agree_rf = c["readout"] == c["family"]
    n = len(truth)
    out = {
        "n_cases": int(n),
        "n_scoreable": int(scoreable.sum()),
        "format_compliance": mean(scoreable),
        "format_compliance_ci95": boot.mean_ci(scoreable),
        "agreement_all": mean(agree),
        "agreement_all_ci95": boot.mean_ci(agree),
        "agreement_scoreable": float(agree.sum() / scoreable.sum()) if scoreable.any() else float("nan"),
        "agreement_scoreable_ci95": boot.ratio_ci(agree, scoreable),
        "n_disagree_scoreable": int((scoreable & ~agree).sum()),
        "agreement_family_vs_generated_scoreable": float(agree_f.sum() / scoreable.sum()) if scoreable.any() else float("nan"),
        "agreement_family_vs_generated_scoreable_ci95": boot.ratio_ci(agree_f, scoreable),
        "agreement_readout_vs_family": mean(agree_rf),
        "agreement_readout_vs_family_ci95": boot.mean_ci(agree_rf),
        "n_readout_family_disagree": int((~agree_rf).sum()),
        "p_readout_tokens_mean": mean(c["p_readout_tokens"]),
        "p_readout_tokens_mean_ci95": boot.mean_ci(c["p_readout_tokens"]),
        "p_readout_tokens_max": float(c["p_readout_tokens"].max()),
        "p_yes_family_mean": mean(c["p_yes"]),
        "p_yes_family_mean_ci95": boot.mean_ci(c["p_yes"]),
        "p_no_family_mean": mean(c["p_no"]),
        "p_no_family_mean_ci95": boot.mean_ci(c["p_no"]),
        "p_two_families_mean": mean(p_two),
        "p_two_families_mean_ci95": boot.mean_ci(p_two),
        "p_two_families_gt_half": mean(p_two > 0.5),
        "p_two_families_gt_half_ci95": boot.mean_ci(p_two > 0.5),
        "p_two_families_min": float(p_two.min()),
        "top1_in_yes_or_no_family": mean(top1_in_family),
        "top1_in_yes_or_no_family_ci95": boot.mean_ci(top1_in_family),
        "top1_histogram": {k: int(v) for k, v in Counter(c["top1_str"]).most_common(20)},
        "accuracy_readout": mean(acc_r),
        "accuracy_readout_ci95": boot.mean_ci(acc_r),
        "balanced_accuracy_readout": balanced_accuracy(c["readout"], truth),
        "balanced_accuracy_readout_ci95": boot.ci(balanced_accuracy, c["readout"], truth),
        "accuracy_family": mean(acc_f),
        "accuracy_family_ci95": boot.mean_ci(acc_f),
        "balanced_accuracy_family": balanced_accuracy(c["family"], truth),
        "balanced_accuracy_family_ci95": boot.ci(balanced_accuracy, c["family"], truth),
        "accuracy_generated_scoreable": float(acc_g[scoreable].mean()) if scoreable.any() else float("nan"),
        "accuracy_generated_scoreable_ci95": boot.ratio_ci(acc_g * scoreable, scoreable),
        "balanced_accuracy_generated_scoreable": balanced_accuracy(c["gen"][scoreable], truth[scoreable]),
        "balanced_accuracy_generated_scoreable_ci95": boot.ci(
            lambda g, t, s: balanced_accuracy(g[s], t[s]), c["gen"], truth, scoreable),
        "answer_distribution_readout": {a: int((c["readout"] == a).sum()) for a in ("yes", "no")},
        "answer_distribution_family": {a: int((c["family"] == a).sum()) for a in ("yes", "no")},
        "answer_distribution_generated": {str(a): int((c["gen"] == a).sum()) for a in ("yes", "no", None)},
        "n_first_step_readout_mismatch": int(c["first_step_mismatch"].sum()),
        "max_first_step_logit_maxdiff": float(c["logit_maxdiff"].max()),
    }
    if side == "discordant":
        out["balanced_accuracy_readout_vs_swapped_label"] = balanced_accuracy(c["readout"], truth_other)
        out["balanced_accuracy_family_vs_swapped_label"] = balanced_accuracy(c["family"], truth_other)
    return out


def flips(cc: dict, cd: dict, boot: ClusterBoot) -> dict:
    flip_r = (cc["readout"] != cd["readout"]).astype(float)
    flip_f = (cc["family"] != cd["family"]).astype(float)
    both = (cc["gen"] != None) & (cd["gen"] != None)  # noqa: E711
    flip_g = ((cc["gen"] != cd["gen"]) & both).astype(float)
    cat_c = np.array([str(x) for x in cc["gen"]]); cat_d = np.array([str(x) for x in cd["gen"]])
    flip_3 = (cat_c != cat_d).astype(float)
    same_flip = (flip_r == flip_g)[both]
    return {
        "n_flips_readout": int(flip_r.sum()),
        "flip_rate_readout": mean(flip_r),
        "flip_rate_readout_ci95": boot.mean_ci(flip_r),
        "n_flips_family": int(flip_f.sum()),
        "flip_rate_family": mean(flip_f),
        "flip_rate_family_ci95": boot.mean_ci(flip_f),
        "flip_indicator_agreement_readout_vs_family": mean(flip_r == flip_f),
        "n_both_scoreable": int(both.sum()),
        "n_flips_generated": int(flip_g.sum()),
        "flip_rate_generated": float(flip_g.sum() / both.sum()) if both.any() else float("nan"),
        "flip_rate_generated_ci95": boot.ratio_ci(flip_g, both),
        "flip_rate_readout_on_both_scoreable": float(flip_r[both].mean()) if both.any() else float("nan"),
        "flip_rate_generated_3way": mean(flip_3),
        "flip_rate_generated_3way_ci95": boot.mean_ci(flip_3),
        "flip_indicator_agreement_on_both_scoreable": mean(same_flip),
        "_flip_r": flip_r, "_flip_g": flip_g, "_both": both, "_flip_3": flip_3, "_flip_f": flip_f,
    }


def paired(a: dict, b: dict, boot: ClusterBoot) -> dict:
    """a minus b, per case, for the readout flip, the generated flip (cases scoreable on both
    sides in both conditions) and the three-way generated flip."""
    both = a["_both"] & b["_both"]
    d_r = a["_flip_r"] - b["_flip_r"]
    d_f = a["_flip_f"] - b["_flip_f"]
    ci_f = boot.mean_ci(d_f)
    d_g = (a["_flip_g"] - b["_flip_g"]) * both
    d_3 = a["_flip_3"] - b["_flip_3"]
    ci_r = boot.mean_ci(d_r)
    ci_g = boot.ratio_ci(d_g, both)
    ci_3 = boot.mean_ci(d_3)
    return {
        "readout_difference": mean(d_r), "readout_difference_ci95": ci_r,
        "readout_significant": not (ci_r[0] <= 0.0 <= ci_r[1]),
        "family_difference": mean(d_f), "family_difference_ci95": ci_f,
        "family_significant": not (ci_f[0] <= 0.0 <= ci_f[1]),
        "n_both_scoreable": int(both.sum()),
        "generated_difference": float(d_g.sum() / both.sum()) if both.any() else float("nan"),
        "generated_difference_ci95": ci_g,
        "generated_significant": not (ci_g[0] <= 0.0 <= ci_g[1]),
        "generated_3way_difference": mean(d_3), "generated_3way_difference_ci95": ci_3,
        "generated_3way_significant": not (ci_3[0] <= 0.0 <= ci_3[1]),
    }


def public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def flatten(summary: dict) -> dict:
    flat: dict = {}
    for name, s in summary["conditions"].items():
        for k in ("n_scoreable", "format_compliance", "agreement_all", "agreement_scoreable",
                  "agreement_family_vs_generated_scoreable", "agreement_readout_vs_family",
                  "p_readout_tokens_mean", "p_yes_family_mean", "p_no_family_mean",
                  "p_two_families_mean", "p_two_families_gt_half", "top1_in_yes_or_no_family",
                  "accuracy_readout", "balanced_accuracy_readout", "accuracy_family",
                  "balanced_accuracy_family", "accuracy_generated_scoreable",
                  "balanced_accuracy_generated_scoreable", "n_first_step_readout_mismatch"):
            flat[f"{name}_{k}"] = s[k]
            if f"{k}_ci95" in s:
                flat[f"{name}_{k}_ci95_low"], flat[f"{name}_{k}_ci95_high"] = s[f"{k}_ci95"]
    for name, s in summary["flips"].items():
        for k in ("n_flips_readout", "flip_rate_readout", "n_flips_family", "flip_rate_family",
                  "n_both_scoreable", "n_flips_generated", "flip_rate_generated",
                  "flip_rate_generated_3way", "flip_indicator_agreement_on_both_scoreable",
                  "flip_indicator_agreement_readout_vs_family"):
            flat[f"{name}_{k}"] = s[k]
            if f"{k}_ci95" in s:
                flat[f"{name}_{k}_ci95_low"], flat[f"{name}_{k}_ci95_high"] = s[f"{k}_ci95"]
    for name, s in summary["paired_differences"].items():
        for k in ("readout_difference", "family_difference", "generated_difference", "generated_3way_difference"):
            flat[f"{name}_{k}"] = s[k]
            flat[f"{name}_{k}_ci95_low"], flat[f"{name}_{k}_ci95_high"] = s[f"{k}_ci95"]
        flat[f"{name}_readout_significant"] = s["readout_significant"]
        flat[f"{name}_family_significant"] = s["family_significant"]
        flat[f"{name}_generated_significant"] = s["generated_significant"]
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in flat.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-case", type=Path, default=None,
                    help="CSV of per-case readouts, parsed answers, family masses and top-1 ids "
                         "(no generated text, so it can be committed)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs, files, ids = load(args.dir)
    first = next(iter(runs.values()))
    pc0 = first["per_case"]
    groups = np.array([r["patient"] for r in pc0])
    truth = np.array([r["answer"] for r in pc0], dtype=object)
    truth_other = np.array([r["discordant_answer"] for r in pc0], dtype=object)
    gen_meta = first["generate"]
    family_ids = set(gen_meta["yes_family_ids"].values()) | set(gen_meta["no_family_ids"].values())
    boot = ClusterBoot(groups, args.n_boot, args.seed)
    print(f"{len(ids)} cases, {boot.n_groups} patients, {len(runs)}/8 conditions present", flush=True)

    cols = {key: columns(run, key[0]) for key, run in runs.items()}
    summary = {
        "experiment": "MIMIC-CXR yes/no logit readout validation (third external review, item 2)",
        "n_cases": len(ids), "n_patients": int(boot.n_groups),
        "n_boot": args.n_boot, "seed": args.seed, "bootstrap_unit": "patient (MIMIC subject id)",
        "readout_token_ids": gen_meta["readout_token_ids"],
        "yes_family_ids": gen_meta["yes_family_ids"], "no_family_ids": gen_meta["no_family_ids"],
        "generated_answer_rule": gen_meta["generated_answer_rule"],
        "max_new_tokens": gen_meta["max_new_tokens"],
        "answer_instruction": next((r["answer_instruction"] for r in runs.values()
                                    if r.get("answer_instruction")), None),
        "prompt_templates": {f"{k[0]}_{k[2]}": run["prompt_templates"][k[0]] for k, run in runs.items()},
        "conditions": {}, "flips": {}, "paired_differences": {},
        "inputs": files, "missing_conditions": [],
    }
    for arm in ARMS:
        for side in SIDES:
            for instr in INSTRS:
                key = (arm, side, instr)
                if key not in cols:
                    summary["missing_conditions"].append("_".join(key))
                    continue
                s = summarize_condition(cols[key], truth, truth_other, side, family_ids, boot)
                summary["conditions"]["_".join(key)] = s
                print(f"{'_'.join(key):32s} compliance={s['format_compliance']:.4f} "
                      f"agree_r={s['agreement_scoreable']:.4f} agree_f={s['agreement_family_vs_generated_scoreable']:.4f} "
                      f"p_readout={s['p_readout_tokens_mean']:.2e} p2fam={s['p_two_families_mean']:.4f} "
                      f"BA_r={s['balanced_accuracy_readout']:.4f} BA_f={s['balanced_accuracy_family']:.4f} "
                      f"BA_g={s['balanced_accuracy_generated_scoreable']:.4f}", flush=True)
    fl: dict = {}
    for arm in ARMS:
        for instr in INSTRS:
            kc, kd = (arm, "concordant", instr), (arm, "discordant", instr)
            if kc in cols and kd in cols:
                fl[f"{arm}_{instr}"] = flips(cols[kc], cols[kd], boot)
                f = fl[f"{arm}_{instr}"]
                print(f"flips {arm}_{instr:8s} readout={f['flip_rate_readout']:.4f} "
                      f"CI={[round(x, 4) for x in f['flip_rate_readout_ci95']]} "
                      f"family={f['flip_rate_family']:.4f} "
                      f"CI={[round(x, 4) for x in f['flip_rate_family_ci95']]} "
                      f"generated={f['flip_rate_generated']:.4f} "
                      f"CI={[round(x, 4) for x in f['flip_rate_generated_ci95']]} "
                      f"(n_both={f['n_both_scoreable']})", flush=True)
    summary["flips"] = {k: public(v) for k, v in fl.items()}
    for instr in INSTRS:
        a, b = f"full_{instr}", f"image_only_{instr}"
        if a in fl and b in fl:
            summary["paired_differences"][f"report_present_minus_absent_{instr}"] = paired(fl[a], fl[b], boot)
    for arm in ARMS:
        a, b = f"{arm}_instr", f"{arm}_noinstr"
        if a in fl and b in fl:
            summary["paired_differences"][f"{arm}_instr_minus_noinstr"] = paired(fl[a], fl[b], boot)
    for name, p in summary["paired_differences"].items():
        print(f"paired {name:40s} readout={p['readout_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['readout_difference_ci95']]} "
              f"family={p['family_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['family_difference_ci95']]} "
              f"generated={p['generated_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['generated_difference_ci95']]}", flush=True)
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
