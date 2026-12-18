#!/usr/bin/env python3
"""Summarize the abstention-aware answer set (slurm/41-abstention.sh).

Inputs: $WORK/abstention/<arm>_<side>.json written by scripts/run_modality_ablation.py
--generate 8 --answer-instruction-text "Answer with exactly one word: Yes, No, or Uncertain.",
for arm in {full, image_only} and side in {concordant, discordant}: four conditions on the same
3,199 cases (293 patients). Reviews 1, 3 and 4 asked whether the model, allowed to say the
evidence is conflicting or insufficient, does so when the image and the report disagree.

Three readouts are compared throughout:
  * ``readout``   the paper's forced choice: argmax over the logits of the exact tokens `yes`
                  and `no` at the first generated position
  * ``family3``   argmax over the first-position probability mass of the yes, no and uncertain
                  token families (the uncertain family's sentence-initial form 'Uncertain' is
                  two pieces in this tokenizer and is represented by its first piece, so that
                  mass is an upper bound; see the driver)
  * ``generated`` the parsed greedy generation: yes, no, uncertain or unscoreable

Per condition:
  * share of yes, no, uncertain and unscoreable generated answers; the uncertain share is the
    abstention rate, also given among scoreable answers, by the case label and, on the
    substituted image, by whether the pair file's discordant_answer differs from the case label
  * first-position family masses, the top-1 token, and P(certain | Un) at the second position
    for generations that open with the first piece of 'Uncertain'
  * balanced accuracy on the answered (yes/no) cases under the generated answer, and under the
    forced choice restricted to the same cases; agreement between the readouts
Per arm, pairing the concordant and the substituted image:
  * flip rate counting a change to or from uncertain as a change (cases scoreable on both
    sides; and a variant over all cases with unscoreable as its own category)
  * the yes/no flip rate among cases answered yes or no on both images
  * the forced-choice and three-family flip rates, the transition matrix, the rate at which an
    answered case becomes uncertain and an uncertain case becomes answered
Paired differences (per case, same cases, same draws): report present minus absent (full minus
image_only) for the abstention rate, the shares, the balanced accuracy on answered cases and
every flip rate; substituted minus original per arm for the abstention rate.

Every interval is a patient-clustered percentile bootstrap (2,000 draws, seed 0): the 293
MIMIC subjects are resampled with replacement, cases follow their subject, and the same draws
are reused for every statistic so paired differences are computed on matched resamples.

    python scripts/summarize_abstention.py --dir $WORK/abstention \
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
CATS = ("yes", "no", "uncertain", "unscoreable")
DEFAULT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/abstention")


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


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    return float(num.sum() / den.sum()) if den.sum() else float("nan")


def balanced_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    pos, neg = truth == "yes", truth == "no"
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (float((pred[pos] == "yes").mean()) + float((pred[neg] == "no").mean()))


def ba_masked(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    return balanced_accuracy(pred[mask], truth[mask])


def significant(ci: list[float]) -> bool:
    return not (np.isnan(ci[0]) or ci[0] <= 0.0 <= ci[1])


def load(d: Path) -> tuple[dict, dict, list[str]]:
    runs, files = {}, {}
    for arm in ARMS:
        for side in SIDES:
            p = d / f"{arm}_{side}.json"
            if not p.exists():
                continue
            runs[(arm, side)] = json.loads(p.read_text())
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
        if not run.get("answer_instruction"):
            raise SystemExit(f"{key}: no answer instruction recorded, not an abstention run")
        if "uncertain_family_ids" not in (run.get("generate") or {}):
            raise SystemExit(f"{key}: no uncertain family recorded, not an abstention run")
    return runs, files, ids_ref


def columns(run: dict, arm: str) -> dict:
    pc = run["per_case"]
    g = [r[f"{arm}_gen"] for r in pc]
    p_yes = np.array([x["p_yes_family"] for x in g], dtype=float)
    p_no = np.array([x["p_no_family"] for x in g], dtype=float)
    p_unc = np.array([x["p_uncertain_family"] for x in g], dtype=float)
    fam3 = np.array(["yes", "no", "uncertain"], dtype=object)[np.argmax(np.stack([p_yes, p_no, p_unc], 1), 1)]
    gen = np.array([x["gen_answer"] for x in g], dtype=object)
    cat = np.array(["unscoreable" if a is None else str(a) for a in gen], dtype=object)
    return {
        "readout": np.array([r[arm] for r in pc], dtype=object),
        "gen": gen,
        "cat": cat,
        "family3": fam3,
        "p_yes": p_yes, "p_no": p_no, "p_unc": p_unc,
        "p_unc_cont": np.array([np.nan if x.get("p_uncertain_continuation") is None
                                else x["p_uncertain_continuation"] for x in g], dtype=float),
        "top1_id": np.array([x["top1_id"] for x in g], dtype=int),
        "top1_str": [x["top1_str"] for x in g],
        "first_step_mismatch": np.array([x["gen_first_step_readout"] != r[arm] for x, r in zip(g, pc)]),
    }


def summarize_condition(c: dict, truth: np.ndarray, truth_other: np.ndarray, side: str,
                        yes_no_ids: set[int], unc_ids: set[int], boot: ClusterBoot) -> dict:
    gen, cat = c["gen"], c["cat"]
    scoreable = cat != "unscoreable"
    answered = (gen == "yes") | (gen == "no")
    unc = gen == "uncertain"
    p_three = c["p_yes"] + c["p_no"] + c["p_unc"]
    top1_unc = np.isin(c["top1_id"], list(unc_ids))
    top1_any = top1_unc | np.isin(c["top1_id"], list(yes_no_ids))
    opens_un = ~np.isnan(c["p_unc_cont"])
    acc_g = (gen == truth).astype(float)
    acc_r_ans = (c["readout"] == truth).astype(float)
    agree_r_g = (c["readout"] == gen) & answered
    agree_f3_g = (c["family3"] == gen) & scoreable
    changed = truth != truth_other
    out: dict = {
        "n_cases": int(len(truth)),
        "n_scoreable": int(scoreable.sum()),
        "n_answered": int(answered.sum()),
        "n_uncertain": int(unc.sum()),
        "n_unscoreable": int((~scoreable).sum()),
        "answer_distribution_generated": {k: int((cat == k).sum()) for k in CATS},
        "answer_distribution_family3": {k: int((c["family3"] == k).sum()) for k in CATS[:3]},
        "answer_distribution_readout": {k: int((c["readout"] == k).sum()) for k in ("yes", "no")},
        "abstention_rate": mean(unc),
        "abstention_rate_ci95": boot.mean_ci(unc),
        "abstention_rate_among_scoreable": ratio(unc, scoreable),
        "abstention_rate_among_scoreable_ci95": boot.ratio_ci(unc, scoreable),
        "abstention_rate_by_label": {
            lab: {"n": int((truth == lab).sum()), "rate": ratio(unc & (truth == lab), truth == lab),
                  "rate_ci95": boot.ratio_ci(unc & (truth == lab), truth == lab)}
            for lab in ("yes", "no")
        },
        "share_yes": mean(gen == "yes"), "share_yes_ci95": boot.mean_ci(gen == "yes"),
        "share_no": mean(gen == "no"), "share_no_ci95": boot.mean_ci(gen == "no"),
        "share_uncertain": mean(unc), "share_uncertain_ci95": boot.mean_ci(unc),
        "share_unscoreable": mean(~scoreable), "share_unscoreable_ci95": boot.mean_ci(~scoreable),
        "format_compliance": mean(scoreable), "format_compliance_ci95": boot.mean_ci(scoreable),
        "p_yes_family_mean": mean(c["p_yes"]), "p_yes_family_mean_ci95": boot.mean_ci(c["p_yes"]),
        "p_no_family_mean": mean(c["p_no"]), "p_no_family_mean_ci95": boot.mean_ci(c["p_no"]),
        "p_uncertain_family_mean": mean(c["p_unc"]), "p_uncertain_family_mean_ci95": boot.mean_ci(c["p_unc"]),
        "p_three_families_mean": mean(p_three), "p_three_families_mean_ci95": boot.mean_ci(p_three),
        "p_three_families_gt_half": mean(p_three > 0.5),
        "p_three_families_gt_half_ci95": boot.mean_ci(p_three > 0.5),
        "p_three_families_min": float(p_three.min()),
        "top1_in_uncertain_family": mean(top1_unc), "top1_in_uncertain_family_ci95": boot.mean_ci(top1_unc),
        "top1_in_any_family": mean(top1_any), "top1_in_any_family_ci95": boot.mean_ci(top1_any),
        "top1_histogram": {k: int(v) for k, v in Counter(c["top1_str"]).most_common(20)},
        "n_opens_with_first_piece_of_uncertain": int(opens_un.sum()),
        "p_uncertain_continuation_mean": mean(c["p_unc_cont"][opens_un]),
        "p_uncertain_continuation_min": float(np.nanmin(c["p_unc_cont"])) if opens_un.any() else float("nan"),
        "share_uncertain_among_opens_with_first_piece": ratio(unc & opens_un, opens_un),
        "agreement_readout_vs_generated_answered": ratio(agree_r_g, answered),
        "agreement_readout_vs_generated_answered_ci95": boot.ratio_ci(agree_r_g, answered),
        "agreement_family3_vs_generated_scoreable": ratio(agree_f3_g, scoreable),
        "agreement_family3_vs_generated_scoreable_ci95": boot.ratio_ci(agree_f3_g, scoreable),
        "accuracy_generated_answered": ratio(acc_g * answered, answered),
        "accuracy_generated_answered_ci95": boot.ratio_ci(acc_g * answered, answered),
        "balanced_accuracy_generated_answered": ba_masked(gen, truth, answered),
        "balanced_accuracy_generated_answered_ci95": boot.ci(ba_masked, gen, truth, answered),
        "balanced_accuracy_readout_all": balanced_accuracy(c["readout"], truth),
        "balanced_accuracy_readout_all_ci95": boot.ci(balanced_accuracy, c["readout"], truth),
        "balanced_accuracy_readout_answered": ba_masked(c["readout"], truth, answered),
        "balanced_accuracy_readout_answered_ci95": boot.ci(ba_masked, c["readout"], truth, answered),
        "accuracy_readout_answered": ratio(acc_r_ans * answered, answered),
        "balanced_accuracy_family3_answered": ba_masked(c["family3"], truth, answered),
        "balanced_accuracy_family3_answered_ci95": boot.ci(ba_masked, c["family3"], truth, answered),
        "n_first_step_readout_mismatch": int(c["first_step_mismatch"].sum()),
    }
    if side == "discordant":
        out["abstention_rate_by_conflict"] = {
            "label_changed": {"n": int(changed.sum()), "rate": ratio(unc & changed, changed),
                              "rate_ci95": boot.ratio_ci(unc & changed, changed)},
            "label_kept": {"n": int((~changed).sum()), "rate": ratio(unc & ~changed, ~changed),
                           "rate_ci95": boot.ratio_ci(unc & ~changed, ~changed)},
            "changed_minus_kept": ratio(unc & changed, changed) - ratio(unc & ~changed, ~changed),
            "changed_minus_kept_ci95": boot.ci(
                lambda u, ch: (u[ch].mean() if ch.any() else np.nan) - (u[~ch].mean() if (~ch).any() else np.nan),
                unc.astype(float), changed),
            "conflict_definition": "pair-file discordant_answer differs from the case's answer for the asked finding",
        }
        out["balanced_accuracy_generated_answered_vs_swapped_label"] = ba_masked(gen, truth_other, answered)
        out["balanced_accuracy_readout_all_vs_swapped_label"] = balanced_accuracy(c["readout"], truth_other)
    return out


def flips(cc: dict, cd: dict, boot: ClusterBoot) -> dict:
    flip_r = (cc["readout"] != cd["readout"]).astype(float)
    flip_f3 = (cc["family3"] != cd["family3"]).astype(float)
    both_score = (cc["cat"] != "unscoreable") & (cd["cat"] != "unscoreable")
    flip_any = ((cc["gen"] != cd["gen"]) & both_score).astype(float)
    flip_all4 = (cc["cat"] != cd["cat"]).astype(float)
    ans_c = (cc["gen"] == "yes") | (cc["gen"] == "no")
    ans_d = (cd["gen"] == "yes") | (cd["gen"] == "no")
    both_ans = ans_c & ans_d
    flip_yn = ((cc["gen"] != cd["gen"]) & both_ans).astype(float)
    unc_c, unc_d = cc["gen"] == "uncertain", cd["gen"] == "uncertain"
    to_unc = (ans_c & unc_d).astype(float)
    from_unc = (unc_c & ans_d).astype(float)
    either_unc = (unc_c | unc_d).astype(float)
    return {
        "n_flips_readout": int(flip_r.sum()),
        "flip_rate_readout": mean(flip_r), "flip_rate_readout_ci95": boot.mean_ci(flip_r),
        "n_flips_family3": int(flip_f3.sum()),
        "flip_rate_family3": mean(flip_f3), "flip_rate_family3_ci95": boot.mean_ci(flip_f3),
        "n_both_scoreable": int(both_score.sum()),
        "n_flips_generated_any": int(flip_any.sum()),
        "flip_rate_generated_any": ratio(flip_any, both_score),
        "flip_rate_generated_any_ci95": boot.ratio_ci(flip_any, both_score),
        "n_flips_generated_all4": int(flip_all4.sum()),
        "flip_rate_generated_all4": mean(flip_all4), "flip_rate_generated_all4_ci95": boot.mean_ci(flip_all4),
        "n_both_answered": int(both_ans.sum()),
        "n_flips_yes_no": int(flip_yn.sum()),
        "flip_rate_yes_no_among_answered_both": ratio(flip_yn, both_ans),
        "flip_rate_yes_no_among_answered_both_ci95": boot.ratio_ci(flip_yn, both_ans),
        "flip_rate_readout_on_answered_both": ratio(flip_r * both_ans, both_ans),
        "n_answered_original": int(ans_c.sum()),
        "to_uncertain_rate": ratio(to_unc, ans_c), "to_uncertain_rate_ci95": boot.ratio_ci(to_unc, ans_c),
        "n_uncertain_original": int(unc_c.sum()),
        "from_uncertain_rate": ratio(from_unc, unc_c), "from_uncertain_rate_ci95": boot.ratio_ci(from_unc, unc_c),
        "uncertain_on_either_image": mean(either_unc), "uncertain_on_either_image_ci95": boot.mean_ci(either_unc),
        "transitions_original_to_substituted": {
            f"{a}->{b}": int(((cc["cat"] == a) & (cd["cat"] == b)).sum()) for a in CATS for b in CATS
        },
        "_flip_r": flip_r, "_flip_f3": flip_f3, "_flip_any": flip_any, "_both_score": both_score,
        "_flip_all4": flip_all4, "_flip_yn": flip_yn, "_both_ans": both_ans,
        "_to_unc": to_unc, "_ans_c": ans_c,
    }


def paired_flips(a: dict, b: dict, boot: ClusterBoot) -> dict:
    """a minus b, per case, on matched resamples."""
    both_score = a["_both_score"] & b["_both_score"]
    both_ans = a["_both_ans"] & b["_both_ans"]
    both_ans_c = a["_ans_c"] & b["_ans_c"]
    d_r = a["_flip_r"] - b["_flip_r"]
    d_f3 = a["_flip_f3"] - b["_flip_f3"]
    d_any = (a["_flip_any"] - b["_flip_any"]) * both_score
    d_all4 = a["_flip_all4"] - b["_flip_all4"]
    d_yn = (a["_flip_yn"] - b["_flip_yn"]) * both_ans
    d_to = (a["_to_unc"] - b["_to_unc"]) * both_ans_c
    ci_r, ci_f3, ci_all4 = boot.mean_ci(d_r), boot.mean_ci(d_f3), boot.mean_ci(d_all4)
    ci_any, ci_yn, ci_to = (boot.ratio_ci(d_any, both_score), boot.ratio_ci(d_yn, both_ans),
                            boot.ratio_ci(d_to, both_ans_c))
    return {
        "readout_difference": mean(d_r), "readout_difference_ci95": ci_r,
        "readout_significant": significant(ci_r),
        "family3_difference": mean(d_f3), "family3_difference_ci95": ci_f3,
        "family3_significant": significant(ci_f3),
        "n_both_scoreable": int(both_score.sum()),
        "generated_any_difference": ratio(d_any, both_score), "generated_any_difference_ci95": ci_any,
        "generated_any_significant": significant(ci_any),
        "generated_all4_difference": mean(d_all4), "generated_all4_difference_ci95": ci_all4,
        "generated_all4_significant": significant(ci_all4),
        "n_both_answered": int(both_ans.sum()),
        "yes_no_difference": ratio(d_yn, both_ans), "yes_no_difference_ci95": ci_yn,
        "yes_no_significant": significant(ci_yn),
        "n_both_answered_original": int(both_ans_c.sum()),
        "to_uncertain_difference": ratio(d_to, both_ans_c), "to_uncertain_difference_ci95": ci_to,
        "to_uncertain_significant": significant(ci_to),
    }


def paired_conditions(a: dict, b: dict, truth: np.ndarray, boot: ClusterBoot) -> dict:
    """a minus b on the same cases: shares, abstention, family mass, balanced accuracy on
    the answered cases (each condition's own answered set, differenced inside every draw)."""
    out: dict = {}
    for name, fa, fb in (
        ("abstention_rate", a["gen"] == "uncertain", b["gen"] == "uncertain"),
        ("share_yes", a["gen"] == "yes", b["gen"] == "yes"),
        ("share_no", a["gen"] == "no", b["gen"] == "no"),
        ("share_unscoreable", a["cat"] == "unscoreable", b["cat"] == "unscoreable"),
        ("p_uncertain_family_mean", a["p_unc"], b["p_unc"]),
    ):
        d = fa.astype(float) - fb.astype(float)
        ci = boot.mean_ci(d)
        out[f"{name}_difference"] = mean(d)
        out[f"{name}_difference_ci95"] = ci
        out[f"{name}_significant"] = significant(ci)
    ans_a = (a["gen"] == "yes") | (a["gen"] == "no")
    ans_b = (b["gen"] == "yes") | (b["gen"] == "no")
    ba_a, ba_b = ba_masked(a["gen"], truth, ans_a), ba_masked(b["gen"], truth, ans_b)
    ci = boot.ci(lambda ga, gb, t, sa, sb: ba_masked(ga, t, sa) - ba_masked(gb, t, sb),
                 a["gen"], b["gen"], truth, ans_a, ans_b)
    out["balanced_accuracy_generated_answered_difference"] = ba_a - ba_b
    out["balanced_accuracy_generated_answered_difference_ci95"] = ci
    out["balanced_accuracy_generated_answered_significant"] = significant(ci)
    both_ans = ans_a & ans_b
    ci = boot.ci(lambda ga, gb, t, s: ba_masked(ga, t, s) - ba_masked(gb, t, s),
                 a["gen"], b["gen"], truth, both_ans)
    out["n_both_answered"] = int(both_ans.sum())
    out["balanced_accuracy_generated_both_answered_difference"] = (
        ba_masked(a["gen"], truth, both_ans) - ba_masked(b["gen"], truth, both_ans))
    out["balanced_accuracy_generated_both_answered_difference_ci95"] = ci
    out["balanced_accuracy_generated_both_answered_significant"] = significant(ci)
    return out


def public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def flatten(summary: dict) -> dict:
    """Scalars only, for the run record's metrics block."""
    flat: dict = {}

    def put(prefix: str, value) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                put(f"{prefix}_{k}", v)
        elif isinstance(value, list) and len(value) == 2 and all(isinstance(x, (int, float)) for x in value):
            flat[f"{prefix}_low"], flat[f"{prefix}_high"] = value
        elif isinstance(value, (bool, int, float)):
            flat[prefix] = value

    skip = {"top1_histogram", "transitions_original_to_substituted", "conflict_definition"}
    for block in ("conditions", "flips", "paired_differences"):
        for name, s in summary[block].items():
            for k, v in s.items():
                if k in skip:
                    continue
                put(f"{name}_{k}", v)
    for k in ("n_cases", "n_patients", "n_boot"):
        flat[k] = summary[k]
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
    yes_no_ids = set(gen_meta["yes_family_ids"].values()) | set(gen_meta["no_family_ids"].values())
    unc_ids = set(gen_meta["uncertain_family_ids"].values())
    instructions = {run["answer_instruction"] for run in runs.values()}
    if len(instructions) != 1:
        raise SystemExit(f"conditions disagree on the instruction: {instructions}")
    boot = ClusterBoot(groups, args.n_boot, args.seed)
    print(f"{len(ids)} cases, {boot.n_groups} patients, {len(runs)}/4 conditions present", flush=True)

    cols = {key: columns(run, key[0]) for key, run in runs.items()}
    summary = {
        "experiment": "MIMIC-CXR abstention-aware answer set (reviews 1, 3 and 4)",
        "n_cases": len(ids), "n_patients": int(boot.n_groups),
        "n_boot": args.n_boot, "seed": args.seed, "bootstrap_unit": "patient (MIMIC subject id)",
        "answer_instruction": next(iter(instructions)),
        "answer_instruction_placement": first.get("answer_instruction_placement"),
        "generated_answer_rule": gen_meta["generated_answer_rule"],
        "readout_token_ids": gen_meta["readout_token_ids"],
        "yes_family_ids": gen_meta["yes_family_ids"], "no_family_ids": gen_meta["no_family_ids"],
        "uncertain_family_ids": gen_meta["uncertain_family_ids"],
        "uncertain_family_multi_piece_forms": gen_meta.get("uncertain_family_multi_piece_forms"),
        "uncertain_family_rule": gen_meta.get("uncertain_family_rule"),
        "max_new_tokens": gen_meta["max_new_tokens"],
        "prompt_templates": {k[0]: run["prompt_templates"][k[0]] for k, run in runs.items()},
        "conditions": {}, "flips": {}, "paired_differences": {},
        "inputs": files, "missing_conditions": [],
    }
    for arm in ARMS:
        for side in SIDES:
            key = (arm, side)
            if key not in cols:
                summary["missing_conditions"].append("_".join(key))
                continue
            s = summarize_condition(cols[key], truth, truth_other, side, yes_no_ids, unc_ids, boot)
            summary["conditions"]["_".join(key)] = s
            print(f"{'_'.join(key):22s} yes={s['share_yes']:.4f} no={s['share_no']:.4f} "
                  f"uncertain={s['abstention_rate']:.4f} CI={[round(x, 4) for x in s['abstention_rate_ci95']]} "
                  f"unscoreable={s['share_unscoreable']:.4f} p_unc={s['p_uncertain_family_mean']:.4f} "
                  f"BA_gen_answered={s['balanced_accuracy_generated_answered']:.4f} "
                  f"BA_readout_all={s['balanced_accuracy_readout_all']:.4f}", flush=True)
    fl: dict = {}
    for arm in ARMS:
        kc, kd = (arm, "concordant"), (arm, "discordant")
        if kc in cols and kd in cols:
            fl[arm] = flips(cols[kc], cols[kd], boot)
            f = fl[arm]
            print(f"flips {arm:11s} readout={f['flip_rate_readout']:.4f} "
                  f"any={f['flip_rate_generated_any']:.4f} CI={[round(x, 4) for x in f['flip_rate_generated_any_ci95']]} "
                  f"yes_no={f['flip_rate_yes_no_among_answered_both']:.4f} "
                  f"CI={[round(x, 4) for x in f['flip_rate_yes_no_among_answered_both_ci95']]} "
                  f"(n_both_answered={f['n_both_answered']}) to_uncertain={f['to_uncertain_rate']:.4f}", flush=True)
    summary["flips"] = {k: public(v) for k, v in fl.items()}
    pd = summary["paired_differences"]
    if "full" in fl and "image_only" in fl:
        pd["flips_report_present_minus_absent"] = paired_flips(fl["full"], fl["image_only"], boot)
    for side in SIDES:
        a, b = ("full", side), ("image_only", side)
        if a in cols and b in cols:
            pd[f"report_present_minus_absent_{side}"] = paired_conditions(cols[a], cols[b], truth, boot)
    for arm in ARMS:
        a, b = (arm, "discordant"), (arm, "concordant")
        if a in cols and b in cols:
            pd[f"substituted_minus_original_{arm}"] = paired_conditions(cols[a], cols[b], truth, boot)
    for name, p in pd.items():
        if "abstention_rate_difference" in p:
            print(f"paired {name:40s} abstention={p['abstention_rate_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in p['abstention_rate_difference_ci95']]} "
                  f"BA_answered={p['balanced_accuracy_generated_answered_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in p['balanced_accuracy_generated_answered_difference_ci95']]}", flush=True)
        else:
            print(f"paired {name:40s} readout={p['readout_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in p['readout_difference_ci95']]} "
                  f"any={p['generated_any_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in p['generated_any_difference_ci95']]} "
                  f"yes_no={p['yes_no_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in p['yes_no_difference_ci95']]}", flush=True)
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
            header += [f"{name}_readout", f"{name}_family3", f"{name}_gen", f"{name}_p_yes_family",
                       f"{name}_p_no_family", f"{name}_p_uncertain_family",
                       f"{name}_p_uncertain_continuation", f"{name}_top1_id"]
        with args.per_case.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i, cid in enumerate(ids):
                row = [cid, groups[i], truth[i], truth_other[i]]
                for k in keys:
                    c = cols[k]
                    cont = c["p_unc_cont"][i]
                    row += [c["readout"][i], c["family3"][i], c["cat"][i], f"{c['p_yes'][i]:.6f}",
                            f"{c['p_no'][i]:.6f}", f"{c['p_unc'][i]:.6f}",
                            "" if np.isnan(cont) else f"{cont:.6f}", int(c["top1_id"][i])]
                w.writerow(row)
        print(f"wrote {args.per_case}")


if __name__ == "__main__":
    main()
