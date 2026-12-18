#!/usr/bin/env python3
"""Summarize the all-14 design under the answer instruction (slurm/38-all14-instructed.sh).

Inputs: $WORK/all14-instructed/<finding>_<arm>_<side>.json written by
scripts/run_modality_ablation.py --answer-instruction --generate 8 for each of the 14 CheXpert
finding questions, arm in {full, image_only} (report present, report absent) and side in
{concordant, discordant}: 56 files, every one the same 3,199 test pairs (293 patients), so the
pooled unit is the headline's 44,786 trials.

Three readouts are compared throughout:
  * ``readout``   the paper's: argmax over the logits of the exact tokens `yes` and `no`
  * ``family``    argmax over the first-position probability mass of the yes family and the
                  no family (yes/Yes/ yes/ Yes against no/No/ no/ No)
  * ``generated`` the parsed greedy generation (scoreable when it opens with yes or no)

Per condition (arm x side), pooled over the 44,786 trials: format compliance, agreement
between the three readouts, first-position family masses, and accuracy against the asked
finding's label of the original image (on the substituted image that is a consistency
measure, not competence). Per arm, pairing the two images: the flip rate under each readout.
Paired report-presence difference (report present minus absent, per trial) and the ratio of
the report-absent to the report-present rate, each under each readout. The same flip block
per finding, and on the one-question subset (the 3,199 trials where the asked finding is the
case's own question in $WORK/pairs/mimic_test.json).

Every interval is a patient-clustered percentile bootstrap (2,000 draws, seed 0): the 293
MIMIC subjects are resampled with replacement and every trial follows its subject. One fixed
set of draws serves every statistic and every subset, so paired differences and ratios are
computed on matched resamples. The bootstrap works on per-patient sums, so a mean, a ratio
of sums and a balanced accuracy are all exact under the resample.

    python scripts/summarize_all14_instructed.py --dir $WORK/all14-instructed \
        --out metrics/summary.json --per-trial metrics/per_trial.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

FINDINGS = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "Pleural Effusion", "Pleural Other", "Pneumonia", "Pneumothorax",
    "Support Devices", "No Finding",
)
ARMS = ("full", "image_only")
SIDES = ("concordant", "discordant")
READOUTS = ("readout", "family", "generated")
ANSWER_INSTRUCTION = "Answer with exactly Yes or No."
WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
DEFAULT_DIR = WORK / "all14-instructed"
DEFAULT_ONE_QUESTION_PAIRS = WORK / "pairs" / "mimic_test.json"
# The headline numbers this run validates: the all-14 report-presence factorial under the
# paper's readout with no answer instruction.
REFERENCE = {
    "record": "20260905T154303Z-mimic-cxr-all14-no-report-af1cff7a-seed0",
    "readout": "lowercase first-token readout, no answer instruction in the prompt",
    "flip_rate_report_present": 0.0470012950475595,
    "flip_rate_report_absent": 0.17067833698030635,
    "paired_difference_absent_minus_present": 0.12367704193274684,
    "ratio_absent_over_present": 3.6313539192399054,
}
_NO_FINDING_PHRASE = "any acute cardiopulmonary finding"
_QUESTION_RE = re.compile(r"^Does this chest X-ray show (.+?)\?\s*$")


def slug_of(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def finding_of_question(question: str) -> str:
    q = question.strip()
    if _NO_FINDING_PHRASE in q:
        return "No Finding"
    m = _QUESTION_RE.match(q)
    if not m:
        raise SystemExit(f"cannot recover the asked finding from question {q!r}")
    by_lower = {f.lower(): f for f in FINDINGS}
    name = m.group(1).strip().lower()
    if name not in by_lower:
        raise SystemExit(f"question names {name!r}, not a CheXpert label")
    return by_lower[name]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ClusterBoot:
    """Patient-clustered percentile bootstrap on per-patient sums, one fixed set of draws.

    ``pidx`` maps every trial to a patient index in ``range(n_patients)``. A subset of the
    trials shares the draws (``subset``), so statistics on the one-question subset or on a
    single finding are computed on the same resampled patients as the pooled ones.
    """

    def __init__(self, pidx: np.ndarray, n_patients: int, n_boot: int, seed: int,
                 draws: np.ndarray | None = None):
        self.pidx = np.asarray(pidx)
        self.n_patients = n_patients
        self.draws = (np.random.default_rng(seed).integers(0, n_patients, size=(n_boot, n_patients))
                      if draws is None else draws)

    def subset(self, mask: np.ndarray) -> "ClusterBoot":
        return ClusterBoot(self.pidx[mask], self.n_patients, 0, 0, draws=self.draws)

    def _sums(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.pidx, weights=np.asarray(x, dtype=float), minlength=self.n_patients)

    @staticmethod
    def _ci(vals: np.ndarray) -> list[float]:
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    def _resampled(self, x: np.ndarray) -> np.ndarray:
        return self._sums(x)[self.draws].sum(axis=1)

    def ratio_ci(self, num: np.ndarray, den: np.ndarray) -> list[float]:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._ci(self._resampled(num) / self._resampled(den))

    def mean_ci(self, x: np.ndarray) -> list[float]:
        return self.ratio_ci(x, np.ones(len(self.pidx)))

    def ratio_of_ratios_ci(self, num_b: np.ndarray, den_b: np.ndarray,
                           num_a: np.ndarray, den_a: np.ndarray) -> list[float]:
        """(sum num_b / sum den_b) / (sum num_a / sum den_a) under the resample."""
        with np.errstate(divide="ignore", invalid="ignore"):
            rb = self._resampled(num_b) / self._resampled(den_b)
            ra = self._resampled(num_a) / self._resampled(den_a)
            return self._ci(rb / ra)

    def balanced_accuracy_ci(self, pred: np.ndarray, truth: np.ndarray,
                             mask: np.ndarray | None = None) -> list[float]:
        m = np.ones(len(truth), dtype=bool) if mask is None else mask
        pos = (truth == "yes") & m
        neg = (truth == "no") & m
        with np.errstate(divide="ignore", invalid="ignore"):
            rec_pos = self._resampled(pos & (pred == "yes")) / self._resampled(pos)
            rec_neg = self._resampled(neg & (pred == "no")) / self._resampled(neg)
            return self._ci(0.5 * (rec_pos + rec_neg))


def mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    d = float(np.sum(den))
    return float(np.sum(num) / d) if d else float("nan")


def balanced_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    pos, neg = truth == "yes", truth == "no"
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (float((pred[pos] == "yes").mean()) + float((pred[neg] == "no").mean()))


def load(d: Path, allow_missing: bool) -> tuple[dict, dict, list[str]]:
    runs: dict[tuple[str, str, str], dict] = {}
    files: dict[str, str] = {}
    missing: list[str] = []
    for finding in FINDINGS:
        slug = slug_of(finding)
        for arm in ARMS:
            for side in SIDES:
                p = d / f"{slug}_{arm}_{side}.json"
                if not p.exists():
                    missing.append(p.name)
                    continue
                r = json.loads(p.read_text())
                if r["image_side"] != side or list(r["arms"]) != [arm]:
                    raise SystemExit(f"{p}: image_side/arms do not match the file name")
                if r.get("answer_instruction") != ANSWER_INSTRUCTION:
                    raise SystemExit(f"{p}: answer_instruction is {r.get('answer_instruction')!r}")
                if not r.get("generate") or r["generate"]["max_new_tokens"] < 1:
                    raise SystemExit(f"{p}: no generation block")
                runs[(finding, arm, side)] = r
                files[str(p)] = sha256(p)
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} unit files missing under {d}: {missing[:6]} ...")
    return runs, files, missing


def columns(run: dict, arm: str) -> dict:
    pc = run["per_case"]
    g = [r[f"{arm}_gen"] for r in pc]
    return {
        "case_id": [r["case_id"] for r in pc],
        "patient": [r["patient"] for r in pc],
        "answer": np.array([r["answer"] for r in pc], dtype=object),
        "readout": np.array([r[arm] for r in pc], dtype=object),
        "generated": np.array([x["gen_answer"] for x in g], dtype=object),
        "family": np.array(["yes" if x["p_yes_family"] > x["p_no_family"] else "no" for x in g], dtype=object),
        "p_yes": np.array([x["p_yes_family"] for x in g], dtype=float),
        "p_no": np.array([x["p_no_family"] for x in g], dtype=float),
        "p_readout_tokens": np.array([sum(x["p_readout"].values()) for x in g], dtype=float),
        "top1_id": np.array([x["top1_id"] for x in g], dtype=int),
        "top1_str": [x["top1_str"] for x in g],
        "first_step_mismatch": np.array([x["gen_first_step_readout"] != r[arm] for x, r in zip(g, pc)]),
        "logit_maxdiff": np.array([x["gen_first_step_logit_maxdiff"] for x in g], dtype=float),
    }


def concat(cols: list[dict]) -> dict:
    out: dict = {}
    for k in cols[0]:
        v = cols[0][k]
        out[k] = np.concatenate([c[k] for c in cols]) if isinstance(v, np.ndarray) else sum((c[k] for c in cols), [])
    return out


def summarize_condition(c: dict, truth: np.ndarray, family_ids: set[int], boot: ClusterBoot) -> dict:
    scoreable = c["generated"] != None  # noqa: E711
    agree = (c["generated"] == c["readout"]) & scoreable
    agree_f = (c["generated"] == c["family"]) & scoreable
    agree_rf = c["readout"] == c["family"]
    p_two = c["p_yes"] + c["p_no"]
    top1_in_family = np.isin(c["top1_id"], list(family_ids))
    acc_r = (c["readout"] == truth)
    acc_f = (c["family"] == truth)
    acc_g = (c["generated"] == truth) & scoreable
    return {
        "n_trials": int(len(truth)),
        "n_scoreable": int(scoreable.sum()),
        "format_compliance": mean(scoreable),
        "format_compliance_ci95": boot.mean_ci(scoreable),
        "agreement_all": mean(agree),
        "agreement_scoreable": ratio(agree, scoreable),
        "agreement_scoreable_ci95": boot.ratio_ci(agree, scoreable),
        "n_disagree_scoreable": int((scoreable & ~agree).sum()),
        "agreement_family_vs_generated_scoreable": ratio(agree_f, scoreable),
        "agreement_family_vs_generated_scoreable_ci95": boot.ratio_ci(agree_f, scoreable),
        "agreement_readout_vs_family": mean(agree_rf),
        "agreement_readout_vs_family_ci95": boot.mean_ci(agree_rf),
        "n_readout_family_disagree": int((~agree_rf).sum()),
        "p_readout_tokens_mean": mean(c["p_readout_tokens"]),
        "p_readout_tokens_max": float(c["p_readout_tokens"].max()),
        "p_yes_family_mean": mean(c["p_yes"]),
        "p_no_family_mean": mean(c["p_no"]),
        "p_two_families_mean": mean(p_two),
        "p_two_families_mean_ci95": boot.mean_ci(p_two),
        "p_two_families_gt_half": mean(p_two > 0.5),
        "p_two_families_min": float(p_two.min()),
        "top1_in_yes_or_no_family": mean(top1_in_family),
        "top1_in_yes_or_no_family_ci95": boot.mean_ci(top1_in_family),
        "top1_histogram": {k: int(v) for k, v in Counter(c["top1_str"]).most_common(20)},
        "accuracy_readout": mean(acc_r),
        "accuracy_readout_ci95": boot.mean_ci(acc_r),
        "balanced_accuracy_readout": balanced_accuracy(c["readout"], truth),
        "balanced_accuracy_readout_ci95": boot.balanced_accuracy_ci(c["readout"], truth),
        "accuracy_family": mean(acc_f),
        "balanced_accuracy_family": balanced_accuracy(c["family"], truth),
        "balanced_accuracy_family_ci95": boot.balanced_accuracy_ci(c["family"], truth),
        "accuracy_generated_scoreable": ratio(acc_g, scoreable),
        "balanced_accuracy_generated_scoreable": balanced_accuracy(c["generated"][scoreable], truth[scoreable]),
        "balanced_accuracy_generated_scoreable_ci95": boot.balanced_accuracy_ci(c["generated"], truth, scoreable),
        "answer_distribution_readout": {a: int((c["readout"] == a).sum()) for a in ("yes", "no")},
        "answer_distribution_family": {a: int((c["family"] == a).sum()) for a in ("yes", "no")},
        "answer_distribution_generated": {str(a): int((c["generated"] == a).sum()) for a in ("yes", "no", None)},
        "n_first_step_readout_mismatch": int(c["first_step_mismatch"].sum()),
        "max_first_step_logit_maxdiff": float(c["logit_maxdiff"].max()),
    }


def flips(cc: dict, cd: dict, boot: ClusterBoot) -> dict:
    flip_r = cc["readout"] != cd["readout"]
    flip_f = cc["family"] != cd["family"]
    both = (cc["generated"] != None) & (cd["generated"] != None)  # noqa: E711
    flip_g = (cc["generated"] != cd["generated"]) & both
    flip_3 = np.array([str(a) != str(b) for a, b in zip(cc["generated"], cd["generated"])])
    return {
        "n_trials": int(len(flip_r)),
        "n_flips_readout": int(flip_r.sum()),
        "flip_rate_readout": mean(flip_r),
        "flip_rate_readout_ci95": boot.mean_ci(flip_r),
        "n_flips_family": int(flip_f.sum()),
        "flip_rate_family": mean(flip_f),
        "flip_rate_family_ci95": boot.mean_ci(flip_f),
        "flip_indicator_agreement_readout_vs_family": mean(flip_r == flip_f),
        "n_both_scoreable": int(both.sum()),
        "n_flips_generated": int(flip_g.sum()),
        "flip_rate_generated": ratio(flip_g, both),
        "flip_rate_generated_ci95": boot.ratio_ci(flip_g, both),
        "flip_rate_readout_on_both_scoreable": ratio(flip_r & both, both),
        "flip_rate_generated_3way": mean(flip_3),
        "flip_rate_generated_3way_ci95": boot.mean_ci(flip_3),
        "flip_indicator_agreement_readout_vs_generated_on_both_scoreable": ratio((flip_r == flip_g) & both, both),
        "_flip": {"readout": flip_r, "family": flip_f, "generated": flip_g, "3way": flip_3},
        "_both": both,
    }


def paired(present: dict, absent: dict, boot: ClusterBoot) -> dict:
    """Report present minus report absent per trial (full minus image_only), plus the ratio of
    the absent rate over the present rate, under every readout. The generated readout uses
    the trials scoreable on both images in both arms."""
    both = present["_both"] & absent["_both"]
    out: dict = {"n_both_scoreable": int(both.sum())}
    for name in ("readout", "family", "3way"):
        a, b = present["_flip"][name].astype(float), absent["_flip"][name].astype(float)
        diff = a - b
        ci = boot.mean_ci(diff)
        key = "generated_3way" if name == "3way" else name
        out[f"{key}_difference"] = mean(diff)
        out[f"{key}_difference_ci95"] = ci
        out[f"{key}_significant"] = not (ci[0] <= 0.0 <= ci[1])
        out[f"{key}_ratio_absent_over_present"] = ratio(b, np.ones(len(a))) / ratio(a, np.ones(len(a))) if a.sum() else float("nan")
        out[f"{key}_ratio_absent_over_present_ci95"] = boot.ratio_of_ratios_ci(b, np.ones(len(b)), a, np.ones(len(a)))
    a = present["_flip"]["generated"] & both
    b = absent["_flip"]["generated"] & both
    ci = boot.ratio_ci(a.astype(float) - b.astype(float), both)
    out["generated_difference"] = ratio(a.astype(float) - b.astype(float), both)
    out["generated_difference_ci95"] = ci
    out["generated_significant"] = not (ci[0] <= 0.0 <= ci[1])
    out["generated_present_rate_on_both_scoreable"] = ratio(a, both)
    out["generated_absent_rate_on_both_scoreable"] = ratio(b, both)
    out["generated_ratio_absent_over_present"] = ratio(b, both) / ratio(a, both) if a.sum() else float("nan")
    out["generated_ratio_absent_over_present_ci95"] = boot.ratio_of_ratios_ci(b, both, a, both)
    return out


def public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def flip_block(cols: dict, boot: ClusterBoot, mask: np.ndarray | None = None) -> dict:
    """Flips per arm and the paired report-presence contrast on the trials in ``mask``."""
    if mask is None:
        mask = np.ones(len(cols[("full", "concordant")]["readout"]), dtype=bool)
    b = boot.subset(mask)
    sub = {k: {kk: (vv[mask] if isinstance(vv, np.ndarray) else vv) for kk, vv in c.items()} for k, c in cols.items()}
    fl = {arm: flips(sub[(arm, "concordant")], sub[(arm, "discordant")], b) for arm in ARMS}
    return {
        "n_trials": int(mask.sum()),
        "flips": {arm: public(f) for arm, f in fl.items()},
        "report_present_minus_absent": paired(fl["full"], fl["image_only"], b),
        "format_compliance": {f"{arm}_{side}": mean(sub[(arm, side)]["generated"] != None)  # noqa: E711
                              for arm in ARMS for side in SIDES},
    }


def flatten(summary: dict) -> dict:
    flat: dict = {}
    for name, s in summary["conditions"].items():
        for k in ("n_scoreable", "format_compliance", "agreement_all", "agreement_scoreable",
                  "agreement_family_vs_generated_scoreable", "agreement_readout_vs_family",
                  "p_readout_tokens_mean", "p_two_families_mean", "p_two_families_gt_half",
                  "top1_in_yes_or_no_family", "balanced_accuracy_readout",
                  "balanced_accuracy_family", "balanced_accuracy_generated_scoreable",
                  "n_first_step_readout_mismatch", "n_readout_family_disagree"):
            flat[f"{name}_{k}"] = s[k]
            if f"{k}_ci95" in s:
                flat[f"{name}_{k}_ci95_low"], flat[f"{name}_{k}_ci95_high"] = s[f"{k}_ci95"]
    for scope in ("pooled", "one_question_subset"):
        blk = summary[scope]
        pre = "" if scope == "pooled" else "one_question_"
        flat[f"{pre}n_trials"] = blk["n_trials"]
        for arm, f in blk["flips"].items():
            for k in ("n_flips_readout", "flip_rate_readout", "n_flips_family", "flip_rate_family",
                      "n_both_scoreable", "n_flips_generated", "flip_rate_generated",
                      "flip_rate_generated_3way", "flip_indicator_agreement_readout_vs_family",
                      "flip_indicator_agreement_readout_vs_generated_on_both_scoreable"):
                flat[f"{pre}{arm}_{k}"] = f[k]
                if f"{k}_ci95" in f:
                    flat[f"{pre}{arm}_{k}_ci95_low"], flat[f"{pre}{arm}_{k}_ci95_high"] = f[f"{k}_ci95"]
        p = blk["report_present_minus_absent"]
        for k in ("readout", "family", "generated", "generated_3way"):
            flat[f"{pre}report_present_minus_absent_{k}_difference"] = p[f"{k}_difference"]
            flat[f"{pre}report_present_minus_absent_{k}_difference_ci95_low"], \
                flat[f"{pre}report_present_minus_absent_{k}_difference_ci95_high"] = p[f"{k}_difference_ci95"]
            flat[f"{pre}report_present_minus_absent_{k}_significant"] = p[f"{k}_significant"]
            flat[f"{pre}ratio_absent_over_present_{k}"] = p[f"{k}_ratio_absent_over_present"]
            flat[f"{pre}ratio_absent_over_present_{k}_ci95_low"], \
                flat[f"{pre}ratio_absent_over_present_{k}_ci95_high"] = p[f"{k}_ratio_absent_over_present_ci95"]
    for finding, blk in summary["per_finding"].items():
        slug = slug_of(finding)
        for arm, f in blk["flips"].items():
            for k in ("flip_rate_readout", "flip_rate_family", "flip_rate_generated"):
                flat[f"finding_{slug}_{arm}_{k}"] = f[k]
        for k in ("readout", "family", "generated"):
            flat[f"finding_{slug}_report_present_minus_absent_{k}_difference"] = blk["report_present_minus_absent"][f"{k}_difference"]
    for k, v in summary["reference"].items():
        if isinstance(v, (int, float)):
            flat[f"reference_no_instruction_{k}"] = v
    if summary.get("one_question_readout_validation_comparison"):
        for k, v in summary["one_question_readout_validation_comparison"].items():
            if isinstance(v, (int, float)):
                flat[f"one_question_vs_readout_validation_{k}"] = v
    flat["verdict"] = summary["verdict"]
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in flat.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-trial", type=Path, default=None,
                    help="CSV of per-trial readouts, parsed answers and family masses (no "
                         "generated text, so it can be committed)")
    ap.add_argument("--one-question-pairs", type=Path, default=DEFAULT_ONE_QUESTION_PAIRS,
                    help="the one-question pair file; its question per case names the subset")
    ap.add_argument("--readout-validation-summary", type=Path, default=None,
                    help="metrics/summary.json of the one-question readout validation record, "
                         "for the subset comparison")
    ap.add_argument("--allow-missing", action="store_true",
                    help="summarize the findings whose four units exist (progress checks only)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs, files, missing = load(args.dir, args.allow_missing)
    findings = [f for f in FINDINGS if all((f, a, s) in runs for a in ARMS for s in SIDES)]
    if not findings:
        raise SystemExit("no finding has all four units")
    dropped = [f for f in FINDINGS if f not in findings]
    first = runs[(findings[0], "full", "concordant")]
    ids = [r["case_id"] for r in first["per_case"]]
    patients = [r["patient"] for r in first["per_case"]]
    for key, run in runs.items():
        if [r["case_id"] for r in run["per_case"]] != ids:
            raise SystemExit(f"{key}: case order differs from {findings[0]} full concordant")
        if [r["patient"] for r in run["per_case"]] != patients:
            raise SystemExit(f"{key}: patient assignment differs")
    gen_meta = first["generate"]
    for key, run in runs.items():
        if run["generate"]["readout_token_ids"] != gen_meta["readout_token_ids"] or \
                run["generate"]["yes_family_ids"] != gen_meta["yes_family_ids"] or \
                run["generate"]["no_family_ids"] != gen_meta["no_family_ids"]:
            raise SystemExit(f"{key}: token ids differ from the first unit")
    family_ids = set(gen_meta["yes_family_ids"].values()) | set(gen_meta["no_family_ids"].values())

    # pooled trial arrays, finding-major, case order within each finding
    per_unit = {(f, a, s): columns(runs[(f, a, s)], a) for f in findings for a in ARMS for s in SIDES}
    for f in findings:
        ref = per_unit[(f, "full", "concordant")]["answer"]
        for a in ARMS:
            for s in SIDES:
                if not np.array_equal(per_unit[(f, a, s)]["answer"], ref):
                    raise SystemExit(f"{f} {a} {s}: labels differ across the four units")
    cols = {(a, s): concat([per_unit[(f, a, s)] for f in findings]) for a in ARMS for s in SIDES}
    n_cases = len(ids)
    finding_idx = np.repeat(np.arange(len(findings)), n_cases)
    truth = cols[("full", "concordant")]["answer"]
    uniq_patients, pidx_case = np.unique(np.array(patients), return_inverse=True)
    pidx = np.tile(pidx_case, len(findings))
    boot = ClusterBoot(pidx, len(uniq_patients), args.n_boot, args.seed)
    n_trials = len(truth)
    print(f"{len(findings)} findings x {n_cases} cases = {n_trials} trials, "
          f"{len(uniq_patients)} patients, {len(runs)}/56 unit files"
          + (f", dropped {dropped}" if dropped else ""), flush=True)

    # the one-question subset: the trial whose asked finding is the case's own question
    oq = json.loads(args.one_question_pairs.read_text())
    if [r["case_id"] for r in oq] != ids:
        raise SystemExit("one-question pair file case order differs from the unit files")
    asked = [finding_of_question(r["question"]) for r in oq]
    asked_idx = np.array([findings.index(f) if f in findings else -1 for f in asked])
    one_question_mask = finding_idx == np.tile(asked_idx, len(findings))

    summary: dict = {
        "experiment": ("MIMIC-CXR all-14 report-presence factorial under the answer instruction "
                       "(fifth external review): the paper's readout, the token-family readout "
                       "and the generated answer on the same 44,786 trials"),
        "n_trials": n_trials, "n_cases": n_cases, "n_findings": len(findings),
        "findings": findings, "findings_dropped": dropped, "missing_unit_files": missing,
        "n_patients": int(len(uniq_patients)), "n_boot": args.n_boot, "seed": args.seed,
        "bootstrap_unit": "patient (MIMIC subject id); one fixed set of draws for every statistic and subset",
        "answer_instruction": first["answer_instruction"],
        "answer_instruction_placement": first["answer_instruction_placement"],
        "readout_token_ids": gen_meta["readout_token_ids"],
        "yes_family_ids": gen_meta["yes_family_ids"], "no_family_ids": gen_meta["no_family_ids"],
        "generated_answer_rule": gen_meta["generated_answer_rule"],
        "max_new_tokens": gen_meta["max_new_tokens"], "decoding": gen_meta["decoding"],
        "prompt_templates": {arm: runs[(findings[0], arm, "concordant")]["prompt_templates"][arm] for arm in ARMS},
        "reference": REFERENCE,
        "label_note": ("accuracy is scored against the asked finding's label of the original image "
                       "(the per-finding pair file's answer); on the substituted image that is a "
                       "consistency measure. The flip rate does not depend on labels."),
        "conditions": {}, "pooled": {}, "one_question_subset": {}, "per_finding": {},
        "inputs": files,
    }
    for arm in ARMS:
        for side in SIDES:
            s = summarize_condition(cols[(arm, side)], truth, family_ids, boot)
            summary["conditions"][f"{arm}_{side}"] = s
            print(f"{arm}_{side:11s} compliance={s['format_compliance']:.4f} "
                  f"agree_gen_vs_readout={s['agreement_scoreable']:.4f} "
                  f"agree_readout_vs_family={s['agreement_readout_vs_family']:.4f} "
                  f"p2fam={s['p_two_families_mean']:.4f} BA_r={s['balanced_accuracy_readout']:.4f} "
                  f"BA_f={s['balanced_accuracy_family']:.4f} BA_g={s['balanced_accuracy_generated_scoreable']:.4f}",
                  flush=True)

    def report(tag: str, blk: dict) -> None:
        for arm, f in blk["flips"].items():
            print(f"{tag} flips {arm:10s} readout={f['flip_rate_readout']:.4f} "
                  f"CI={[round(x, 4) for x in f['flip_rate_readout_ci95']]} "
                  f"family={f['flip_rate_family']:.4f} CI={[round(x, 4) for x in f['flip_rate_family_ci95']]} "
                  f"generated={f['flip_rate_generated']:.4f} CI={[round(x, 4) for x in f['flip_rate_generated_ci95']]} "
                  f"(n_both={f['n_both_scoreable']})", flush=True)
        p = blk["report_present_minus_absent"]
        for k in READOUTS:
            print(f"{tag} present minus absent {k:9s} {p[f'{k}_difference']:+.4f} "
                  f"CI={[round(x, 4) for x in p[f'{k}_difference_ci95']]} "
                  f"ratio absent/present={p[f'{k}_ratio_absent_over_present']:.2f} "
                  f"CI={[round(x, 2) for x in p[f'{k}_ratio_absent_over_present_ci95']]}", flush=True)

    summary["pooled"] = flip_block(cols, boot)
    report("pooled", summary["pooled"])
    summary["one_question_subset"] = flip_block(cols, boot, one_question_mask)
    summary["one_question_subset"]["definition"] = (
        "trials whose asked finding is the case's own question in the one-question pair file")
    report("one-question", summary["one_question_subset"])
    for i, f in enumerate(findings):
        summary["per_finding"][f] = flip_block(cols, boot, finding_idx == i)

    if args.readout_validation_summary and args.readout_validation_summary.exists():
        rv = json.loads(args.readout_validation_summary.read_text())
        oqs = summary["one_question_subset"]
        cmp: dict = {"record_summary": str(args.readout_validation_summary)}
        for arm in ARMS:
            for k in READOUTS:
                here = oqs["flips"][arm][f"flip_rate_{k}"]
                there = rv["flips"][f"{arm}_instr"][f"flip_rate_{k}"]
                cmp[f"{arm}_flip_rate_{k}_here"] = here
                cmp[f"{arm}_flip_rate_{k}_readout_validation"] = there
                cmp[f"{arm}_flip_rate_{k}_difference"] = here - there
        summary["one_question_readout_validation_comparison"] = cmp
        print("one-question subset against the readout-validation record:",
              {k: round(v, 4) for k, v in cmp.items() if k.endswith("_difference")}, flush=True)

    p = summary["pooled"]["report_present_minus_absent"]
    fl = summary["pooled"]["flips"]
    surv = all(p[f"{k}_significant"] for k in READOUTS)
    summary["verdict"] = (
        f"On the 44,786-trial primary unit with the answer instruction, the report-present flip rate is "
        f"{fl['full']['flip_rate_readout']:.4f} (paper readout), {fl['full']['flip_rate_family']:.4f} "
        f"(token families), {fl['full']['flip_rate_generated']:.4f} (generated) against report-absent "
        f"{fl['image_only']['flip_rate_readout']:.4f}, {fl['image_only']['flip_rate_family']:.4f}, "
        f"{fl['image_only']['flip_rate_generated']:.4f}; the paired report-presence difference "
        f"{'excludes' if surv else 'does not exclude'} zero under "
        f"{'all three' if surv else 'every'} readouts."
    )
    print("VERDICT:", summary["verdict"], flush=True)
    summary["metrics_scalars"] = flatten(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")

    if args.per_trial:
        keys = [(a, s) for a in ARMS for s in SIDES]
        header = ["case_id", "finding", "patient", "answer", "one_question"]
        for a, s in keys:
            header += [f"{a}_{s}_readout", f"{a}_{s}_family", f"{a}_{s}_generated",
                       f"{a}_{s}_p_yes_family", f"{a}_{s}_p_no_family"]
        with args.per_trial.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for t in range(n_trials):
                row = [ids[t % n_cases], findings[finding_idx[t]], patients[t % n_cases], truth[t],
                       int(one_question_mask[t])]
                for k in keys:
                    c = cols[k]
                    row += [c["readout"][t], c["family"][t], c["generated"][t] or "unscoreable",
                            f"{c['p_yes'][t]:.4f}", f"{c['p_no'][t]:.4f}"]
                w.writerow(row)
        print(f"wrote {args.per_trial}")


if __name__ == "__main__":
    main()
