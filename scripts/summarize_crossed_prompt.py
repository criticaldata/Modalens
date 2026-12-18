#!/usr/bin/env python3
"""Summarize the reduced crossed-prompt experiment (slurm/67-crossed-prompt.sh).

Second external review, item 10: does the report-presence effect on the image-swap flip rate
depend on the question wording? Two question templates crossed with report present and report
absent, on the same 3,199 MIMIC-CXR test cases (293 patients), each condition run on the
concordant image and on the substituted image:

  template `default`  "Does this chest X-ray show <finding>?"          (the paper's wording)
  template `present`  "Is <finding> present on this chest X-ray?"      (this experiment)
  report present      arm `full`        (report + image + question)     cell B under `default`
  report absent       arm `image_only`  (image + question)              cell D under `default`

Inputs are scripts/run_modality_ablation.py outputs, one per (template, arm, side):
  * `present` files:  <dir>/present_<arm>_<side>.json      (this experiment's four passes)
  * `default` files:  <dir>/default_<arm>_<side>.json if present, otherwise the readout
    validation's no-instruction passes <default-dir>/<arm>_<side>_noinstr.json, which are the
    same driver, cohort, model revision and case order (their extra greedy generation does not
    touch the logit readout). Whichever is used is named, with its sha256, in the summary.
  * cell check: the `default` readouts are compared case by case with the committed cell B
    and cell D driver outputs (modabl_full_test.json, modabl_image_only_test*.json) when those
    files exist, and the agreement is reported.

Statistics, every interval a patient-clustered percentile bootstrap (2,000 draws, seed 0; the
293 subjects are resampled with replacement, cases follow their subject, and one fixed set of
draws is reused for every statistic so paired differences are computed on matched resamples):
  * per condition (template x report): flip rate = share of cases whose yes/no readout differs
    between the concordant and the substituted image, with CI; per-side accuracy and yes rate;
    per-finding flip counts (no CI, small cells)
  * report-presence paired difference under each template: flip(report present) minus
    flip(report absent), per case, with CI
  * template paired difference under each report condition: flip(present) minus flip(default)
  * template-by-report interaction: the difference of the two report-presence paired
    differences, present-template minus default-template, with CI
  * per condition and side, balanced accuracy (mean of sensitivity and specificity against
    that side's label) with CI, and the between-template paired difference in balanced
    accuracy under each report condition
  * cell B as the paper reports it: with --cell-b-store, the final-layer yes/no readout of
    the paper's cell B store (modorder_image_first_test.npz) is compared case by case with
    the `default` report-present passes, and the report-presence difference and the
    interaction are recomputed against that cell B and the same cell D passes

    python scripts/summarize_crossed_prompt.py --dir $WORK/crossed-prompt \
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

TEMPLATES = ("default", "present")
ARMS = ("full", "image_only")
REPORT_OF = {"full": "report_present", "image_only": "report_absent"}
SIDES = ("concordant", "discordant")
DEFAULT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/crossed-prompt")
DEFAULT_T1_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/readout-validation")
DEFAULT_CELL_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/results/modabl")
DEFAULT_CELL_B_STORE = Path("/orcd/pool/005/sebasmos/modalens-runs/stores/modorder_image_first_test.npz")
CELL_FILES = {
    ("full", "concordant"): "modabl_full_test.json",
    ("image_only", "concordant"): "modabl_image_only_test.json",
    ("image_only", "discordant"): "modabl_image_only_test_discordant.json",
}
NO_FINDING_PHRASE = "any acute cardiopulmonary finding"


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

    def mean_ci(self, values: np.ndarray) -> list[float]:
        v = values.astype(float)
        vals = np.array([v[idx].mean() for idx in self.draws], dtype=float)
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    def stat_ci(self, fn) -> list[float]:
        """CI of a statistic that is not a per-case mean; fn maps a resample's indices to a number."""
        vals = np.array([fn(idx) for idx in self.draws], dtype=float)
        return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else float("nan")


def balanced_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean of sensitivity (label yes) and specificity (label no); nan when a class is empty."""
    pos, neg = truth == "yes", truth == "no"
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (mean(pred[pos] == "yes") + mean(pred[neg] == "no"))


def cell_b_store_check(path: Path, runs: dict, ids: list[str]) -> tuple[dict, np.ndarray | None]:
    """The paper's cell B: the final-layer yes/no readout of the modality-order store, case by case."""
    if not path.exists():
        return {"file": str(path), "status": "absent"}, None
    z = np.load(path, allow_pickle=True)
    if [str(c) for c in z["case_ids"]] != ids:
        return {"file": str(path), "status": "case order differs"}, None
    labels = [str(x) for x in z["answer_labels"]]
    layer = int(z["concordant"].shape[1]) - 1
    reads = {side: np.array([labels[i] for i in z[side][:, layer, :].argmax(1)], dtype=object) for side in SIDES}
    flip = (reads["concordant"] != reads["discordant"]).astype(float)
    out = {"file": str(path), "sha256": sha256(path), "status": "compared", "cell": "B",
           "readout": f"argmax over the yes/no logits at layer index {layer} of {int(z['concordant'].shape[1])}, "
                      f"the final layer, of the store's {z['readout_method']} trace (the store's read_layer "
                      f"{int(z['read_layer'])} is the probe layer, not the answer)",
           "prompt_version": str(z["prompt_version"]), "render_config": str(z["render_config"]),
           "model_revision": str(z["model_revision"]),
           "n_cases": len(ids), "n_flips": int(flip.sum()), "flip_rate": mean(flip)}
    for side in SIDES:
        pc = runs[("default", "full", side)]["per_case"]
        own = np.array([r["full"] for r in pc], dtype=object)
        differ = np.flatnonzero(reads[side] != own)
        out[f"agreement_{side}"] = mean(reads[side] == own)
        out[f"n_disagree_{side}"] = int(differ.size)
        out[f"disagreeing_cases_{side}"] = [
            {"case_id": ids[i], "store": reads[side][i],
             "store_logits": {labels[k]: float(z[side][i, layer, k]) for k in range(len(labels))},
             "default_pass": own[i], "default_pass_logits": pc[i].get("full_logits")}
            for i in differ]
    return out, flip


def finding_of(question: str) -> str:
    q = question.strip()
    if NO_FINDING_PHRASE in q:
        return "No Finding"
    for prefix, suffix in (("Does this chest X-ray show ", "?"), ("Is ", " present on this chest X-ray?")):
        if q.startswith(prefix) and q.endswith(suffix):
            return q[len(prefix):len(q) - len(suffix)].strip().title()
    raise SystemExit(f"cannot recover the asked finding from question {q!r}")


def locate(d: Path, t1_dir: Path) -> dict[tuple[str, str, str], Path]:
    paths = {}
    for arm in ARMS:
        for side in SIDES:
            paths[("present", arm, side)] = d / f"present_{arm}_{side}.json"
            own = d / f"default_{arm}_{side}.json"
            paths[("default", arm, side)] = own if own.exists() else t1_dir / f"{arm}_{side}_noinstr.json"
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit("missing condition files:\n  " + "\n  ".join(missing))
    return paths


def load(paths: dict[tuple[str, str, str], Path]) -> tuple[dict, dict]:
    runs, files = {}, {}
    for key, p in paths.items():
        run = json.loads(p.read_text())
        arm = key[1]
        if list(run["arms"]) != [arm]:
            raise SystemExit(f"{p}: expected arm {arm!r} only, found {list(run['arms'])}")
        side = run.get("image_side") or "concordant"
        if side != key[2]:
            raise SystemExit(f"{p}: image_side {side!r} is not {key[2]!r}")
        tname = (run.get("question_template") or {}).get("name", "default")
        if tname != key[0]:
            raise SystemExit(f"{p}: question template {tname!r} is not {key[0]!r}")
        if run.get("answer_instruction"):
            raise SystemExit(f"{p}: carries an answer instruction, not a plain-prompt pass")
        runs[key] = run
        files["/".join(key)] = {"path": str(p), "sha256": sha256(p), "n_pairs": run["n_pairs"],
                                "n_patients": run["n_patients"], "model": run["model"],
                                "revision": run["revision"], "pairs_sha256": run["pairs_sha256"],
                                "question_template": run.get("question_template"),
                                "generate": run.get("generate")}
    ref = next(iter(runs.values()))
    ids_ref = [r["case_id"] for r in ref["per_case"]]
    for key, run in runs.items():
        ids = [r["case_id"] for r in run["per_case"]]
        if ids != ids_ref:
            raise SystemExit(f"{'/'.join(key)}: case order differs from the first condition")
        for field in ("model", "revision", "pairs_sha256"):
            if run[field] != ref[field]:
                raise SystemExit(f"{'/'.join(key)}: {field} differs ({run[field]} vs {ref[field]})")
    return runs, files


def cell_check(runs: dict, cell_dir: Path, ids: list[str]) -> dict:
    """Agreement of the `default` readouts with the committed cell B / cell D driver outputs."""
    out = {}
    for (arm, side), name in CELL_FILES.items():
        p = cell_dir / name
        if not p.exists():
            out[f"{arm}_{side}"] = {"file": str(p), "status": "absent"}
            continue
        cell = json.loads(p.read_text())
        cell_ids = [r["case_id"] for r in cell["per_case"]]
        if cell_ids != ids:
            out[f"{arm}_{side}"] = {"file": str(p), "status": "case order differs"}
            continue
        a = np.array([r[arm] for r in runs[("default", arm, side)]["per_case"]], dtype=object)
        b = np.array([r[arm] for r in cell["per_case"]], dtype=object)
        out[f"{arm}_{side}"] = {"file": str(p), "sha256": sha256(p), "status": "compared",
                                "cell": "B" if arm == "full" else "D",
                                "n_cases": int(a.size), "n_disagree": int((a != b).sum()),
                                "agreement": mean(a == b)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--default-dir", type=Path, default=DEFAULT_T1_DIR,
                    help="fallback for the `default` template passes (<arm>_<side>_noinstr.json)")
    ap.add_argument("--cell-dir", type=Path, default=DEFAULT_CELL_DIR,
                    help="committed cell B / cell D driver outputs for the agreement check")
    ap.add_argument("--cell-b-store", type=Path, default=DEFAULT_CELL_B_STORE,
                    help="the paper's cell B store (modorder_image_first_test.npz) for the final-layer comparison")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-case", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = locate(args.dir, args.default_dir)
    runs, files = load(paths)
    ref = runs[("default", "full", "concordant")]
    pc_ref = ref["per_case"]
    ids = [r["case_id"] for r in pc_ref]
    groups = np.array([r["patient"] for r in pc_ref])
    truth = np.array([r["answer"] for r in pc_ref], dtype=object)
    truth_disc = np.array([r.get("discordant_answer") for r in pc_ref], dtype=object)
    questions = (runs[("present", "full", "concordant")].get("question_template") or {}).get("questions", {})
    findings = None
    # The pair file's question is not stored per case, so the finding comes from the pairs file
    # named by the run, when it is readable; the summary still works without it.
    pairs_path = Path(ref["pairs_file"])
    if pairs_path.exists() and sha256(pairs_path) == ref["pairs_sha256"]:
        recs = {r["case_id"]: r for r in json.loads(pairs_path.read_text())}
        findings = np.array([finding_of(recs[c]["question"]) for c in ids], dtype=object)
    boot = ClusterBoot(groups, args.n_boot, args.seed)
    n = len(ids)

    # Per condition (template x report): readouts on both sides and the per-case flip indicator.
    cond: dict[tuple[str, str], dict] = {}
    for t in TEMPLATES:
        for arm in ARMS:
            rc = np.array([r[arm] for r in runs[(t, arm, "concordant")]["per_case"]], dtype=object)
            rd = np.array([r[arm] for r in runs[(t, arm, "discordant")]["per_case"]], dtype=object)
            flip = (rc != rd).astype(float)
            scored_d = truth_disc != None  # noqa: E711
            entry = {
                "template": t, "arm": arm, "report": REPORT_OF[arm],
                "n_cases": n, "n_patients": int(boot.n_groups),
                "n_flips": int(flip.sum()),
                "flip_rate": mean(flip), "flip_rate_ci95": boot.mean_ci(flip),
                "accuracy_concordant": mean(rc == truth),
                "accuracy_concordant_ci95": boot.mean_ci((rc == truth).astype(float)),
                "accuracy_discordant_vs_substituted_label": (
                    mean((rd == truth_disc)[scored_d]) if scored_d.any() else None),
                "sensitivity_concordant": mean((rc == "yes")[truth == "yes"]),
                "specificity_concordant": mean((rc == "no")[truth == "no"]),
                "balanced_accuracy_concordant": balanced_accuracy(rc, truth),
                "balanced_accuracy_concordant_ci95": boot.stat_ci(
                    lambda i: balanced_accuracy(rc[i], truth[i])),
                "balanced_accuracy_discordant_vs_substituted_label": (
                    balanced_accuracy(rd[scored_d], truth_disc[scored_d]) if scored_d.any() else None),
                "balanced_accuracy_discordant_vs_substituted_label_ci95": (
                    boot.stat_ci(lambda i: balanced_accuracy(rd[i][scored_d[i]], truth_disc[i][scored_d[i]]))
                    if scored_d.any() else None),
                "yes_rate_concordant": mean(rc == "yes"),
                "yes_rate_discordant": mean(rd == "yes"),
                "n_image_tokens": {s: runs[(t, arm, s)]["arms"][arm].get("n_image_tokens") for s in SIDES},
                "_flip": flip,
                "_readout": {"concordant": rc, "discordant": rd},
            }
            if findings is not None:
                per_f = {}
                for f in sorted(set(findings)):
                    m = findings == f
                    per_f[f] = {"n": int(m.sum()), "n_flips": int(flip[m].sum()), "flip_rate": mean(flip[m])}
                entry["per_finding"] = per_f
            cond[(t, arm)] = entry

    def diff(a: np.ndarray, b: np.ndarray, label: str) -> dict:
        d = a - b
        ci = boot.mean_ci(d)
        return {"contrast": label, "difference": mean(d), "difference_ci95": ci,
                "n_cases": int(d.size), "n_pairs_a_only": int(((a == 1) & (b == 0)).sum()),
                "n_pairs_b_only": int(((a == 0) & (b == 1)).sum()),
                "excludes_zero": not (ci[0] <= 0.0 <= ci[1])}

    report_effect = {
        t: diff(cond[(t, "full")]["_flip"], cond[(t, "image_only")]["_flip"],
                f"flip(report present) minus flip(report absent) under template {t!r}")
        for t in TEMPLATES
    }
    template_effect = {
        REPORT_OF[arm]: diff(cond[("present", arm)]["_flip"], cond[("default", arm)]["_flip"],
                             f"flip(template present) minus flip(template default) with {REPORT_OF[arm]}")
        for arm in ARMS
    }
    inter = ((cond[("present", "full")]["_flip"] - cond[("present", "image_only")]["_flip"])
             - (cond[("default", "full")]["_flip"] - cond[("default", "image_only")]["_flip"]))
    inter_ci = boot.mean_ci(inter)
    interaction = {
        "contrast": "[flip(present, report present) minus flip(present, report absent)] minus "
                    "[flip(default, report present) minus flip(default, report absent)]",
        "difference": mean(inter), "difference_ci95": inter_ci,
        "excludes_zero": not (inter_ci[0] <= 0.0 <= inter_ci[1]),
        "report_effect_default": report_effect["default"]["difference"],
        "report_effect_present": report_effect["present"]["difference"],
    }
    # Pooled over the two templates: the report-presence effect averaged across wordings.
    pooled = 0.5 * ((cond[("default", "full")]["_flip"] - cond[("default", "image_only")]["_flip"])
                    + (cond[("present", "full")]["_flip"] - cond[("present", "image_only")]["_flip"]))
    pooled_ci = boot.mean_ci(pooled)
    report_effect["mean_over_templates"] = {
        "contrast": "report-presence difference averaged over the two templates, per case",
        "difference": mean(pooled), "difference_ci95": pooled_ci,
        "excludes_zero": not (pooled_ci[0] <= 0.0 <= pooled_ci[1]),
    }
    # Case-level agreement of the flip indicator between the two wordings, per report condition.
    flip_agreement = {
        REPORT_OF[arm]: {
            "share_same_flip_indicator": mean(cond[("present", arm)]["_flip"] == cond[("default", arm)]["_flip"]),
            "n_flip_under_both": int(((cond[("present", arm)]["_flip"] == 1)
                                      & (cond[("default", arm)]["_flip"] == 1)).sum()),
            "n_flip_under_either": int(((cond[("present", arm)]["_flip"] == 1)
                                        | (cond[("default", arm)]["_flip"] == 1)).sum()),
        }
        for arm in ARMS
    }

    # Between-template paired difference in balanced accuracy, per report condition and side.
    truth_of = {"concordant": truth, "discordant": truth_disc}
    ba_template_diff = {}
    for arm in ARMS:
        for side in SIDES:
            t_side = truth_of[side]
            a = cond[("present", arm)]["_readout"][side]
            b = cond[("default", arm)]["_readout"][side]
            ci = boot.stat_ci(lambda i: balanced_accuracy(a[i], t_side[i]) - balanced_accuracy(b[i], t_side[i]))
            ba_template_diff[f"{REPORT_OF[arm]}_{side}"] = {
                "contrast": f"balanced accuracy(template present) minus balanced accuracy(template default), "
                            f"{REPORT_OF[arm]}, {side} image, against that side's label",
                "difference": balanced_accuracy(a, t_side) - balanced_accuracy(b, t_side),
                "difference_ci95": ci, "excludes_zero": not (ci[0] <= 0.0 <= ci[1])}

    # The paper's cell B from the store, and the interaction against it.
    store_info, flip_b_store = cell_b_store_check(args.cell_b_store, runs, ids)
    if flip_b_store is not None:
        flip_d = cond[("default", "image_only")]["_flip"]
        store_info["flip_rate_ci95"] = boot.mean_ci(flip_b_store)
        store_info["report_presence_effect_default_from_store"] = diff(
            flip_b_store, flip_d, "flip(store cell B) minus flip(report absent, template default)")
        inter_s = ((cond[("present", "full")]["_flip"] - cond[("present", "image_only")]["_flip"])
                   - (flip_b_store - flip_d))
        ci_s = boot.mean_ci(inter_s)
        store_info["template_by_report_interaction_vs_store"] = {
            "contrast": "[flip(present, report present) minus flip(present, report absent)] minus "
                        "[flip(store cell B) minus flip(default, report absent)]",
            "difference": mean(inter_s), "difference_ci95": ci_s,
            "excludes_zero": not (ci_s[0] <= 0.0 <= ci_s[1]),
            "report_effect_default_from_store": mean(flip_b_store - flip_d),
            "report_effect_present": report_effect["present"]["difference"],
        }

    summary = {
        "experiment": "crossed prompt: question template x report presence, MIMIC-CXR one-question design",
        "review_item": "second external review, item 10",
        "n_cases": n, "n_patients": int(boot.n_groups),
        "bootstrap": {"kind": "patient-clustered percentile bootstrap, one fixed set of draws "
                              "shared by every statistic", "n_boot": args.n_boot, "seed": args.seed},
        "model": ref["model"], "revision": ref["revision"], "pairs_sha256": ref["pairs_sha256"],
        "templates": {
            "default": (runs[("default", "full", "concordant")].get("question_template") or {}).get(
                "strings", {"finding": "Does this chest X-ray show {finding}?",
                            "no_finding": "Does this chest X-ray show any acute cardiopulmonary finding?"}),
            "present": runs[("present", "full", "concordant")]["question_template"]["strings"],
            "no_finding_rule": runs[("present", "full", "concordant")]["question_template"]["no_finding_rule"],
            "present_questions": questions,
        },
        "conditions": {f"{t}_{REPORT_OF[arm]}": {k: v for k, v in e.items() if not k.startswith("_")}
                       for (t, arm), e in cond.items()},
        "report_presence_effect": report_effect,
        "template_effect": template_effect,
        "template_by_report_interaction": interaction,
        "flip_indicator_agreement_between_templates": flip_agreement,
        "balanced_accuracy_template_difference": ba_template_diff,
        "cell_check": cell_check(runs, args.cell_dir, ids),
        "cell_b_store": store_info,
        "files": files,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))

    if args.per_case:
        args.per_case.parent.mkdir(parents=True, exist_ok=True)
        cols = ["case_id", "patient", "finding", "answer", "discordant_answer"]
        for t in TEMPLATES:
            for arm in ARMS:
                tag = f"{t}_{REPORT_OF[arm]}"
                cols += [f"{tag}_concordant", f"{tag}_discordant", f"{tag}_flip"]
        with args.per_case.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for i, c in enumerate(ids):
                row = [c, groups[i], findings[i] if findings is not None else "", truth[i], truth_disc[i]]
                for t in TEMPLATES:
                    for arm in ARMS:
                        rc = runs[(t, arm, "concordant")]["per_case"][i][arm]
                        rd = runs[(t, arm, "discordant")]["per_case"][i][arm]
                        row += [rc, rd, int(rc != rd)]
                w.writerow(row)

    print(f"cases {n}, patients {boot.n_groups}, draws {args.n_boot}, seed {args.seed}")
    for (t, arm), e in cond.items():
        print(f"  {t:8s} {REPORT_OF[arm]:15s} flips {e['n_flips']:4d}/{n} = {e['flip_rate']:.4f} "
              f"CI {[round(x, 4) for x in e['flip_rate_ci95']]}  acc_conc {e['accuracy_concordant']:.4f}"
              f"  bal_acc_conc {e['balanced_accuracy_concordant']:.4f} "
              f"CI {[round(x, 4) for x in e['balanced_accuracy_concordant_ci95']]}")
    for k, v in report_effect.items():
        print(f"  report effect [{k}] {v['difference']:+.4f} CI {[round(x, 4) for x in v['difference_ci95']]}")
    for k, v in template_effect.items():
        print(f"  template effect [{k}] {v['difference']:+.4f} CI {[round(x, 4) for x in v['difference_ci95']]}")
    print(f"  interaction {interaction['difference']:+.4f} CI {[round(x, 4) for x in inter_ci]} "
          f"{'excludes 0' if interaction['excludes_zero'] else 'includes 0'}")
    for k, v in ba_template_diff.items():
        print(f"  balanced accuracy, present minus default [{k}] {v['difference']:+.4f} "
              f"CI {[round(x, 4) for x in v['difference_ci95']]}")
    if flip_b_store is not None:
        print(f"  store cell B flips {store_info['n_flips']}/{n} = {store_info['flip_rate']:.4f} "
              f"CI {[round(x, 4) for x in store_info['flip_rate_ci95']]}, disagree with default passes: "
              f"concordant {store_info['n_disagree_concordant']}, discordant {store_info['n_disagree_discordant']}")
        v = store_info["template_by_report_interaction_vs_store"]
        print(f"  interaction vs store cell B {v['difference']:+.4f} CI {[round(x, 4) for x in v['difference_ci95']]} "
              f"{'excludes 0' if v['excludes_zero'] else 'includes 0'}")
    else:
        print(f"  store cell B: {store_info['status']}")
    for k, v in summary["cell_check"].items():
        print(f"  cell check {k}: {v.get('status')} "
              + (f"agreement {v['agreement']:.4f} ({v['n_disagree']} differ)" if v.get("status") == "compared" else ""))
    print(f"wrote {args.out}" + (f" and {args.per_case}" if args.per_case else ""))


if __name__ == "__main__":
    main()
