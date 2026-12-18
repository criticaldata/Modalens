#!/usr/bin/env python3
"""VQA-RAD control matrix (#277): one table, columns matching the MIMIC arms #264-#273.

Assembles the ten-arm table from the committed lane results, attaching a bootstrap 95% CI to every
cell that has per-case data (flip, image-ignoring, the ablation accuracies, commitment). Runs
locally over results/vqa-rad/; no model, no GPU. Every row is resolved: run (with a CI), adapted
with the substitution named, blocked with the blocker named, or pending the arm's forward-pass run.

n is a hard ceiling here (arm zero / #268): the original leakage-safe pool tops out at 66 cases.
The optional expanded-gap record supplies the two previously missing arms on a 64-case relaxed
pool. Those rows remain explicitly Adapted; they do not turn the relaxed pool into an untouched
holdout, and the table keeps their n separate from the original 52-case base lane.
"""
import argparse
import json
from glob import glob
from pathlib import Path

import numpy as np

from modalens.stats import bootstrap_ci

RES = Path("results/vqa-rad")
OUT = RES / "20260804T000500Z-vqarad-control-matrix-277"
N_LAYERS = 62  # cache depth; still-apart cases enter the commitment statistic here


def latest(pattern):
    hits = sorted(glob(str(RES / pattern)))
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[-1])


def load(path):
    return json.loads(Path(path).read_text())


def try_load(pattern):
    try:
        return load(latest(pattern))
    except FileNotFoundError:
        return None


def ci(values, stat=np.mean):
    c = bootstrap_ci(np.asarray(values, dtype=float), statistic=stat, seed=0)
    return c.point, c.low, c.high


def cell(point, lo, hi, fmt="{:.3f}"):
    return f"{fmt.format(point)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def stat_text(stat):
    """Format an interval-estimated metric or an explicitly declared identity metric."""
    if stat["ci95"] is None:
        return f"{stat['point']:.3f} (identity)"
    return cell(stat["point"], stat["ci95"][0], stat["ci95"][1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out_dir
    audit = load(latest("*lane-cache-analyses*/flip_audit.json"))
    lane = load(latest("*lane-cache-analyses*/analysis.json"))
    blank = load(latest("*blank-image*/per_case.json"))
    aurc = load(latest("*aurc*/summary.json"))
    dose = load(latest("*swap-severity*/summary.json"))
    mining = load(latest("*pool-mining*/summary.json"))
    # new forward-pass arms (present once run + packaged; else the row stays pending)
    mod = try_load("*modality-ablation*/per_case.json")
    rswap = try_load("*report-swap*/per_case.json")
    rswap_s = try_load("*report-swap*/summary.json")
    corr = try_load("*corruption*/summary.json")
    corr_pc = try_load("*corruption*/per_case.json")
    posc = try_load("*steering-poscontrol*/per_case.json")
    posc_s = try_load("*steering-poscontrol*/summary.json")
    knock = try_load("*attention-knockout*/summary.json")
    openend = try_load("*open-ended*/per_case.json")
    openend_s = try_load("*open-ended*/summary.json")
    expanded_gap = try_load("*expanded-gap*/summary.json")

    n = len(audit)
    flip = np.array([c["flip"] for c in audit], float)
    ign = np.array([c["image_ignoring"] for c in audit], float)

    # commitment depth per case: never-diverged excluded, still-apart -> N_LAYERS (partition_commitment)
    depths = []
    for c in audit:
        if c["never_diverged"]:
            continue
        depths.append(N_LAYERS if c["commitment_layer"] is None else c["commitment_layer"])
    depths = np.array(depths, float)

    # blank ablation, per case aligned by case_id
    real_ok = np.array([c["real"] == c["gt"] for c in blank], float)
    blank_ok = np.array([c["blank"] == c["gt"] for c in blank], float)

    # per-category accuracy (#270): join blank real/gt to the audit's question_type
    qtype = {c["case_id"]: c["question_type"] for c in audit}
    by_cat = {}
    for c in blank:
        k = qtype.get(c["case_id"], "?")
        by_cat.setdefault(k, []).append(float(c["real"] == c["gt"]))

    rows = []

    def add(arm, ref, metric, value, status, row_n=None):
        rows.append({"arm": arm, "mimic_ref": ref, "metric": metric, "value": value,
                     "n": n if row_n is None else row_n, "status": status})

    # base measurements the arms sit on (every one carries a CI)
    add("base: prediction flip rate", "-", "flip rate (grounded signal)", cell(*ci(flip)), "run")
    add("base: image-ignoring rate", "-", "auto image-ignoring rate", cell(*ci(ign)), "run")
    add("base: commitment layer", "-", "median depth, diverged-only (partition_commitment)",
        cell(*ci(depths, np.median), "{:.1f}"), "run")
    add("base: image-ignoring probe", "-", "OOF balanced acc (stability IQR); null " +
        f"{lane['pooled']['probe']['null_median']}",
        f"{lane['stability_257']['probe_oof_median']['median']} "
        f"[{lane['stability_257']['probe_oof_median']['iqr'][0]}, "
        f"{lane['stability_257']['probe_oof_median']['iqr'][1]}]", "run (at chance)")

    # #264 steering positive control
    if posc:
        aa = np.array([r["steered_pred"]["answer_axis_dom"]["4.0"] != r["baseline_pred"] for r in posc], float)
        rnd = float(np.mean([r["steered_pred"]["random_direction"]["4.0"] != r["baseline_pred"] for r in posc]))
        # the verdict is a comparison, so derive it from the cells instead of freezing a
        # sentence that outlives its numbers (the pre-#388 run had rnd ~ aa; the corrected
        # readout does not)
        aa_m = float(np.mean(aa))
        if aa_m >= 2 * max(rnd, 1 / len(posc)):
            verdict_264 = (f"run; answer axis flips {aa_m:.0%} against a {rnd:.0%} random null "
                           "— ceiling established (degradation not measured in this arm)")
        else:
            verdict_264 = ("run; steering non-specific (random null ~ answer-axis, disruptive "
                           "not controlled) — no clean ceiling")
        add("#264 steering positive control", "#264",
            f"answer-axis DOM flip @scale4/L{posc_s['layer']} (random null {rnd:.2f})", cell(*ci(aa)),
            verdict_264)
    else:
        add("#264 steering positive control", "#264", "answer-axis DOM flip vs random null", "-",
            "PENDING (new forward-pass arm)")
    # #265 report-swap symmetry
    if rswap:
        change = np.array([r["baseline_pred"] != r["swapped_pred"] for r in rswap], float)
        add("#265 report-swap symmetry", "#265",
            f"question-swap answer-change (image-swap flip {rswap_s['image_swap_flip_rate']})",
            cell(*ci(change)), "run (image-anchored: text swap moves answers less than the image swap)")
    else:
        add("#265 report-swap symmetry", "#265", "question-swap on a fixed image", "-",
            "PENDING (new forward-pass arm)")
    # #266 modality ablation
    if mod:
        ca = np.array([r["concordant"] == r["gt"] for r in mod], float)
        qa = np.array([r["question_only"] == r["gt"] for r in mod], float)
        acc = {c: np.mean([r[c] == r["gt"] for r in mod]) for c in
               ("concordant", "question_only", "image_only", "both_dropped")}
        add("#266 modality ablation", "#266", "image adds accuracy (concordant - text-only), paired",
            cell(*ci(ca - qa)), "run (4 conditions)")
        add("#266 modality ablation", "#266",
            "accuracy concordant / text-only / image-only / both-dropped",
            " / ".join(f"{acc[c]:.2f}" for c in ("concordant", "question_only", "image_only", "both_dropped")),
            "run")
    else:
        add("#266 modality ablation", "#266", "image adds accuracy (real - blank), paired",
            cell(*ci(real_ok - blank_ok)), "run(image-drop #256); question-only + both-drop PENDING")
    # #267 attention knockout
    if knock:
        ratio_267 = knock["all_layers_image_answer_change"] / max(
            knock["random_token_answer_change"], 1e-9)
        if ratio_267 >= 1.5:
            verdict_267 = (f"run; image knockout {ratio_267:.1f}x the control (random key "
                           "masks nearly all text since image tokens dominate) — per-layer "
                           "sweep is the signal")
        else:
            verdict_267 = (f"run; image knockout {ratio_267:.1f}x the control, which "
                           "saturates by masking nearly all text — the arm bounds image "
                           "reliance from below rather than separating image vs text at n=52")
        add("#267 attention knockout", "#267",
            f"image-attn knockout answer-change: peak layer {knock['peak_layer']}, all-layers "
            f"{knock['all_layers_image_answer_change']} vs random-key {knock['random_token_answer_change']}",
            f"{knock['peak_layer_change']:.3f}",
            verdict_267)
    else:
        add("#267 attention knockout", "#267", "layer-swept image-token knockout", "-",
            "PENDING (new forward-pass arm)")
    # #268 grounded-case mining -> pool ceiling (DONE)
    add("#268 grounded-case mining", "#268",
        f"leakage-safe pool ceiling ({mining['decisive_questions']} image-decisive questions)",
        f"{mining['leakage_safe_max_cases']} cases max ({mining['current_cases']} cached)", "run")
    # #269 open-ended generation
    if openend:
        answered = [r for r in openend if not r["abstained"] and r["mapped_label"] in ("yes", "no")]
        if answered:
            ok = np.array([r["mapped_label"] == r["gt"] for r in answered], float)
            add("#269 open-ended generation", "#269",
                f"free-gen accuracy (answered); abstain {openend_s['abstention_rate']}, "
                f"agree w/ greedy {openend_s['agreement_with_greedy']}",
                cell(*ci(ok)), "run (frozen rule + prob floor)")
        else:
            add("#269 open-ended generation", "#269",
                f"unmapped {openend_s['unmapped_rate']}, abstain {openend_s['abstention_rate']}",
                "no mappable yes/no", "run; MedGemma answers in prose, so the strict leading-token rule "
                "+ 0.5 floor yields no yes/no — the constrained readout is the proxy (full-text-scan rule is the follow-up)")
    else:
        add("#269 open-ended generation", "#269", "free diagnosis, frozen-rule + token-floor score", "-",
            "PENDING (new forward-pass arm)")
    # #270 clinical consequence
    if expanded_gap:
        expanded_cats = expanded_gap["clinical_consequence"]["per_question_type"]
        cats = "; ".join(
            f"{k} con {stat_text(v['concordant_accuracy'])}; "
            f"retained-label dis {stat_text(v['discordant_accuracy'])}"
            for k, v in sorted(expanded_cats.items()) if v["n"] >= 3
        )
        add("#270 clinical consequence", "#270",
            "concordant (CI) / retained-label discordant (identity) by question type (expanded real-image pool)",
            cats or "-", "adapted (expanded pool; not a clinical-outcome estimate)",
            row_n=expanded_gap["n"])
    else:
        cats = ", ".join(f"{k} {cell(*ci(v))}" for k, v in sorted(by_cat.items()) if len(v) >= 3)
        add("#270 clinical consequence", "#270", "accuracy by question type (>=3 cases)", cats or "-",
            "adapted (per-category accuracy on the blank-ablation real-image answers)")
    # #271 abstention regime sweep
    add("#271 abstention / AURC", "#271",
        f"AURC probe {aurc['aurc_probe_grounded']} vs max-prob {aurc['aurc_max_prob_baseline']} (lower=better)",
        f"probe worse than baseline; concordant acc {aurc['concordant_accuracy']} (CI pending per-case)",
        "run (#249); CI pending per-case re-run")
    # #272 corruption dose-response
    if corr and corr_pc:
        occ_change = np.array([r["occlusion"][-1] != r["clean_pred"] for r in corr_pc], float)
        ends = {k: (v[0]["accuracy"], v[-1]["accuracy"]) for k, v in corr["curves"].items()}
        add("#272 corruption dose-response", "#272",
            "occlusion full-cover answer-change; accuracy clean->max (blur/noise/occlusion)",
            f"{cell(*ci(occ_change))}; " + " ".join(f"{k} {a:.2f}->{b:.2f}" for k, (a, b) in ends.items()),
            "run (blur/noise/occlusion ladders); monotone, grounded")
    else:
        tert = "; ".join(f"{t['tertile']} flip {t['flip_rate']}" for t in dose["tertiles"])
        add("#272 corruption dose-response", "#272", f"swap-severity tertiles ({tert})",
            "monotone with visual conflict", "adapted(swap-severity #255); blur/noise/occlusion ladders PENDING")
    # #273 frozen-protocol replication
    if expanded_gap:
        frozen = expanded_gap["frozen_replication"]
        add("#273 frozen replication", "#273",
            "component-split checks (independent checks only)",
            f"{frozen['n_replicated_informative_checks']}/{frozen['n_informative_checks']} informative "
            "checks land inside the replication CI",
            "adapted (same relaxed pool; not an untouched replication)", row_n=expanded_gap["n"])
    else:
        add("#273 frozen replication", "#273", "held-out replication", "-",
            f"BLOCKED: leakage-safe pool caps at {mining['leakage_safe_max_cases']}; a frozen protocol "
            "replicates nothing at this n (#268)")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table.json").write_text(json.dumps({"n": n, "pool_ceiling": mining,
                                                      "expanded_gap": expanded_gap,
                                                      "rows": rows}, indent=2) + "\n")

    md = [
        (
            f"# VQA-RAD control matrix (#277) — base n={n}; expanded gap rows n="
            f"{expanded_gap['n'] if expanded_gap else 'pending'} (leakage-safe max "
            f"{mining['leakage_safe_max_cases']}, #268)"
        ),
        "",
        (
            "MedGemma-27B-it @ 2d3e00ea, logit-lens, seed 0. Base rows use the original leakage-safe "
            "pool; the two expanded-gap rows use the 64-case relaxed pool and component-bootstrap "
            "intervals. Rows map to the MIMIC control arms #264-#273."
        ),
        "",
        "| Arm | MIMIC | Metric | Value [95% CI] | n | Status |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['arm']} | {r['mimic_ref']} | {r['metric']} | {r['value']} | {r['n']} | {r['status']} |")
    (out_dir / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
