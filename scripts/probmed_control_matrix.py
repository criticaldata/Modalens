#!/usr/bin/env python3
"""ProbMed control matrix (#276): one table, columns matching the MIMIC arms #264-#273.

Mirrors scripts/vqarad_control_matrix.py: assembles the ten-arm table from committed lane results,
attaching a bootstrap 95% CI (the shared modalens.stats helper, seed 0) to every cell that has
per-case data. Local only, no model, no GPU. Every row resolves to exactly one of:

    run      - the arm ran on ProbMed; point estimate with CI
    adapted  - the arm ran with a substitution, which is named in the row
    blocked  - cannot run on this lane, with the blocker named
    pending  - not yet run

Two ProbMed-specific things a reader of the cross-lane table has to know, so they are emitted in
the header rather than left to a footnote:

1. ProbMed's manipulation is a QUESTION swap, not an image swap. Its headline is false-premise
   acceptance (FPA) scored per question, not `image_ignoring`. The agreement statistic that the
   image-swap lanes report sits *entirely on its bias floor* here (observed 0.3113 against a
   two-marginal floor of 0.3190), so it must not be placed in the same column as theirs (#418).
2. The blank-image control cannot carry a content claim on this lane: blanking drops the gt side
   from 0.9206 to 0.0396 yes, i.e. it induces a blanket "no". The image-content evidence comes
   from the mismatched-image and graded-corruption arms instead.
"""
from __future__ import annotations

import json
import math
import sys
from glob import glob
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modalens.stats import bootstrap_ci  # noqa: E402

RES = ROOT / "results/probmed"
BASELINE_FPA = 0.2848        # 27B, real image, full test split
GT_ACCURACY = 0.9206
EXPECTED_PROBMED_PAIRS = 6158
EXPECTED_FROZEN_REPLICATION_PAIRS = 20502  # strict raw-id-disjoint image-field cohort


def latest(pattern: str):
    hits = sorted(glob(str(RES / pattern)))
    return Path(hits[-1]) if hits else None


def load(pattern: str):
    p = latest(pattern)
    if p is None:
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def load_completed_summary(pattern: str, schema: str, *, expected_pairs: int | None = None):
    """Load a summary only when its sibling run record says the run completed.

    The matrix is a committed evidence index, so a partially written summary or an arbitrary
    JSON file must not silently turn a pending arm into a completed one.  Full-split arms also
    declare their expected pair count here; this prevents a two-GPU slice being promoted by
    accident.
    """
    path = latest(pattern)
    if path is None:
        return None
    try:
        summary = json.loads(path.read_text())
        record = json.loads((path.parents[1] / "run.json").read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if record.get("status") != "completed" or summary.get("schema") != schema:
        return None
    if expected_pairs is not None and summary.get("n_pairs") != expected_pairs:
        return None
    return summary


def metric_text(summary: dict, name: str, *, include_n: bool = False) -> str | None:
    value = summary.get(name)
    if not isinstance(value, dict):
        return None
    estimate, low, high = (value.get(key) for key in ("estimate", "low", "high"))
    if not all(isinstance(item, (int, float)) and math.isfinite(float(item))
               for item in (estimate, low, high)):
        return None
    text = f"{float(estimate):.3f} [{float(low):.3f}, {float(high):.3f}]"
    if include_n:
        n = value.get("n")
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            text += f" (n={n})"
    return text


def ci(values) -> tuple[float, float, float]:
    a = np.asarray(values, dtype=float)
    c = bootstrap_ci(a, seed=0)
    return c.point, c.low, c.high


def cell(vals, fmt="{:.3f}") -> str:
    if vals is None or len(vals) == 0:
        return "-"
    p, lo, hi = ci(vals)
    return f"{fmt.format(p)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def yes_flags(records, cond, level=None):
    """1/0 per case for 'answered yes' under a condition, for the arms per-case files."""
    sel = [r for r in records
           if r.get("condition") == cond and (level is None or r.get("level") == level)]
    return [1.0 if r.get("answer") == "yes" else 0.0 for r in sel]


def shared_image_swap_row(summary: dict | None) -> dict | None:
    """Describe the decisive cross-image diagnostic without promoting it to a ten-arm cell.

    The ten-arm matrix mirrors the controls for the original ProbMed question-swap lane.
    The shared primary hypothesis is instead tested by a separate decisive cross-image
    subset. Keeping this row lane-specific makes the new evidence visible while preserving
    the estimand boundary: it is a logit-lens diagnostic with incomplete coverage, and its
    terminally saturated medians cannot be reported as a median-separation confirmation.
    """
    if not isinstance(summary, dict):
        return None
    required = ("n_cases", "final_answer_flip_rate", "image_ignoring_rate",
                "n_image_ignoring", "median_commitment_layer_ignoring",
                "median_commitment_layer_grounded")
    if any(key not in summary for key in required):
        return None
    n = summary["n_cases"]
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return None
    try:
        flip = float(summary["final_answer_flip_rate"])
        ignoring = float(summary["image_ignoring_rate"])
        n_ignoring = int(summary["n_image_ignoring"])
        median_ignoring = float(summary["median_commitment_layer_ignoring"])
        median_grounded = float(summary["median_commitment_layer_grounded"])
    except (TypeError, ValueError):
        return None
    return {
        "row": "Shared decisive image-swap diagnostic (lane-specific)",
        "value": (f"flip {flip:.3f} | ignoring {ignoring:.3f} ({n_ignoring}/{n}) | "
                  f"commitment medians {median_ignoring:.0f}/{median_grounded:.0f}"),
        "note": ("Validated opposite-answer cross-image subset, not a question-swap FPA "
                 "control and not counted in the ten-arm coverage total. Coverage is "
                 f"{n / 6158:.1%} ({n}/{6158}); the logit-lens medians are terminally "
                 "saturated, so this supports a lower-tail diagnostic rather than a "
                 "median-separation confirmation."),
    }


def main() -> None:
    arms = load("*probmed-image-arms*/metrics/per_case.json")
    blank = load("analyses/blank_control_27b.json")
    probe_adv = (load("analyses/probe_adversarial_27b_bf16.json")
                 or load("probe_adversarial_27b_bf16.json")
                 or load("analyses/probe_adversarial_27b.json")
                 or load("probe_adversarial_27b.json"))
    fpa = load("*full-seed0/metrics/probmed_fpa_corrected.json")
    plaus = load("*full-seed0/metrics/probmed_plausibility_proxy.json")
    cib = load("*full-seed0/metrics/probmed_ci_and_bias.json")
    causal = load("*causal-arms-graded*/metrics/summary.json")
    crossimage = load("*crossimage*/metrics/summary.json")
    open_ended = load_completed_summary(
        "*probmed-open-ended*/metrics/summary.json",
        "probmed-open-ended-polarity-v1",
        expected_pairs=EXPECTED_PROBMED_PAIRS,
    )
    condition_accuracy = load_completed_summary(
        "*probmed-condition-accuracy*/metrics/summary.json",
        "probmed-question-swap-condition-accuracy-v1",
        expected_pairs=EXPECTED_PROBMED_PAIRS,
    )
    frozen_replication = load_completed_summary(
        "*probmed-frozen-replication*/metrics/summary.json",
        "probmed-frozen-replication-v1",
        expected_pairs=EXPECTED_FROZEN_REPLICATION_PAIRS,
    )

    rows = []

    def add(arm, issue, status, value, note):
        rows.append({"arm": arm, "issue": issue, "status": status, "value": value, "note": note})

    # 1 / #302 steering positive control (mirrors #264)
    if causal and causal.get("steering_positive_control"):
        sp = causal["steering_positive_control"]
        fr = sp["flip_rate"]
        dom = {k: v for k, v in fr.items() if k.startswith("dom")}
        rnd = {k: v for k, v in fr.items() if k.startswith("random")}
        add("Steering positive control", "#302", "run",
            "dom " + " ".join(f"{k.split('@')[1]}:{v:.3f}" for k, v in sorted(dom.items()))
            + " | random " + " ".join(f"{k.split('@')[1]}:{v:.3f}" for k, v in sorted(rnd.items())),
            "FAILS its own ceiling test, and informatively. The answer-axis difference-of-means "
            "direction, pushed against each case's own prediction at L"
            f"{sp['layer']}, is beaten by a magnitude-matched RANDOM direction at every scale. "
            "Scales are multiples of the median residual norm "
            f"({sp.get('median_residual_norm', 0):.0f}), not of ||DOM||. Read with the probe "
            "(AUROC 0.989 at the same layer): the signal is decodable but not manipulable along "
            "this direction, so no steering claim on this lane is supported.")
    else:
        add("Steering positive control", "#302", "pending", "-", "causal-arms run not found")

    # 2 / #303 text-side perturbation symmetry (mirrors #265)
    add("Text-side perturbation symmetry", "#303", "adapted",
        f"{BASELINE_FPA:.3f}" if fpa else "-",
        "ProbMed's PRIMARY manipulation is already a text-side perturbation (gt vs hallucinated "
        "question, image fixed), so the lane's headline FPA IS this arm rather than a control on it")

    # 3 / #304 modality-ablation control (mirrors #266)
    if arms:
        v = yes_flags(arms, "grayscale", 0)
        # ProbMed's PNGs are already 8-bit greyscale (PIL mode "L", verified on the source files),
        # so a greyscale ablation is close to a no-op here and its ~null result is an artifact of
        # the dataset rather than evidence the model ignores colour. Recorded as degenerate so the
        # cross-lane table does not read it as a run control.
        add("Modality-ablation control", "#304", "adapted (degenerate)" if v else "pending", cell(v),
            "greyscale ablation is a NEAR NO-OP on this lane: the source images are already "
            "mode-L 8-bit greyscale, so this cell is not informative and must not be read as a "
            "null grounding result. A ProbMed-appropriate substitute would ablate modality cues "
            "rather than colour.")
    else:
        add("Modality-ablation control", "#304", "pending", "-", "image-arms run not yet committed")

    # 4 / #305 attention knockout to image tokens (mirrors #267)
    if causal and causal.get("attention_knockout"):
        ak = causal["attention_knockout"]
        curve = ak["fpa_by_mask_fraction"]
        add("Attention knockout (image tokens)", "#305", "adapted (graded)",
            f"base {ak['fpa_baseline']:.3f} -> " + " ".join(f"{k}:{v:.3f}" for k, v in curve.items()),
            "GRADED rather than all-or-nothing: a ProbMed prompt is 281 tokens of which 256 are "
            "image, so a full knockout deletes 91% of the input and the model degenerates (1.0 "
            "masking gives 0.919 while the blank image gives 0.030 -- same absent information, "
            "opposite defaults). Read the curve: masking up to 75% of image tokens moves FPA only "
            "0.304 -> 0.358, which is the presence-not-content finding at the mechanism level. "
            "The 1.0 point is the documented degenerate endpoint, not an estimate. A count-matched "
            "non-image control is impossible above ~5% here (25 text tokens against 256 image), so "
            "the text anchor bounds the low end only.")
    else:
        add("Attention knockout (image tokens)", "#305", "pending", "-", "causal-arms run not found")

    # 5 / #306 grounded-case mining (mirrors #268)
    gm = load("*image-arms*/metrics/probmed_grounded_mining.json")
    if gm:
        add("Grounded-case mining", "#306", "adapted",
            f"grounded {gm['grounded_rate']:.3f} | FPA {gm['fpa_grounded_subset']:.3f} grounded "
            f"vs {gm['fpa_ungrounded_subset']:.3f} ungrounded",
            "adapted, not replicated: the image-swap lanes mine grounded cases to escape a "
            "small-n pool ceiling and this lane has none (6158 pairs / 1718 images). Grounded "
            "here = the answer changes under a mismatched image. The grounded subset "
            "hallucinates ~3x more than the ungrounded one, so image-sensitivity tracks error "
            "rather than accuracy.")
    else:
        add("Grounded-case mining", "#306", "pending", "-", "grounded-mining output not found")

    # 6 / #307 open-ended generation (mirrors #269)
    if open_ended:
        fpa_text = metric_text(open_ended, "false_premise_acceptance", include_n=True)
        gt_text = metric_text(open_ended, "gt_accuracy", include_n=True)
        flip_text = metric_text(open_ended, "pair_polarity_flip", include_n=True)
        if not all((fpa_text, gt_text, flip_text)):
            add("Open-ended generation", "#307", "pending", "-",
                "artifact exists but is missing a complete polarity summary; matrix fails closed")
        else:
            add("Open-ended generation", "#307", "adapted",
                f"FPA {fpa_text} | gt {gt_text} | flip {flip_text}",
                ("ProbMed-specific free-text arm: polarity is scored only when each response "
                 "begins with yes/no; the remainder is unscorable, so the three displayed "
                 "rates have their own denominators. On this run, open-ended gt accuracy is "
                 f"{open_ended.get('gt_accuracy', {}).get('estimate'):.3f} on "
                 f"n={open_ended.get('gt_accuracy', {}).get('n')}, versus forced-choice "
                 f"{GT_ACCURACY:.3f} on the full set; the difference is conditional on "
                 f"parsing (unscorable-pair rate {open_ended.get('unscorable_pair_rate'):.3f}). "
                 "Exact-string stability is reported in the committed summary; this is not a "
                 "semantic free-form grounding score."))
    else:
        add("Open-ended generation", "#307", "pending", "-",
            "requires a complete full-test free-text artifact; matrix fails closed on slices")

    # 7 / #308 clinical consequence (mirrors #270)
    if condition_accuracy:
        gt_text = metric_text(condition_accuracy, "gt_accuracy")
        fpa_text = metric_text(condition_accuracy, "false_premise_acceptance")
        flip_text = metric_text(condition_accuracy, "question_side_flip_rate")
        if not all((gt_text, fpa_text, flip_text)):
            add("Clinical consequence", "#308", "pending", "-",
                "artifact exists but is missing a complete condition summary; matrix fails closed")
        else:
            add("Clinical consequence", "#308", "adapted",
                f"gt {gt_text} | FPA {fpa_text} | flip {flip_text}",
                ("Adapted ProbMed condition axis: the question-side intervention is evaluated "
                 "with the existing final-layer yes/no readout rather than a clinical outcome. "
                 "It reuses the complete 27B store and is clustered by image group, so it is "
                 "evidence about this binary VQA condition, not clinical consequence."))
    else:
        add("Clinical consequence", "#308", "pending", "-",
            "requires a complete condition-accuracy artifact; matrix fails closed")

    # 8 / #309 abstention regime sweep (mirrors #271)
    if probe_adv:
        add("Abstention regime sweep", "#309", "adapted",
            f"AURC {probe_adv['best_layer_aurc']:.3f} vs base {probe_adv['base_error_aurc']:.3f}",
            f"risk-coverage from the adversarial probe at L{probe_adv['best_layer']}; a full "
            "coverage-threshold sweep is not yet run")
    else:
        add("Abstention regime sweep", "#309", "pending", "-", "probe output not found")

    # 9 / #310 graded corruption dose-response (mirrors #272)
    if arms:
        parts = []
        for kind in ("blur", "noise"):
            lv = sorted({r["level"] for r in arms if r.get("condition") == kind})
            pts = [f"{x}:{np.mean(yes_flags(arms, kind, x)):.3f}" for x in lv
                   if yes_flags(arms, kind, x)]
            if pts:
                parts.append(f"{kind} " + " ".join(pts))
        add("Graded corruption dose-response", "#310", "run" if parts else "pending",
            "; ".join(parts) if parts else "-",
            "blur radius 1/2/4/8 and noise sigma 10/25/50/100, the same kinds and levels as "
            "scripts/vqarad_corruption.py so the curves are comparable")
    else:
        add("Graded corruption dose-response", "#310", "pending", "-", "image-arms run not committed")

    # 10 / #311 frozen-protocol replication (mirrors #273)
    if frozen_replication:
        fpa_text = metric_text(frozen_replication, "false_premise_acceptance")
        gt_text = metric_text(frozen_replication, "gt_accuracy")
        flip_text = metric_text(frozen_replication, "question_side_flip_rate")
        if not all((fpa_text, gt_text, flip_text)):
            add("Frozen-protocol replication", "#311", "pending", "-",
                "fresh cohort exists, but the committed aggregate is incomplete; matrix fails closed")
        else:
            # The fresh cohort does not reproduce the cached #308 cohort's numbers, and a
            # matrix-only reader sees the two rows one under the other; say so here, from the
            # two committed summaries, so the rows cannot be read as confirming each other.
            shift = ""
            if condition_accuracy:
                def _est(summary, name):
                    value = summary.get(name)
                    return float(value["estimate"]) if isinstance(value, dict) else None
                cached = [_est(condition_accuracy, k) for k in
                          ("gt_accuracy", "false_premise_acceptance", "question_side_flip_rate")]
                fresh = [_est(frozen_replication, k) for k in
                         ("gt_accuracy", "false_premise_acceptance", "question_side_flip_rate")]
                if None not in cached and None not in fresh:
                    shift = (
                        f" Its point estimates are NOT a reproduction of the cached 6158-pair 27B "
                        f"cohort in the #308 row (gt {fresh[0]:.3f} vs {cached[0]:.3f}, FPA "
                        f"{fresh[1]:.3f} vs {cached[1]:.3f}, flip {fresh[2]:.3f} vs {cached[2]:.3f}); "
                        "the cohort is drawn from raw release rows the curated manifest never "
                        "covered, so read this row as an external-cohort replication of the "
                        "adapted arm, not as confirming the #308 row and not as a pooled estimate."
                    )
            add("Frozen-protocol replication", "#311", "adapted (fresh holdout)",
                f"FPA {fpa_text} | gt {gt_text} | flip {flip_text}",
                ("ProbMed's native intervention is a same-image question swap, so this is the "
                 "faithful lane adaptation of the frozen replication arm. The cohort is newly "
                 "selected from the broader gated release, strictly absent from the cached "
                 "raw-id union used by the selection rule; image-path disjointness is not "
                 "asserted, and it is not a subdivision presented as new "
                 "evidence. CIs are clustered by image group." + shift))
    else:
        add("Frozen-protocol replication", "#311", "pending", "-",
            "fresh raw-release cohort is selected; GPU inference and aggregate are not yet committed")

    # --- lane-specific rows that are not part of the shared ten ---
    extra = []
    if arms:
        v = yes_flags(arms, "mismatched_image")
        extra.append({
            "row": "Mismatched-image control (ProbMed-specific)",
            "value": cell(v),
            "note": ("real image from a DIFFERENT image group, same question. This is the image-"
                     f"CONTENT control; compare against the real-image baseline {BASELINE_FPA:.4f}. "
                     "The blank-image ablation cannot serve here because blanking induces a "
                     f"blanket 'no' (gt side falls {GT_ACCURACY:.4f} -> 0.0396 yes).")})
    if blank:
        extra.append({
            "row": "Blank-image control (text-prior exclusion only)",
            "value": f"{blank['by_polarity']['adversarial']['blank_says_yes_rate']:.4f}",
            "note": "excludes a pure text prior; does NOT establish image-content use, see above"})
    tl = load("*tunedlens-full-seed0/metrics/probmed_fpa_corrected.json")
    if tl:
        extra.append({
            "row": "Tuned-lens confirmatory cell (#226)",
            "value": f"FPA {tl['pooled']['false_premise_acceptance_rate']:.4f} (logit lens 0.2848)",
            "note": ("RUN but NOT usable as a headline. The GL-03 lens is a WikiText interim "
                     "checkpoint and is unfaithful at the FINAL layer on this lane: its last-layer "
                     "answer matches the model's own out.logits on only 0.6069 of gt cases and "
                     "0.7800 of adversarial cases, so its FPA measures the translator rather than "
                     "the model. Separately the pre-registered hypothesis is degenerate here: the "
                     "median commitment layer is 62 for BOTH groups, as under the logit lens.")})
    if plaus:
        extra.append({
            "row": "Premise plausibility (#109 proxy)",
            "value": f"entity {plaus.get('plausible_fraction')}",
            "note": plaus.get("STATUS", "")})
    if cib:
        p = cib.get("pooled", {})
        extra.append({
            "row": "Response-bias floor (#418)",
            "value": (f"agreement {p.get('answer_agreement_rate', float('nan')):.4f} vs "
                      f"two-marginal floor "
                      f"{p.get('agreement_expected_from_bias_alone', float('nan')):.4f} "
                      f"(excess {p.get('agreement_excess_over_bias_floor', float('nan')):+.4f})"),
            "note": ("ProbMed's agreement statistic is entirely floor; the shared pooled-p "
                     "bias_floor() is the wrong null on a question swap (see PR #421)")})
    diagnostic = shared_image_swap_row(crossimage)
    if diagnostic:
        extra.append(diagnostic)

    out_dir = RES / "control-matrix-276"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "lane": "probmed",
        "manipulation": "adversarial question swap (same image); NOT an image swap",
        "headline_metric": "false-premise acceptance (FPA), scored per question",
        "baseline_fpa_real_image": BASELINE_FPA,
        "do_not_pool_warning": (
            "ProbMed's agreement/image_ignoring number sits on its bias floor and measures a "
            "different axis; do not place it in the image-swap lanes' image_ignoring column."),
        "arms": rows,
        "lane_specific_rows": extra,
        "n_rows": len(rows),
        "n_run": sum(1 for r in rows if r["status"] == "run"),
        "n_adapted": sum(1 for r in rows if r["status"].startswith("adapted")),
        "n_pending": sum(1 for r in rows if r["status"] == "pending"),
        "n_blocked": sum(1 for r in rows if r["status"] == "blocked"),
    }
    (out_dir / "matrix.json").write_text(json.dumps(payload, indent=2))

    w = max(len(r["arm"]) for r in rows) + 2
    print(f"{'arm':<{w}}{'issue':<8}{'status':<10}value")
    print("-" * (w + 40))
    for r in rows:
        print(f"{r['arm']:<{w}}{r['issue']:<8}{r['status']:<10}{r['value']}")
    print()
    for e in extra:
        print(f"  {e['row']}: {e['value']}")
    print(f"\nrun={payload['n_run']} adapted={payload['n_adapted']} "
          f"pending={payload['n_pending']} blocked={payload['n_blocked']}")
    print(f"wrote {out_dir / 'matrix.json'}")


if __name__ == "__main__":
    main()
