#!/usr/bin/env python3
"""Causal arbitration of the lens commitment disagreement (EXP-M50 #405).

#91 found Pearson r = -0.09 between logit-lens and tuned-lens commitment layers. A
correlation cannot say which instrument is right. This asks the model: inject the same
steering vector at each case's logit-lens layer (arm A) and at its tuned-lens layer (arm B),
and see which moves more answers.

Four arms, per (finding, case) question, at matched vector norm:
  A  inject at the case's logit-lens commitment layer
  B  inject at the case's tuned-lens commitment layer
  C  inject strictly between the two (neither lens's answer, controls for depth)
  D  magnitude-matched RANDOM direction at arm A's layer (null)

Without C, an A-vs-B difference cannot be told apart from "deeper layers move answers more".
Without D, any movement could be representation disruption rather than steering.

PRIMARY ENDPOINT IS SELECTIVE FLIP, NOT RAW FLIP. #392 is the cautionary case and it is
recent: its answer-axis arm reported a 57.0% flip and looked like a clean ceiling PASS, but
degradation at the same scale was 50.8%, leaving ~6 points of real signal against a 20-point
bar. A raw flip rate cannot distinguish steering from breaking the model, so every arm here
measures degradation alongside flips and the contrast is run on flips NOT explained by
degradation. An earlier version of this harness measured flips only, which would have
reproduced exactly the defect #392 was asked to fix.

Definitions, fixed here so they cannot drift:
  flip        the answer changed under injection, over all cases in the arm
  degradation the answer went from correct to incorrect, over cases that started correct
  selective   flip minus degradation, the movement not attributable to the model falling over

Readout is ``out.logits`` directly, never ``head(norm(hidden_states[-1]))``, which
double-norms on Gemma3 (#382/#388, fixed project-wide in #390).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from modalens.cache import ReadoutStore
from modalens.controls import random_unit_direction
from modalens.stats import benjamini_hochberg, bootstrap_ci, paired_bootstrap_diff_ci
from modalens.steer import difference_of_means_direction
from modalens.trajectory import analyze_case

MODEL = "google/medgemma-27b-it"
REVISION = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
ANSWERS = ["yes", "no"]


def stratified_sample(cases: list[dict], n_target: int, seed: int) -> list[dict]:
    """Proportional-by-finding subsample, drawn with a fixed seed.

    The full pool is ~3333 questions, but a paired binary contrast is powered by its
    DISCORDANT pairs rather than by n, and a few hundred of those is enough to detect any
    asymmetry large enough to change which lens the project reports. Sampling keeps the cost
    proportionate on a shared cluster. Proportional allocation preserves the finding mix, so
    the sample is not quietly dominated by whichever finding happened to yield most cases.
    """
    if n_target >= len(cases):
        return list(cases)
    by_finding: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        by_finding[case["finding"]].append(case)

    rng = np.random.default_rng(seed)
    picked: list[dict] = []
    for finding in sorted(by_finding):
        group = by_finding[finding]
        take = max(1, round(n_target * len(group) / len(cases)))
        take = min(take, len(group))
        idx = rng.choice(len(group), size=take, replace=False)
        picked.extend(group[i] for i in sorted(idx))
    # proportional rounding can overshoot; trim deterministically rather than re-drawing
    if len(picked) > n_target:
        keep = rng.choice(len(picked), size=n_target, replace=False)
        picked = [picked[i] for i in sorted(keep)]
    return picked


def load_ground_truth(manifest_dir: Path, findings: set[str]) -> dict[tuple[str, str], str]:
    """(finding, case_id) -> gold answer, for the degradation denominator.

    Degradation is "was correct, now is not", so it is undefined without ground truth. Blank
    answers are skipped rather than scored, since a blank is missing truth and counting it as
    wrong would inflate degradation.
    """
    gold: dict[tuple[str, str], str] = {}
    for finding in sorted(findings):
        path = manifest_dir / f"mimic_test_{finding}.csv"
        if not path.is_file():
            continue
        with path.open() as fh:
            for row in csv.DictReader(fh):
                answer = str(row.get("answer", "")).strip().lower()
                if answer:
                    gold[(finding, str(row["case_id"]))] = answer
    return gold


def fit_direction(store_path: str, layer: int) -> np.ndarray:
    """Difference-of-means "look at the image" direction at ``layer``, from a TRAIN store.

    Fitted on the train split so it is disjoint from the cases being steered; fitting on the
    steered cases would leak. The store must be #403-clean, because a legacy float16 store
    holds inf above layer ~50 and standardizing that yields nan, i.e. a silently meaningless
    direction at exactly the depths this experiment injects at.
    """
    store = ReadoutStore.load(store_path)
    residual = store.residuals_as_float32()
    if residual is None:
        raise SystemExit(f"{store_path} has no residuals; cannot fit a direction")
    if not np.isfinite(residual[:, layer, :]).all():
        raise SystemExit(
            f"{store_path} carries non-finite residuals at layer {layer} (#403). Re-cache "
            f"under the bfloat16 fix before fitting a direction here.")
    con, dis = np.asarray(store.concordant), np.asarray(store.discordant)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(store.case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(store.case_ids))]
    ignoring = np.array([t.image_ignoring for t in traj], dtype=bool)
    return difference_of_means_direction(residual[:, layer, :], ignoring).unit


@torch.inference_mode()
def predict(model, inputs, answer_ids, inner=None, layer=None, vec=None) -> int:
    """Answer index under an optional residual injection at ``layer``."""
    handle = None
    if vec is not None:
        # the injected vector must live on the layer's OWN shard: under device_map sharding
        # model.device and the layer's device differ, and the hook would add across devices
        param = next(inner.layers[layer].parameters())
        tensor = torch.tensor(vec, dtype=param.dtype, device=param.device)

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            hidden[:, -1, :] = hidden[:, -1, :] + tensor
            return output

        handle = inner.layers[layer].register_forward_hook(hook)
    try:
        # out.logits, never head(norm(hidden_states[-1])): that double-norms (#382/#388)
        out = model(**inputs, use_cache=False, logits_to_keep=1)
        return int(out.logits[0, -1][answer_ids].argmax())
    finally:
        if handle is not None:
            handle.remove()


def score_arm(records: list[dict]) -> dict:
    """Flip, degradation and selective-flip for one arm.

    ``records`` carry per case: flipped, was_correct, now_correct. Degradation is measured
    only over cases that started correct, since a case that was already wrong cannot be
    degraded; reporting it over all cases would understate the damage.
    """
    if not records:
        return {}
    flips = np.array([r["flipped"] for r in records], dtype=float)
    eligible = [r for r in records if r["was_correct"]]
    degraded = np.array([(not r["now_correct"]) for r in eligible], dtype=float)

    def ci(values):
        if values.size == 0:
            return None
        c = bootstrap_ci(values, statistic=np.mean, seed=0)
        return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
                "n": int(values.size)}

    flip, degr = ci(flips), ci(degraded)
    selective = (round(flip["point"] - degr["point"], 4)
                 if flip and degr else (flip["point"] if flip else None))
    return {
        "n": len(records),
        "flip_rate": flip,
        "degradation_rate": degr,
        "n_degrade_eligible": len(eligible),
        "selective_flip": selective,
        "selective_flip_population": "all of this arm's records at this scale",
        "selective_flip_estimator": "difference of the two aggregate rates",
        "note": ("selective_flip = flip minus degradation; the primary endpoint. A raw flip "
                 "rate cannot separate steering from breaking the model (#392). NOTE this is "
                 "NOT the same number as contrasts_A_vs_B_selective's A_selective / "
                 "B_selective at the same scale, and the two are not meant to agree: this is "
                 "the difference of two aggregate rates over every record this arm has, while "
                 "the contrast averages the PER-CASE selective value over only the cases "
                 "paired with the other arm. Different estimator, different population. Both "
                 "now say which they are, because they did not and a reader had no way to "
                 "tell why arm B reads 0.0788 here and 0.0885 there. Raised by @maximinl on "
                 "#417."),
    }


def _selective(rec: dict) -> float:
    # per case: a flip counts only if it did not also break a correct answer
    if rec["flipped"] and rec["was_correct"] and not rec["now_correct"]:
        return 0.0
    return 1.0 if rec["flipped"] else 0.0


def ab_contrast(arms: dict, scales: list[float]) -> dict:
    """The contrast: A vs B on SELECTIVE flip, paired per case at each scale."""
    contrasts = {}
    for scale in scales:
        a_recs = {(r["finding"], r["case_id"]): r for r in arms["A"][scale]}
        b_recs = {(r["finding"], r["case_id"]): r for r in arms["B"][scale]}
        shared = sorted(set(a_recs) & set(b_recs))
        if len(shared) < 2:
            continue
        a_vec = np.array([_selective(a_recs[k]) for k in shared], dtype=float)
        b_vec = np.array([_selective(b_recs[k]) for k in shared], dtype=float)
        diff = paired_bootstrap_diff_ci(a_vec, b_vec, seed=0)
        contrasts[str(scale)] = {
            "n_paired": len(shared),
            "selective_population": "cases paired across both arms at this scale",
            "selective_estimator": "mean of the per-case selective value",
            "A_selective": round(float(a_vec.mean()), 4),
            "B_selective": round(float(b_vec.mean()), 4),
            "A_minus_B": round(diff.point, 4),
            "ci95": [round(diff.low, 4), round(diff.high, 4)],
            "separates": bool(diff.low > 0 or diff.high < 0),
        }
    return contrasts


def _paired_bootstrap_p(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> float:
    """Two-sided bootstrap p-value for mean(a) - mean(b) == 0, paired per case.

    The CI already says whether zero is excluded; a p-value is needed because a FAMILY of
    three scales is being tested and Benjamini-Hochberg takes p-values, not intervals. One of
    three scales clearing at nominal 95% is close to what three tries produce by chance, which
    is the whole reason this is here. Raised by @duckyquang on #417.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    n = a.size
    obs = float(a.mean() - b.mean())
    centred = (a - b) - (a - b).mean()          # null: the paired difference has mean zero
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        boots[i] = centred[rng.integers(0, n, n)].mean()
    # +1 smoothing so a p-value is never exactly 0, which BH cannot distinguish
    return float((np.sum(np.abs(boots) >= abs(obs)) + 1) / (n_boot + 1))


def restricted_ab_contrast(arms: dict, scales: list[float]) -> dict:
    """A vs B computed on ARM C's case set, so both contrasts sit on one population.

    Arm C is dropped wherever the two lens layers are adjacent, so the winner-vs-C contrast
    runs on a lens-disagreement-selected subset while A-vs-B runs on everything. Comparing a
    2000-case contrast against a 1748-case one as though they were the same test is what
    @duckyquang blocked #417 on. This recomputes A-vs-B on exactly the cases arm C has, so the
    two are comparable. It needs the per-case arm records, which is why they are now persisted.
    """
    out = {}
    for scale in scales:
        c_keys = {(r["finding"], r["case_id"]) for r in arms["C"][scale]}
        a_recs = {(r["finding"], r["case_id"]): r for r in arms["A"][scale] if
                  (r["finding"], r["case_id"]) in c_keys}
        b_recs = {(r["finding"], r["case_id"]): r for r in arms["B"][scale] if
                  (r["finding"], r["case_id"]) in c_keys}
        shared = sorted(set(a_recs) & set(b_recs))
        if len(shared) < 2:
            continue
        a_vec = np.array([_selective(a_recs[k]) for k in shared], dtype=float)
        b_vec = np.array([_selective(b_recs[k]) for k in shared], dtype=float)
        diff = paired_bootstrap_diff_ci(a_vec, b_vec, seed=0)
        out[str(scale)] = {
            "n_paired": len(shared),
            "A_selective": round(float(a_vec.mean()), 4),
            "B_selective": round(float(b_vec.mean()), 4),
            "A_minus_B": round(diff.point, 4),
            "ci95": [round(diff.low, 4), round(diff.high, 4)],
            "separates": bool(diff.low > 0 or diff.high < 0),
        }
    return out


def arm_c_population(arms: dict, cases: list, scales: list[float]) -> dict:
    """Which cases arm C is scored on, and why the rest are missing (#417)."""
    def _adjacent(c):
        la, lb = c["logit_lens_layer"], c["tuned_lens_layer"]
        lo, hi = min(la, lb), max(la, lb)
        return ((lo + hi) // 2) in (la, lb)
    dropped = [c for c in cases if _adjacent(c)]
    kept = [c for c in cases if not _adjacent(c)]
    gaps = sorted({abs(c["logit_lens_layer"] - c["tuned_lens_layer"]) for c in dropped})
    return {
        "rule": ("arm C is dropped when the midpoint of the two lens layers equals one of "
                 "them, which is exactly when they are adjacent. There is no midpoint to "
                 "inject at, so dropping is correct; not recording it was not."),
        "n_sampled": len(cases),
        "n_arm_c_scored": len(kept),
        "n_arm_c_dropped": len(dropped),
        "dropped_layer_gaps": gaps,
        "scored_layer_gap_min": min((abs(c["logit_lens_layer"] - c["tuned_lens_layer"])
                                     for c in kept), default=None),
        "consequence": ("winner-vs-C runs on the subset where the lenses disagree by 2 or "
                        "more layers, which is the subset most favourable to the lens story. "
                        "contrasts_A_vs_B_restricted_to_arm_C puts both on one population."),
    }


def arbitrate_verdict(arms: dict, contrasts: dict, scored: dict, scales: list[float]
                      ) -> tuple[dict, str]:
    """The C-vs-winner contrast and the final verdict, pulled out of ``main`` for testing.

    A vs B separating does not by itself show that WHICH LENS identified the layer matters;
    arm C (a midpoint chosen with no lens at all) has to be beaten too, or the effect is
    explained by layer position rather than by the lens (#417).
    """
    c_contrasts = {}
    for scale, c in contrasts.items():
        winner = "A" if c["A_selective"] >= c["B_selective"] else "B"
        w_recs = {(r["finding"], r["case_id"]): r for r in arms[winner][float(scale)]}
        c_recs = {(r["finding"], r["case_id"]): r for r in arms["C"][float(scale)]}
        shared = sorted(set(w_recs) & set(c_recs))
        if len(shared) < 2:
            c_contrasts[scale] = {"winner": winner, "n_paired": len(shared),
                                   "winner_beats_c": False, "note": "too few paired C cases"}
            continue
        w_vec = np.array([_selective(w_recs[k]) for k in shared], dtype=float)
        c_vec = np.array([_selective(c_recs[k]) for k in shared], dtype=float)
        wc_diff = paired_bootstrap_diff_ci(w_vec, c_vec, seed=0)
        c_contrasts[scale] = {
            "winner": winner,
            "n_paired": len(shared),
            "winner_selective": round(float(w_vec.mean()), 4),
            "C_selective": round(float(c_vec.mean()), 4),
            "winner_minus_C": round(wc_diff.point, 4),
            "ci95": [round(wc_diff.low, 4), round(wc_diff.high, 4)],
            "winner_beats_c": bool(wc_diff.low > 0),
            "p_two_sided": round(_paired_bootstrap_p(w_vec, c_vec), 5),
        }

    # Multiplicity across the scale family. Three scales tested at nominal 95% will show one
    # "significant" cell about as often as not, so an unadjusted 1-of-3 is not a result.
    scored_scales = [s for s, c in c_contrasts.items() if "p_two_sided" in c]
    if len(scored_scales) > 1:
        bh = benjamini_hochberg(np.array([c_contrasts[s]["p_two_sided"] for s in scored_scales]))
        for s, adj, rej in zip(scored_scales, bh.adjusted_p, bh.rejected):
            c_contrasts[s]["p_adjusted_bh"] = round(float(adj), 5)
            c_contrasts[s]["winner_beats_c_bh"] = bool(rej and c_contrasts[s]["winner_minus_C"] > 0)

    separating = [s for s, c in contrasts.items() if c["separates"]]
    # BH-corrected where available, nominal only as a fallback when a single scale was run
    def _beats_c(s):
        c = c_contrasts.get(s, {})
        return c.get("winner_beats_c_bh", c.get("winner_beats_c", False))
    separating_and_beats_c = [s for s in separating if _beats_c(s)]
    nominal_only = [s for s in separating
                    if c_contrasts.get(s, {}).get("winner_beats_c") and not _beats_c(s)]
    best_null = max((scored["D"].get(str(s), {}).get("selective_flip") or 0.0)
                    for s in scales) if scales else 0.0
    best_real = max((scored["A"].get(str(s), {}).get("selective_flip") or 0.0)
                    for s in scales) if scales else 0.0

    if best_real <= best_null:
        verdict = (
            f"NOT INTERPRETABLE: the real direction's best selective flip ({best_real:.4f}) "
            f"does not exceed the magnitude-matched random null ({best_null:.4f}). Neither "
            f"lens's layer is a selective injection point on this lane, so the arbitration has "
            f"nothing to arbitrate and #91's disagreement is not resolved by this route. This "
            f"is a real outcome, not a failed run.")
    elif separating_and_beats_c:
        verdict = (
            f"SEPARATES at scale(s) {', '.join(separating_and_beats_c)}, and the leading arm "
            f"beats arm C (a midpoint layer chosen with no lens at all) at those scales AFTER "
            f"Benjamini-Hochberg across the three scales. Read the arm-C population note before "
            f"quoting this: arm C is scored only where the two lens layers are 2 or more apart, "
            f"so compare against contrasts_A_vs_B_restricted_to_arm_C rather than against the "
            f"full-cohort A-vs-B. On that basis the leading lens's layer is a better injection "
            f"point than both the other lens's layer and a lens-free midpoint, which is the "
            f"strongest reading this design supports. It is still a claim about where to "
            f"inject, not proof that the lens identifies a causal instrument.")
    elif nominal_only:
        verdict = (
            f"SUGGESTIVE ONLY: the leading arm beats arm C at scale(s) "
            f"{', '.join(nominal_only)} at nominal 95%, but NOT after Benjamini-Hochberg "
            f"across the three scales tested. One cell of three clearing at nominal alpha is "
            f"close to what three independent tries produce by chance, so this does not "
            f"support a reporting recommendation. Arm C also tracks the leading arm closely "
            f"and is scored on a lens-disagreement-selected subset; see arm_c_population. "
            f"Report as an open question.")
    elif separating:
        verdict = (
            f"SEPARATES at scale(s) {', '.join(separating)} on A vs B, but arm C (a midpoint "
            f"layer chosen with NO lens at all) is not beaten at those scales, so the "
            f"separation does not establish which lens is causally load-bearing. What it "
            f"shows is that the leading lens's layer is a better injection point than the "
            f"other lens's, not that lens choice matters more than layer position. Do not "
            f"report this as 'identifies the causally load-bearing instrument'.")
    else:
        verdict = (
            f"NO SEPARATION: the real direction beats its null ({best_real:.4f} vs "
            f"{best_null:.4f}), so steering is selective, but arms A and B do not differ at "
            f"any scale. Commitment is a broad region rather than a single layer; the paper "
            f"should report a band and stop quoting one depth.")
    return c_contrasts, verdict


def direction_disjointness(train_store, steered_cases) -> dict:
    """Measure whether the direction's fitting cases really are disjoint from the steered ones.

    This was a hardcoded ``True``. The claim it makes is the one that keeps the whole
    arbitration honest, since a direction fitted on the cases it then steers would separate the
    arms for a reason that has nothing to do with the lenses, and a literal cannot detect that.
    Only ``case_ids`` is read from the store, which is a small member, so this costs no memory
    even on a multi-gigabyte cache. Raised by @maximinl on #417.

    Returns the counts and the overlap, or ``None`` for the verdict with a reason attached when
    the store cannot be read, which is a different statement from "disjoint" and must not be
    collapsed into one.
    """
    steered = {c["case_id"] for c in steered_cases}
    result = {"n_steered_cases": len(steered)}
    if not train_store:
        result.update({"disjoint_from_steered_cases": None,
                       "why_unknown": "no --train-store was given, so nothing can be compared"})
        return result
    try:
        with np.load(train_store, allow_pickle=True) as data:
            fitted = {str(x) for x in data["case_ids"]}
    except (OSError, KeyError, ValueError) as exc:
        result.update({"disjoint_from_steered_cases": None,
                       "why_unknown": f"{type(exc).__name__} reading case_ids: {exc}"})
        return result
    overlap = sorted(steered & fitted)
    result.update({
        "n_direction_fitting_cases": len(fitted),
        "n_overlapping_cases": len(overlap),
        "overlapping_case_ids": overlap[:20],
        "disjoint_from_steered_cases": not overlap,
    })
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", required=True, help="pooled_selection.json")
    ap.add_argument("--pairs-dir")
    ap.add_argument("--manifest-dir")
    ap.add_argument("--train-store", help="#403-clean TRAIN residual store")
    ap.add_argument("--direction-layer", type=int, default=41)
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 2.0, 4.0])
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--exclude", default=None,
                    help="a prior summary JSON whose cases are held out, so a confirmatory "
                         "run is genuinely out-of-sample rather than re-scoring the cases "
                         "that generated the hypothesis")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record-cases-used", type=Path, default=None,
                    help="backfill 'cases_used' into a summary written before that field "
                         "existed, by re-deriving the sample from --selection with the same "
                         "--sample and --seed, then exit. No GPU needed; the sampler is "
                         "deterministic, so this reconstructs the exact drawn set.")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.record_cases_used is not None:
        target = args.record_cases_used
        summary = json.loads(target.read_text())
        pool = json.loads(Path(args.selection).read_text())["cases"]
        drawn = stratified_sample(pool, args.sample, args.seed)
        summary["cases_used"] = [{"finding": c["finding"], "case_id": c["case_id"]}
                                 for c in drawn]
        summary["cases_used_provenance"] = (
            f"reconstructed, not captured at run time: this summary predates the "
            f"'cases_used' field. stratified_sample is deterministic, so re-drawing from "
            f"{Path(args.selection).name} with --sample {args.sample} --seed {args.seed}, "
            f"the exact arguments this run used, reproduces the drawn set exactly.")
        target.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"recorded {len(drawn)} cases_used in {target}")
        return

    if not args.out:
        raise SystemExit("--out is required")

    selection = json.loads(Path(args.selection).read_text())
    pool = selection["cases"]
    if not pool:
        raise SystemExit("no cases in the selection; nothing to arbitrate")

    if args.exclude:
        prior = json.loads(Path(args.exclude).read_text())
        # the exploratory run records which cases it drew; holding them out is what makes
        # this a confirmation rather than a re-test of the data that suggested the effect.
        #
        # This MUST fail rather than default to an empty set. The first #405 confirmatory run
        # excluded a summary written before `cases_used` existed, so `.get(..., [])` removed
        # zero cases and the run reported itself out-of-sample while sharing 175 of its 2000
        # cases with the exploratory sweep. A hold-out that silently holds nothing out is
        # worse than no hold-out, because it is indistinguishable from a real one downstream.
        if "cases_used" not in prior:
            raise SystemExit(
                f"{Path(args.exclude).name} has no 'cases_used', so nothing can be held out. "
                "Refusing to run: this would silently produce an in-sample result labelled "
                "out-of-sample. Backfill it with --record-cases-used first.")
        used = {(c["finding"], c["case_id"]) for c in prior["cases_used"]}
        if not used:
            raise SystemExit(f"{Path(args.exclude).name} records an empty 'cases_used'")
        before = len(pool)
        pool = [c for c in pool if (c["finding"], c["case_id"]) not in used]
        print(f"held out {before - len(pool)} cases from {Path(args.exclude).name}; "
              f"{len(pool)} remain")

    cases = stratified_sample(pool, args.sample, args.seed)
    print(f"pool {len(pool)} -> sampled {len(cases)} "
          f"(stratified by finding, seed {args.seed})")

    findings = {c["finding"] for c in cases}
    gold = load_ground_truth(Path(args.manifest_dir), findings)
    print(f"ground truth for {len(gold)} (finding, case) pairs across {len(findings)} findings")

    direction = fit_direction(args.train_store, args.direction_layer)
    print(f"direction fitted at layer {args.direction_layer} from {Path(args.train_store).name}")

    # One direction, fitted once, injected at every arm's layer. Holding the vector fixed is
    # what makes A vs B a test of WHICH LAYER is the better injection point rather than a test
    # of two different directions.
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise SystemExit("difference-of-means direction is degenerate")
    unit = direction / norm
    null_unit = random_unit_direction(direction.shape[0], seed=args.seed).unit

    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.render import messages_for, question_for
    from modalens.schema import Pair

    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    inner = model.model.language_model
    from modalens.lens import answer_token_ids_for
    from modalens.render import prompt_context_for
    answer_ids = answer_token_ids_for(
        ANSWERS, processor, prompt_context=prompt_context_for(processor))

    pairs_by_finding: dict[str, dict[str, Pair]] = {}
    for finding in sorted(findings):
        path = Path(args.pairs_dir) / f"mimic_test_{finding}.json"
        if not path.is_file():
            continue
        pairs_by_finding[finding] = {
            str(rec["case_id"]): Pair(**rec) for rec in json.loads(path.read_text())}

    from modalens.render import default_image_loader

    def render(pair: Pair):
        # the CONCORDANT (real) image: the arbitration steers the model's normal forward pass
        # and asks which layer moves the answer, so the discordant image plays no part here
        image = default_image_loader(pair.concordant_image_id)
        return processor.apply_chat_template(
            messages_for(image, question_for(pair)),
            add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(model.device)

    # residual scale is set per layer from the model's own geometry, so a "2x" injection means
    # the same thing at layer 12 and layer 55 rather than being 2x an arbitrary constant
    layer_norm_cache: dict[int, float] = {}
    train_store = ReadoutStore.load(args.train_store)
    train_resid = train_store.residuals_as_float32()

    def layer_scale(layer: int) -> float:
        if layer not in layer_norm_cache:
            layer_norm_cache[layer] = float(
                np.median(np.linalg.norm(train_resid[:, layer, :], axis=-1)))
        return layer_norm_cache[layer]

    arms: dict[str, dict[float, list[dict]]] = {
        a: defaultdict(list) for a in ("A", "B", "C", "D")}
    skipped = 0

    for index, case in enumerate(cases):
        finding, case_id = case["finding"], case["case_id"]
        pair = pairs_by_finding.get(finding, {}).get(case_id)
        gold_answer = gold.get((finding, case_id))
        if pair is None or gold_answer is None:
            skipped += 1
            continue
        try:
            inputs = render(pair)
        except Exception:                                   # noqa: BLE001
            skipped += 1
            continue

        base_idx = predict(model, inputs, answer_ids)
        base_answer = ANSWERS[base_idx]
        was_correct = base_answer == gold_answer

        la, lb = case["logit_lens_layer"], case["tuned_lens_layer"]
        lo, hi = min(la, lb), max(la, lb)
        lc = (lo + hi) // 2
        if lc in (la, lb):                    # adjacent layers leave no room for the control
            lc = None

        for scale in args.scales:
            for arm, layer, vec_unit in (
                ("A", la, unit), ("B", lb, unit),
                ("C", lc, unit), ("D", la, null_unit),
            ):
                if layer is None:
                    continue
                vec = vec_unit * (scale * layer_scale(layer))
                idx = predict(model, inputs, answer_ids, inner=inner, layer=layer, vec=vec)
                answer = ANSWERS[idx]
                arms[arm][scale].append({
                    "finding": finding, "case_id": case_id, "layer": int(layer),
                    "flipped": bool(answer != base_answer),
                    "was_correct": bool(was_correct),
                    "now_correct": bool(answer == gold_answer),
                })
        if (index + 1) % 100 == 0:
            print(f"  {index + 1}/{len(cases)} cases", flush=True)

    scored = {arm: {str(sc): score_arm(recs) for sc, recs in sorted(by_scale.items())}
              for arm, by_scale in arms.items()}

    contrasts = ab_contrast(arms, args.scales)
    c_contrasts, verdict = arbitrate_verdict(arms, contrasts, scored, args.scales)

    summary = {
        "task": "EXP-M50 lens causal arbitration (#405)",
        "cases_skipped_missing_pair_or_gold": skipped,
        "arms_scored": scored,
        "contrasts_A_vs_B_selective": contrasts,
        "contrasts_winner_vs_C_selective": c_contrasts,
        "contrasts_A_vs_B_restricted_to_arm_C": restricted_ab_contrast(arms, args.scales),
        "arm_c_population": arm_c_population(arms, cases, args.scales),
        "verdict": verdict,
        "pool_size": len(pool),
        "n_sampled": len(cases),
        "cases_used": [{"finding": c["finding"], "case_id": c["case_id"]} for c in cases],
        # Persist the per-case arm outcomes, not just score_arm()'s aggregates. Without these
        # the contrasts cannot be re-paired on a subset, which is what made @duckyquang's
        # #417 ask ("report A vs B restricted to arm C's 1748") impossible to answer from the
        # committed bundle and turned a re-analysis into a GPU re-run. Case ids and booleans
        # carry no PHI. Same lesson as #440.
        "arms_per_case": {arm: {str(sc): recs for sc, recs in sorted(by_scale.items())}
                          for arm, by_scale in arms.items()},
        "arm_c_dropped_cases": [
            {"finding": c["finding"], "case_id": c["case_id"],
             "logit_lens_layer": int(c["logit_lens_layer"]),
             "tuned_lens_layer": int(c["tuned_lens_layer"])}
            for c in cases
            if (min(c["logit_lens_layer"], c["tuned_lens_layer"])
                + max(c["logit_lens_layer"], c["tuned_lens_layer"])) // 2
            in (c["logit_lens_layer"], c["tuned_lens_layer"])
        ],
        "arm_c_population_note": (
            "Arm C is dropped where the two lens layers are adjacent, since the midpoint is "
            "then one of them. contrasts_winner_vs_C_selective therefore runs on a subset "
            "selected for lens DISAGREEMENT, while contrasts_A_vs_B_selective runs on every "
            "case. Report both on one population before comparing them."),
        "held_out_from": args.exclude,
        "sampling": (f"stratified proportional by finding, seed {args.seed}, fixed before "
                     f"any result was inspected"),
        "scales_relative": args.scales,
        "arms": {
            "A": "logit-lens commitment layer",
            "B": "tuned-lens commitment layer",
            "C": "a layer strictly between the two (depth control)",
            "D": "magnitude-matched random direction at arm A's layer (null)",
        },
        "primary_endpoint": ("selective flip = flip minus degradation, paired A vs B. Raw "
                             "flip cannot separate steering from disruption (#392)."),
        "readout": "out.logits directly; never head(norm(hidden_states[-1])) (#382/#388)",
        "direction": {"source": args.train_store, "layer": args.direction_layer,
                      **direction_disjointness(args.train_store, cases)},
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {dest}")
    # keep the helpers reachable for the GPU stage without a second import path
    _ = (predict, score_arm, random_unit_direction, paired_bootstrap_diff_ci)


if __name__ == "__main__":
    main()
