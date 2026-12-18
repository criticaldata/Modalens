#!/usr/bin/env python3
"""Base Gemma-3-27B vs MedGemma-27B on MIMIC (EXP-M57 #411).

Does medical finetuning CAUSE the image-ignoring behaviour, or does it inherit it from the
base model? The headline MIMIC image-ignoring rate is ~0.98 and nothing so far separates
those two explanations. #341 (VQA-RAD, n=52) and #326 (OmniMedVQA, n=427) ask the same
question on lanes without the power to answer it; MIMIC has n=3199.

Both checkpoints share the 62-layer Gemma-3 architecture, so read layer 41 matches and
commitment depth is comparable layer for layer rather than only in relative terms.

Accuracy is reported alongside, and it is not decoration: a model that cannot do the task at
all trivially "uses" the image differently, so an accuracy collapse on the base side makes
the comparison uninterpretable rather than negative. That case is called out explicitly
instead of being read as a finding.

Pre-registered reading, fixed before the numbers were seen:
  * base ignores substantially less -> medical finetuning INDUCES it (causal claim)
  * both ignore comparably          -> a base-model property finetuning inherits; the paper's
                                       framing must widen from "medical VLMs" to "VLMs"
  * base near chance on accuracy    -> confounded, NOT INTERPRETABLE, report as such

CPU only: reads two cached readout stores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.trajectory import analyze_case, partition_commitment

# Below its own task baseline a model is not doing the task, and the ignoring comparison is
# confounded. The baseline is the MAJORITY-CLASS rate of the labelled cohort, not a fixed
# constant: a 0.55 floor on a cohort whose majority class is 0.777 passes a model that is
# worse than answering the same word every time (#415 review). CHANCE_ACCURACY is kept only
# to report how far the baseline sits above a coin flip.
CHANCE_ACCURACY = 0.5
# Smallest paired difference worth calling a causal effect. Below this the two models are
# doing substantially the same thing, however tight the interval around the gap.
MATERIAL_GAP = 0.05


def load(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    case_ids = [str(c) for c in data["case_ids"]]
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    labels = [str(a) for a in data["answer_labels"]] if "answer_labels" in data.files else None
    # decide logits-vs-probabilities from EVERY row, not one sampled row (#389): a single
    # row can sum to 1.0 by coincidence, and guessing wrong corrupts every divergence
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    traj = [analyze_case(case_ids[i], con[i], dis[i], as_logits=as_logits)
            for i in range(len(case_ids))]
    return {
        "path": path,
        "case_ids": case_ids,
        "model_name": str(data["model_name"]) if "model_name" in data.files else None,
        "model_revision": str(data["model_revision"]) if "model_revision" in data.files else None,
        # Comparability metadata. Two stores built with different prompts or read at different
        # layers are not measuring the same quantity, and until #415's review nothing checked
        # it: deliberately mismatched stores ran to completion and produced a number.
        "prompt_version": (str(data["prompt_version"]) if "prompt_version" in data.files
                           else None),
        "read_layer": (int(data["read_layer"]) if "read_layer" in data.files else None),
        "n_layers": int(con.shape[1]),
        "answer_labels": labels,
        "as_logits": bool(as_logits),
        "concordant": con,
        "trajectories": traj,
        "partition": partition_commitment(traj),
        "ignoring": {t.case_id: bool(t.image_ignoring) for t in traj},
        "pred": {case_ids[i]: int(con[i, -1].argmax()) for i in range(len(case_ids))},
    }


def ci(values, statistic=np.mean) -> dict | None:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    c = bootstrap_ci(arr, statistic=statistic, seed=0)
    return {"point": round(c.point, 4), "ci95": [round(c.low, 4), round(c.high, 4)],
            "n": int(arr.size)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base Gemma-3-27B readout store")
    ap.add_argument("--medical", required=True, help="MedGemma-27B readout store")
    ap.add_argument("--labels", default=None,
                    help="optional CSV manifest with a ground-truth answer column, for accuracy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-incomparable-stores", action="store_true",
                    help="run even though the stores differ in prompt_version or read_layer. "
                         "The mismatch is recorded in the summary; there is no silent path.")
    args = ap.parse_args()

    if args.labels is None:
        # a silently missing accuracy arm is how this PR shipped a reproducibility gap: the
        # committed driver omitted --labels, so re-running it reproduced everything except
        # the below-chance accuracy the conclusion turns on
        print("WARNING: no --labels given, so the ACCURACY arm is skipped. The "
              "image-ignoring comparison alone cannot tell a grounded model from one that "
              "cannot do the task; pass the manifest to get the confound check.", flush=True)

    base, med = load(args.base), load(args.medical)

    # The comparison is per case, so it is only defined on cases both models actually ran.
    # Comparability BEFORE anything is compared: a difference in prompt or read layer makes
    # the two stores answer different questions, and a number computed across them is not a
    # model comparison at all. Refused rather than warned, and --allow-incomparable-stores is
    # the deliberate escape hatch so a mismatch can never be silent (#415 review).
    incomparable = [
        f"{field}: base {base[field]!r} against medical {med[field]!r}"
        for field in ("prompt_version", "read_layer")
        if base[field] is not None and med[field] is not None and base[field] != med[field]
    ]
    missing = [field for field in ("prompt_version", "read_layer")
               if base[field] is None or med[field] is None]
    if incomparable and not args.allow_incomparable_stores:
        raise SystemExit(
            "the two stores are not comparable and the run is refused:\n  "
            + "\n  ".join(incomparable)
            + "\nre-cache one side to match, or pass --allow-incomparable-stores and say why "
              "in the record")
    if missing:
        print(f"NOTE: {', '.join(missing)} absent from at least one store, so comparability "
              f"could not be checked on those fields", flush=True)

    shared = sorted(set(base["case_ids"]) & set(med["case_ids"]))
    if not shared:
        raise SystemExit("the two stores share no case_ids; these are not the same cohort")
    only_base = len(set(base["case_ids"]) - set(med["case_ids"]))
    only_med = len(set(med["case_ids"]) - set(base["case_ids"]))
    print(f"shared cases: {len(shared)} (base-only {only_base}, medical-only {only_med})")

    if base["n_layers"] != med["n_layers"]:
        print(f"NOTE: layer counts differ ({base['n_layers']} vs {med['n_layers']}); "
              f"commitment depth is reported relative, not absolute")

    base_ign = np.array([base["ignoring"][c] for c in shared], dtype=float)
    med_ign = np.array([med["ignoring"][c] for c in shared], dtype=float)

    # paired: same case under both models, so the difference is not confounded by which
    # cases happen to be hard
    diff = paired_bootstrap_diff_ci(med_ign, base_ign, seed=0)
    diff_block = {"point": round(diff.point, 4),
                  "ci95": [round(diff.low, 4), round(diff.high, 4)],
                  "direction": "medical minus base"}

    def answer_bias(store: dict) -> dict:
        """How skewed the model's answers are, and what image-ignoring that alone predicts.

        image_ignoring means the concordant and discordant readouts landed on the SAME answer.
        A model with an extreme response bias scores high on that for a reason that has
        nothing to do with the image: if it answers "yes" 80% of the time regardless, two
        draws agree ~0.8^2 + 0.2^2 = 0.68 of the time by marginal bias alone. Reporting a
        raw image-ignoring rate without this baseline overstates how much of it is grounding
        failure, so the baseline is computed and reported alongside.
        """
        labels = store["answer_labels"] or ["yes", "no"]
        preds = [store["pred"][c] for c in shared]
        counts = np.bincount(np.asarray(preds, dtype=int), minlength=len(labels))
        share = counts / max(counts.sum(), 1)
        return {
            "answer_share": {labels[i]: round(float(share[i]), 4) for i in range(len(labels))},
            "modal_answer": labels[int(share.argmax())],
            "modal_share": round(float(share.max()), 4),
            "agreement_expected_from_bias_alone": round(float((share ** 2).sum()), 4),
        }

    def rel_depth(store: dict) -> dict | None:
        depths = np.asarray(store["partition"].layers, dtype=float)
        if depths.size == 0:
            return None
        return ci(depths / store["n_layers"], np.median)

    accuracy = {"base": None, "medical": None, "note":
                "no --labels supplied, accuracy not computable; the confound check below "
                "cannot run and the reading must stay provisional"}
    confounded = None
    if args.labels:
        import csv
        gt: dict[str, str] = {}
        unlabeled = 0
        with open(args.labels) as fh:
            for row in csv.DictReader(fh):
                if "case_id" not in row or "answer" not in row:
                    continue
                answer = str(row["answer"]).strip().lower()
                # A blank answer is "no ground truth for this case", not a wrong answer.
                # Scoring it counts every model as incorrect there and drags accuracy toward
                # zero in proportion to how much of the manifest is unlabeled: on the
                # atelectasis test manifest that is 147 of 3199 rows, which is enough to move
                # the number that decides whether the whole comparison is confounded.
                if not answer:
                    unlabeled += 1
                    continue
                gt[str(row["case_id"])] = answer
        scored = [c for c in shared if c in gt]
        if unlabeled:
            print(f"NOTE: {unlabeled} manifest rows carry no ground-truth answer and are "
                  f"excluded from accuracy (scoring them would count as wrong)")
        if scored:
            def acc(store: dict) -> dict | None:
                labels = store["answer_labels"] or ["yes", "no"]
                correct = [float(labels[store["pred"][c]] == gt[c]) for c in scored]
                return ci(correct)
            counts: dict[str, int] = {}
            for c in scored:
                counts[gt[c]] = counts.get(gt[c], 0) + 1
            majority_rate = max(counts.values()) / len(scored)
            majority_label = max(counts, key=counts.get)
            accuracy = {"base": acc(base), "medical": acc(med), "n_scored": len(scored),
                        "majority_baseline": round(majority_rate, 4),
                        "majority_label": majority_label,
                        "n_unlabeled_rows_outside_denominator": unlabeled,
                        "note": None}
            # BOTH arms are gated, not just the base one. Gating the base alone means a
            # synthetic base=1.0 / medical=0.0 pair still emits a verdict about finetuning,
            # which is the one configuration that most obviously invalidates the comparison
            # (#415 review).
            below = [name for name in ("base", "medical")
                     if accuracy[name] and accuracy[name]["point"] < majority_rate]
            confounded = bool(below)
            accuracy["arms_below_majority_baseline"] = below

    ignoring_gap_is_real = diff.low > 0 or diff.high < 0
    # A CI excluding zero says the difference is not zero, which is not the same as saying it
    # matters. Measured here: base already ignores 0.9378, so finetuning adds ~1.3 points to
    # an behaviour that is already near-saturated, and "INDUCES IT" would oversell that.
    # MATERIAL_GAP is the smallest difference worth calling causal on this lane.
    material = abs(diff.point) >= MATERIAL_GAP
    if confounded:
        arms = ", ".join(
            f"{name} {accuracy[name]['point']:.4f}" for name in accuracy["arms_below_majority_baseline"])
        verdict = (
            f"NOT INTERPRETABLE: {arms} below this cohort's own majority baseline of "
            f"{accuracy['majority_baseline']:.4f} (always answering "
            f"'{accuracy['majority_label']}'; chance is {CHANCE_ACCURACY}). A model that "
            f"cannot do the task trivially uses the image differently, so the image-ignoring "
            f"comparison is confounded and is not reported as a finding in either direction. "
            f"Accuracy is scored on {accuracy['n_scored']} labelled cases; the "
            f"{accuracy['n_unlabeled_rows_outside_denominator']} manifest rows with no "
            f"ground-truth answer are outside that denominator, not subtracted from it.")
    elif ignoring_gap_is_real and not material:
        verdict = (
            f"STATISTICALLY REAL BUT SMALL: the paired difference is {diff.point:+.4f} "
            f"[{diff.low:.4f}, {diff.high:.4f}], CI excludes zero but the gap is below the "
            f"{MATERIAL_GAP} materiality bar. The base model ALREADY ignores the image at "
            f"the rate reported above, so medical finetuning modulates a behaviour the base "
            f"model brought with it rather than creating one. Report as 'largely inherited, "
            f"slightly amplified', not as a causal claim about finetuning.")
    elif ignoring_gap_is_real and diff.point > 0:
        verdict = (
            f"MEDICAL FINETUNING INDUCES IT: image-ignoring is {diff.point:+.4f} "
            f"[{diff.low:.4f}, {diff.high:.4f}] higher under MedGemma-27B than base "
            f"Gemma-3-27B on the same {len(shared)} cases, CI excludes zero. The behaviour is "
            f"not inherited from the base model.")
    elif ignoring_gap_is_real and diff.point < 0:
        verdict = (
            f"OPPOSITE OF EXPECTED: the BASE model ignores the image MORE, by "
            f"{-diff.point:.4f} [{-diff.high:.4f}, {-diff.low:.4f}], CI excludes zero. "
            f"Medical finetuning reduces image-ignoring on this lane.")
    else:
        verdict = (
            f"INHERITED, NOT INDUCED: the paired difference is {diff.point:+.4f} "
            f"[{diff.low:.4f}, {diff.high:.4f}], CI includes zero at n={len(shared)}. Both "
            f"models ignore the image comparably, so this is a base-model property that "
            f"finetuning inherits, and the framing must widen from 'medical VLMs do this' to "
            f"'VLMs do this, medical ones included'. This is a well-powered non-rejection at "
            f"n={len(shared)}, not a demonstration of equivalence.")

    if accuracy["base"] is None:
        # No --labels means the confound check never ran, so nothing here can rule out "the
        # base model just can't do the task" -- the verdict must say so up front, not only in
        # a log line that will not travel with summary.json (#415).
        verdict = f"PROVISIONAL (no accuracy arm): {verdict}"

    out = {
        "task": "EXP-M57 base Gemma-3-27B vs MedGemma-27B on MIMIC (#411)",
        "n_shared_cases": len(shared),
        "cases_only_in_base": only_base,
        "cases_only_in_medical": only_med,
        "models": {
            "base": {"name": base["model_name"], "revision": base["model_revision"],
                     "n_layers": base["n_layers"], "store": base["path"],
                     "prompt_version": base["prompt_version"],
                     "read_layer": base["read_layer"]},
            "medical": {"name": med["model_name"], "revision": med["model_revision"],
                        "n_layers": med["n_layers"], "store": med["path"],
                        "prompt_version": med["prompt_version"],
                        "read_layer": med["read_layer"]},
        },
        "store_comparability": {
            "checked": ["prompt_version", "read_layer"],
            "mismatches": incomparable,
            "unchecked_because_absent": missing,
            "override_used": bool(args.allow_incomparable_stores and incomparable),
        },
        "image_ignoring_rate": {"base": ci(base_ign), "medical": ci(med_ign)},
        "answer_bias": {"base": answer_bias(base), "medical": answer_bias(med)},
        "image_ignoring_paired_difference": diff_block,
        "relative_commitment_depth": {"base": rel_depth(base), "medical": rel_depth(med)},
        "never_diverged_rate": {
            "base": round(base["partition"].never_diverged_rate, 4),
            "medical": round(med["partition"].never_diverged_rate, 4)},
        "accuracy": accuracy,
        "accuracy_confounded": confounded,
        "verdict": verdict,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("\n" + verdict)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
