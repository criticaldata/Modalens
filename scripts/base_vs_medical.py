#!/usr/bin/env python3
"""Base Gemma-3-27B vs MedGemma-27B, on any lane (#326 OmniMedVQA, #341 VQA-RAD).

Does medical finetuning CAUSE the image-ignoring rate, or did the base model already have
it? Same architecture, same cases, same lane rendering, same readout -- only the weights
differ.

ONE DRIVER, NOT ONE PER LANE, deliberately against this repo's usual per-lane script
convention. The MIMIC and OmniMedVQA steering sweeps were written as mirrors and silently
gated the identical quantity at different bars for weeks (#437); two copies of this
comparison would drift the same way, and the definition of done for both issues is that the
lanes' columns can be read side by side without re-deriving anything. The lane differences
that are real -- answer space, rendering, chance -- are data in LANES below, where they can
be diffed at a glance.

THE RENDERING IS THE EXPERIMENT'S BIGGEST HAZARD, not the models. #391 measured that caching
this lane image-first without its system prompt moves 269 of 427 predictions and the
image-ignoring rate by 0.17. A base-vs-medical gap produced by two different renderings would
be indistinguishable from a finetuning effect, so both arms go through
``MedGemmaLogitLens.load(...)`` under the lane's own rendering -- the lane's
own convention -- and the medical arm is checked against the committed lane numbers before
any comparison is reported. If it does not reproduce them, the rendering is not the lane's
and the run refuses rather than publishing a confounded gap.

That check is also why this rebuilds the medical store instead of reading the committed one:
the store both arms are compared through has to come from the same code path, and the
builder that produced ``omnimedvqa_27b_lanerender.npz`` is not in the repo (#391).
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from modalens.cache import cache_readouts
from modalens.data import load_cases
from modalens.datasets import omnimedvqa as O
from modalens.datasets import vqarad as V
from modalens.pairing import build_pairs
from modalens.render import MedGemmaLogitLens
from modalens.stats import bootstrap_ci, paired_bootstrap_diff_ci
from modalens.trajectory import analyze_case

PROJECT = Path("/data/PROJECTS/modalens")
MEDICAL = ("google/medgemma-27b-it", "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f")
BASE = ("google/gemma-3-27b-it", "005ad3404e59d6023443cb575daa05336842228a")

OMNI_SYS = ("You are answering a multiple-choice question about a medical image. "
            "Reply with exactly one letter: A, B, C, or D.")

LANES = {
    "omnimedvqa": {
        "labels": ["A", "B", "C", "D"],
        # the lane's own convention; image-first without the system prompt moves 269/427
        # predictions and the ignoring rate by 0.17 (#391)
        "modality_order": "text_first",
        "system_prompt": OMNI_SYS,
        # pooled per-case chance: 390 of 427 pairs are two-option, 37 four-option, so 0.478
        # and NOT the 0.25 the lane's older bundles quote (#432)
        "chance": 0.4783,
        "reference": {"image_ignoring": 0.9321, "accuracy": 0.5761},
        "raw_root": PROJECT / "data/omnimedvqa/extracted/OmniMedVQA",
        "manifest": PROJECT / "outputs/omnimedvqa_full/manifest.csv",
    },
    "vqa-rad": {
        "labels": ["yes", "no"],
        # the generic build_pairs does not carry an answer on this lane, so ground truth is
        # resolved from the raw release by qid the way vqarad_lane.py does
        "raw_json": Path("/data/DATASETS/VQA-RAD/VQA_RAD Dataset Public.json"),
        # this lane caches through messages_for's defaults, unlike OmniMedVQA
        "modality_order": "image_first",
        "system_prompt": None,
        "chance": 0.5,          # binary yes/no
        # accuracy is not in the committed lane bundle, so only the rate is gated
        "reference": {"image_ignoring": 0.3846, "accuracy": None},
        "raw_root": Path("/data/DATASETS/VQA-RAD"),
        "manifest": PROJECT / "outputs/vqarad_full/manifest.csv",
    },
}

REPRODUCTION_TOL = 0.02   # a rendering mismatch moves 0.17, not 0.02


def mcnemar_exact(b10: int, b01: int) -> float:
    """Two-sided exact McNemar on the discordant pairs, without a scipy dependency.

    The marginal CIs on the two rates are not a test of their difference -- these are the
    same cases under two models, so the comparison has to be paired.
    """
    n = b10 + b01
    if n == 0:
        return 1.0
    probs = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return min(1.0, sum(p for p in probs if p <= probs[b10] + 1e-12))


def rate(flags, label):
    x = np.asarray(flags, dtype=float)
    c = bootstrap_ci(x, seed=0)
    return {"metric": label, "rate": round(c.point, 4),
            "ci95": [round(c.low, 4), round(c.high, 4)], "n": int(x.size)}


def ground_truth(pairs, lane) -> np.ndarray:
    """Per-case gold answer, casefolded.

    Casefold rather than upper: OmniMedVQA's labels are "A".."D" while VQA-RAD's are
    "yes"/"no", and upper-casing scored every VQA-RAD case wrong. VQA-RAD needs the raw
    release as well -- the generic ``build_pairs`` leaves ``Pair.answer`` as None on that
    lane, which silently produced accuracy 0.0 for both arms until the smoke test caught it.
    """
    raw_json = lane.get("raw_json")
    if raw_json is None:
        return np.array([str(p.answer).strip().casefold() for p in pairs])
    raw = {str(r["qid"]): r for r in json.loads(Path(raw_json).read_text())}

    def qid_of(cid: str) -> str:
        return str(cid)[len("vqarad-"):].rsplit("-", 1)[0]

    answers = []
    for pair in pairs:
        row = raw.get(qid_of(pair.case_id))
        if row is None:
            raise ValueError(f"no raw row for {pair.case_id}; cannot score accuracy honestly")
        answers.append(str(row["answer"]).strip().casefold())
    return np.array(answers)


def score(store, gt, labels) -> dict:
    """Image-ignoring and accuracy for one model's store, on the lane's own definitions."""
    cids = [str(c) for c in store.case_ids]
    con, dis = store.concordant, store.discordant
    traj = [analyze_case(cids[i], con[i], dis[i], as_logits=True) for i in range(len(cids))]
    ignoring = np.array([t.image_ignoring for t in traj])
    pred = np.array([labels[int(con[i][-1].argmax())] for i in range(len(cids))])
    correct = np.array([a.casefold() == b for a, b in zip(pred, gt, strict=True)])
    return {"image_ignoring": rate(ignoring, "image_ignoring_rate"),
            "accuracy": rate(correct, "concordant_accuracy"),
            "n": len(cids), "predictions": pred.tolist(),
            "ignoring_flags": ignoring.astype(int).tolist()}


def build(model_id, revision, pairs, out_store, lane) -> object:
    labels = lane["labels"]
    lens = MedGemmaLogitLens.load(labels, model_name=model_id, revision=revision,
                                  modality_order=lane["modality_order"],
                                  system_prompt=lane["system_prompt"])
    store = cache_readouts(pairs, lens, keep_residuals=False, answer_labels=labels,
                           readout_method="logit_lens", model_name=model_id,
                           model_revision=revision)
    store.save(out_store)
    return store


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lane", required=True, choices=sorted(LANES))
    ap.add_argument("--limit", type=int, default=0, help="smoke-test on the first N pairs")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rescore", action="store_true",
                    help="re-derive the summary from the stores already in --out, no GPU. "
                         "The scoring, gates and verdict are the part that changes under "
                         "review; the forwards are not, and re-running them to change a "
                         "verdict string wastes a shared box (the #408/#428 pattern).")
    args = ap.parse_args()

    lane = LANES[args.lane]
    labels, chance = lane["labels"], lane["chance"]
    ref = lane["reference"]
    if args.out is None:
        args.out = PROJECT / f"outputs/{args.lane.replace('-', '')}_base_vs_medical"
    lane["manifest"].parent.mkdir(parents=True, exist_ok=True)

    if args.lane == "omnimedvqa":
        O.build_manifest(lane["raw_root"], lane["manifest"])
        pairs, _ = O.build_pairs_for_omnimedvqa(load_cases(lane["manifest"]), seed=0)
    else:
        V.build_manifest(lane["raw_root"], lane["manifest"])
        pairs, _ = build_pairs(load_cases(lane["manifest"]), seed=0)
    if args.limit:
        pairs = pairs[: args.limit]
    gt = ground_truth(pairs, lane)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(pairs)} pairs, lane rendering (text_first + system prompt)", flush=True)

    arms = {}
    for name, (model_id, revision) in (("medical", MEDICAL), ("base", BASE)):
        path = args.out / f"{name}.npz"
        if args.rescore:
            from modalens.cache import ReadoutStore
            print(f"rescoring {name} from {path.name} (no model load)", flush=True)
            store = ReadoutStore.load(path)
        else:
            print(f"caching {name}: {model_id} @ {revision[:12]}", flush=True)
            store = build(model_id, revision, pairs, path, lane)
        arms[name] = score(store, gt, labels)
        print(f"  {name}: ignoring {arms[name]['image_ignoring']['rate']} "
              f"acc {arms[name]['accuracy']['rate']}", flush=True)

    med = arms["medical"]
    # only gate on the reference values the lane actually publishes; VQA-RAD's committed
    # bundle carries the rate but no accuracy, and inventing one to compare against is worse
    # than gating on less
    drift = {k: round(abs(med[k]["rate"] - v), 4) for k, v in ref.items() if v is not None}
    # None means "not checked" (a subsample, or a lane that publishes no reference), never
    # True: `all()` over an empty drift is vacuously True, which would report a gate as
    # passed having verified nothing
    reproduces = (None if args.limit or not drift
                  else all(v <= REPRODUCTION_TOL for v in drift.values()))

    # paired, on the same cases: the whole point is that only the weights differ
    both = np.array([a == b for a, b in zip(arms["base"]["predictions"],
                                            arms["medical"]["predictions"], strict=True)])
    gap = round(arms["medical"]["image_ignoring"]["rate"]
                - arms["base"]["image_ignoring"]["rate"], 4)

    # Paired, because these are the same 427 cases under two models. Comparing the two
    # marginal CIs by eye is not a test of their difference (the point @maximinl made about
    # wilson_ci on #446, and that I blocked #416 for).
    mi = np.array(arms["medical"]["ignoring_flags"], dtype=float)
    bi = np.array(arms["base"]["ignoring_flags"], dtype=float)
    b10 = int(((mi == 1) & (bi == 0)).sum())
    b01 = int(((mi == 0) & (bi == 1)).sum())
    pb = paired_bootstrap_diff_ci(mi, bi, seed=0)
    paired = {"medical_ignores_base_does_not": b10, "base_ignores_medical_does_not": b01,
              "discordant_pairs": b10 + b01,
              "mcnemar_exact_p": round(mcnemar_exact(b10, b01), 6),
              "paired_diff": round(pb.point, 4),
              "ci95": [round(pb.low, 4), round(pb.high, 4)],
              "ci_excludes_zero": bool(pb.low > 0 or pb.high < 0)}

    # The confound gate, mirroring MIMIC #88/#415. A model that cannot do the task at all
    # trivially uses the image differently, so an image-ignoring gap between a competent and
    # an incompetent model is not evidence about finetuning. Checked on BOTH arms, not just
    # the base one: a medical-side collapse would confound this identically (#415 review).
    # PRIMARY floor, mirroring #415 exactly: point accuracy below the majority-class
    # baseline. A model that cannot beat answering the same label every time cannot be
    # said to be doing the task. Checked on BOTH arms, per #415's own review.
    counts: dict[str, int] = {}
    for g in gt:
        counts[g] = counts.get(g, 0) + 1
    majority_rate = max(counts.values()) / len(gt)
    majority_label = max(counts, key=counts.get)
    below_majority = [n for n, a in arms.items() if a["accuracy"]["rate"] < majority_rate]
    confounded = bool(below_majority)

    # STRICTER floor, reported but NOT gated on. Requires the accuracy CI to exclude
    # per-case chance, i.e. demonstrated competence rather than merely beating a constant.
    # Reported because the two floors disagree on VQA-RAD and the choice is outcome-
    # determining there, so picking one silently would hide the disagreement (#449 review).
    below_chance_ci = [n for n, a in arms.items() if a["accuracy"]["ci95"][0] <= chance]
    competence = {
        "primary_floor": "point accuracy < majority-class baseline (#415)",
        "majority_baseline": round(majority_rate, 4), "majority_label": majority_label,
        "arms_below_majority": below_majority,
        "stricter_floor": "accuracy CI lower bound <= per-case chance",
        "per_case_chance": chance,
        "arms_below_chance_ci": below_chance_ci,
        "floors_disagree": sorted(below_majority) != sorted(below_chance_ci),
    }

    if reproduces is False:
        verdict = (
            "REFUSING TO COMPARE: the medical arm does not reproduce the committed lane "
            "numbers under this rendering ("
            + ", ".join(f"{k} off by {v}" for k, v in drift.items())
            + f", tolerance {REPRODUCTION_TOL}). A "
            f"base-vs-medical gap measured through a rendering that is not the lane's is a "
            f"rendering artifact wearing a finetuning label (#391), so no causal reading is "
            f"reported.")
    elif confounded:
        naming = ", ".join(f"{n} accuracy {arms[n]['accuracy']['rate']}" for n in below_majority)
        verdict = (
            f"NOT INTERPRETABLE: {naming} below the majority-class baseline of "
            f"{majority_rate:.4f} ('{majority_label}'). A model that cannot beat answering the "
            f"same label every time is not doing the task, so the image-ignoring comparison is "
            f"confounded and no causal claim about finetuning is reported in either direction. "
            f"For the record the gap is {gap:+.4f}, and it is not the number to quote.")
    else:
        verdict = (
            f"Medical image-ignoring {med['image_ignoring']['rate']} "
            f"{med['image_ignoring']['ci95']} vs base "
            f"{arms['base']['image_ignoring']['rate']} "
            f"{arms['base']['image_ignoring']['ci95']}; paired gap {gap:+.4f}. The two models "
            f"agree on {round(float(both.mean()) * 100, 1)}% of the {len(pairs)} concordant "
            f"predictions. Read "
            f"the gap against the base rate, not against zero: if the base model already "
            f"ignores the image at a high rate, finetuning modulates a behaviour it inherited "
            f"rather than creating one."
            + ("" if not below_chance_ci else
               f" CAVEAT: under the stricter floor (accuracy CI excluding per-case chance "
               f"{chance}) this comparison would be refused, because "
               f"{', '.join(below_chance_ci)} is not demonstrably above chance even though it "
               f"clears the majority baseline. The two floors disagree here and the result "
               f"should not be quoted without saying which one it rests on."))

    out = {"task": f"base Gemma-3-27B vs MedGemma-27B on {args.lane}",
           "models": {"medical": MEDICAL, "base": BASE},
           "lane": args.lane,
           "rendering": {"modality_order": lane["modality_order"],
                         "system_prompt": lane["system_prompt"],
                         "why": "the lane's own convention; image-first without the system "
                                "prompt moves 269/427 predictions and the rate by 0.17 (#391)"},
           "n_pairs": len(pairs),
           "arms": {k: {kk: vv for kk, vv in v.items()
                        if kk not in ("predictions", "ignoring_flags")}
                    for k, v in arms.items()},
           "medical_reproduces_committed_lane": reproduces,
           "committed_lane_reference": {**ref, "drift": drift,
                                        "tolerance": REPRODUCTION_TOL},
           "paired_prediction_agreement": round(float(both.mean()), 4),
           "paired_image_ignoring_test": paired,
           "chance": {"per_case": chance, "answer_space": labels},
           "competence": competence,
           "confounded": confounded,
           "image_ignoring_gap_medical_minus_base": gap,
           "verdict": verdict}
    (args.out / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    # predictions casefolded to match gt, so `pred == gt` is correct read straight off this
    # file. OmniMedVQA's labels are "A".."D" against casefolded gold, so writing the raw
    # label made a reader recomputing accuracy from per_case get 0.0 (#449 review).
    rows = [{"case_id": str(p.case_id), "gt": gt[i],
             "base_pred": arms["base"]["predictions"][i].casefold(),
             "medical_pred": arms["medical"]["predictions"][i].casefold(),
             "base_ignoring": arms["base"]["ignoring_flags"][i],
             "medical_ignoring": arms["medical"]["ignoring_flags"][i]}
            for i, p in enumerate(pairs)]
    (args.out / "per_case.json").write_text(json.dumps(rows) + "\n")
    # the cohort as a file, so the run record can hash it and a reader can audit which cases
    # were compared. build_pairs runs in memory otherwise and the cohort leaves no trace.
    (args.out / "pairs.json").write_text(json.dumps(
        [{"case_id": str(p.case_id), "concordant_image_id": str(p.concordant_image_id),
          "discordant_image_id": str(p.discordant_image_id)} for p in pairs]) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=2))


if __name__ == "__main__":
    main()
