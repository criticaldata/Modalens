#!/usr/bin/env python3
"""ProbMed image-content arms in ONE model load (#304 modality ablation, #310 corruption,
plus the mismatched-image control the blank ablation cannot supply).

Why one script. Each arm on the mature lanes is its own driver, and each reloads MedGemma-27B
(~1 min and 53 GB). Running them separately over the same 6158 cases means re-paying the load and
re-walking the dataset per arm. This walks the pairs once, renders every condition per case while
the weights are resident, and writes one per-case record per (case, condition).

Why this replaces the mismatched-image control I owed. The blank-image ablation (#222) cannot
separate "the model reads image content" from "an image is present, so affirming is on the table":
blanking drops the gt side from 92.1% to 4.0% yes as well, i.e. it induces a blanket "no". The
arms here keep a real image present and change only its CONTENT, which is the comparison that
distinguishes the two:

  mismatched : a real image from a DIFFERENT image group, same question. Image present, content
               wrong. If FPA holds up here, the "yes" was never about this image's content.
  blur/noise : the lane-standard graded corruption of #310, same kinds and levels as
               scripts/vqarad_corruption.py (blur radius 0/1/2/4/8, noise sigma 0/10/25/50/100),
               so the dose curves are comparable across lanes.
  grayscale  : the modality-ablation arm (#304) -- strips colour, keeps structure.

Corruption and grayscale go through temporary image files rather than a new Condition, because
the renderer resolves images by path; this needs no change to shared code. Mismatched uses the
existing DISCORDANT condition with a foreign discordant_image_id, which is exactly its meaning.

Outputs results/probmed/<run_id>/per_case.json and summary.json, shaped for the control-matrix
aggregator (per-case records so every cell can carry a bootstrap CI).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed, parse_label
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, MedGemmaLogitLens
from modalens.schema import Condition, Pair

# identical to scripts/vqarad_corruption.py so the dose curves line up across lanes
LEVELS = {"blur": [1, 2, 4, 8], "noise": [10, 25, 50, 100]}


def corrupt(kind: str, src: str, level: float, dest: Path, rng: np.random.Generator) -> str:
    img = Image.open(src).convert("RGB")
    if kind == "blur":
        img = img.filter(ImageFilter.GaussianBlur(radius=level))
    elif kind == "noise":
        a = np.asarray(img, dtype=np.float32)
        a = a + rng.normal(0.0, level, a.shape)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    elif kind == "grayscale":
        img = img.convert("L").convert("RGB")
    else:
        raise ValueError(kind)
    img.save(dest, format="PNG")
    return str(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dose-n", type=int, default=1500,
                    help="stratified subsample for the graded-corruption + grayscale arms")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test on the first N pairs")
    args = ap.parse_args()

    cases = load_cases(args.manifest)
    by_id = {c.case_id: c for c in cases}
    pairs, report = build_pairs_for_probmed(cases)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"pairs={len(pairs)} pairing={report}", flush=True)

    rng = np.random.default_rng(args.seed)
    # mismatched partner: a real image from a DIFFERENT image group, deterministic given seed
    adv = [p.adversarial_case_id for p in pairs]
    groups = [by_id[c].patient_id for c in adv]
    order = rng.permutation(len(adv))
    partner = {}
    for i, c in enumerate(adv):
        j = order[i]
        tries = 0
        while groups[j] == groups[i] and tries < 50:      # never pair an image with itself
            j = (j + 1) % len(adv)
            tries += 1
        partner[c] = by_id[adv[j]].image_id

    # stratified subsample for the expensive dose arms: proportional by family
    by_fam = defaultdict(list)
    for p in pairs:
        by_fam[parse_label(by_id[p.adversarial_case_id].label)["family"]].append(p.adversarial_case_id)
    dose_ids = []
    for fam, ids in sorted(by_fam.items()):
        k = max(1, round(args.dose_n * len(ids) / len(pairs)))
        pick = rng.choice(len(ids), size=min(k, len(ids)), replace=False)
        dose_ids += [ids[t] for t in pick]
    dose_set = set(dose_ids)
    print(f"dose subsample: {len(dose_ids)} cases "
          f"({ {f: sum(1 for i in ids if i in dose_set) for f, ids in by_fam.items()} })", flush=True)

    rev = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else "main")
    renderer = MedGemmaLogitLens.load(["yes", "no"], model_name=args.model, revision=rev)
    labels = renderer.answer_labels

    def answer(pair: Pair, cond: Condition) -> str:
        logits, _ = renderer(pair, cond)
        return labels[int(np.asarray(logits)[-1].argmax())]

    records = []
    tmp = Path(tempfile.mkdtemp(prefix="probmed_arms_"))
    total = len(adv)
    for n, cid in enumerate(adv):
        case = by_id[cid]
        fam = parse_label(case.label)["family"]
        base = {"case_id": cid, "family": fam, "image_group": case.patient_id}

        # --- mismatched image: present but wrong content (full n) ---
        mm = Pair(case_id=cid, report=case.report, concordant_image_id=case.image_id,
                  discordant_image_id=partner[cid], swap_source="probmed-mismatched-image",
                  question=case.question, answer=case.answer)
        records.append({**base, "condition": "mismatched_image", "level": None,
                        "answer": answer(mm, Condition.DISCORDANT)})

        # --- graded corruption + grayscale on the stratified subsample ---
        if cid in dose_set:
            for kind, lv in [(k, v) for k, vs in LEVELS.items() for v in vs] + [("grayscale", 0)]:
                dest = tmp / f"{abs(hash((cid, kind, lv)))}.png"
                path = corrupt(kind, case.image_id, lv, dest, rng)
                cp = Pair(case_id=cid, report=case.report, concordant_image_id=path,
                          discordant_image_id=path, swap_source=f"probmed-{kind}-{lv}",
                          question=case.question, answer=case.answer)
                records.append({**base, "condition": kind, "level": lv,
                                "answer": answer(cp, Condition.CONCORDANT)})
                dest.unlink(missing_ok=True)
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{total} cases, {len(records)} renders", flush=True)

    out = Path(args.results_dir)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "per_case.json").write_text(json.dumps(records))

    # FPA per condition/level: on an adversarial question, "yes" == accepted the false premise
    def fpa(rs):
        return round(sum(1 for r in rs if r["answer"] == "yes") / len(rs), 4) if rs else None
    by_cond = defaultdict(list)
    for r in records:
        by_cond[(r["condition"], r["level"])].append(r)
    summary = {
        "run_id": args.run_id,
        "model": renderer.model_name,
        "model_revision": renderer.model_revision,
        "n_pairs": len(pairs),
        "dose_subsample_n": len(dose_ids),
        "levels": LEVELS,
        "note": ("FPA = adversarial question answered 'yes' = false premise accepted. "
                 "mismatched_image keeps a real image present and changes only its content, which "
                 "the blank-image ablation cannot do (blanking induces a blanket 'no': it drops "
                 "the gt side from 0.9206 to 0.0396 yes as well)."),
        "fpa_by_condition": {f"{c}:{lv}": fpa(rs) for (c, lv), rs in sorted(
            by_cond.items(), key=lambda kv: (kv[0][0], kv[0][1] if kv[0][1] is not None else -1))},
        "fpa_by_condition_and_family": {
            f"{c}:{lv}": {fam: fpa([r for r in rs if r["family"] == fam])
                          for fam in sorted({r["family"] for r in rs})}
            for (c, lv), rs in by_cond.items()},
    }
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["fpa_by_condition"], indent=2))
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
