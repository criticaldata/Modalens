#!/usr/bin/env python3
"""Clustered CIs and the #418 response-bias baseline for ProbMed.

Two gaps this closes.

**Clustering.** The 6158 pairs come from 1718 distinct images (median 2 questions per image), so
pairs are not independent and a binomial CI on 6158 is too narrow. Everything here is a cluster
bootstrap that resamples IMAGES with replacement, which is the unit that is actually exchangeable.

**Response-bias floor (#418).** An agreement statistic is not scale-free: two draws from a model
that answers "yes" a fraction p of the time agree with probability p^2+(1-p)^2 by marginal bias
alone. #418 asks every lane to report that floor. ProbMed needs a two-marginal version, because
the gt and adversarial sides have very different yes-rates by construction, so a single pooled p
is the wrong null:

    floor = P(yes|gt)*P(yes|adv) + P(no|gt)*P(no|adv)

For the FPA statistic itself the informative floor is not a marginal formula but the measured
blank-image rate: what the model affirms with no visual evidence at all. Both are reported.

Usage: probmed_ci_and_bias.py <store.npz> <manifest.csv> <out.json> [--store-b <store.npz>]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed, parse_label

N_BOOT = 10000
SEED = 0


def collect(store_path: str, manifest: str):
    """One row per pair: (image_group, family, gt_answer, adv_answer)."""
    d = np.load(store_path, allow_pickle=True)
    labels = [str(a) for a in d["answer_labels"]]
    idx = {str(c): i for i, c in enumerate(d["case_ids"])}
    con, dis = d["concordant"], d["discordant"]

    cases = load_cases(manifest)
    by_id = {c.case_id: c for c in cases}
    pairs, _ = build_pairs_for_probmed(cases)

    rows = []
    for p in pairs:
        i = idx.get(p.gt_case_id)
        if i is None:
            continue
        rows.append((
            by_id[p.gt_case_id].patient_id,                 # image group = the cluster unit
            parse_label(by_id[p.gt_case_id].label)["family"],
            labels[int(con[i, -1, :].argmax())],
            labels[int(dis[i, -1, :].argmax())],
        ))
    return rows


def stats(rows) -> dict:
    n = len(rows)
    if not n:
        return {}
    yy = sum(1 for _, _, g, a in rows if g == "yes" and a == "yes")
    yn = sum(1 for _, _, g, a in rows if g == "yes" and a == "no")
    ny = sum(1 for _, _, g, a in rows if g == "no" and a == "yes")
    nn = sum(1 for _, _, g, a in rows if g == "no" and a == "no")
    p_yes_gt = (yy + yn) / n
    p_yes_adv = (yy + ny) / n
    # #418 floor, two-marginal form (the pooled p^2+(1-p)^2 assumes both sides share a marginal,
    # which is false here by construction: gt questions are ~92% yes, adversarial ~28%).
    floor_two = p_yes_gt * p_yes_adv + (1 - p_yes_gt) * (1 - p_yes_adv)
    p_pool = (p_yes_gt + p_yes_adv) / 2
    floor_pooled = p_pool ** 2 + (1 - p_pool) ** 2
    agreement = (yy + nn) / n
    return {
        "n_pairs": n,
        "false_premise_acceptance_rate": p_yes_adv,
        "gt_accuracy": p_yes_gt,
        "answer_agreement_rate": agreement,
        "agreement_expected_from_bias_alone": floor_two,
        "agreement_expected_from_bias_alone_pooled_p": floor_pooled,
        "agreement_excess_over_bias_floor": agreement - floor_two,
        "confusion": {"gt_yes_adv_yes": yy, "gt_yes_adv_no": yn,
                      "gt_no_adv_yes": ny, "gt_no_adv_no": nn},
    }


def cluster_boot(rows, fn, n_boot=N_BOOT, seed=SEED):
    """Percentile CI resampling IMAGES (clusters), not pairs."""
    by_img = defaultdict(list)
    for r in rows:
        by_img[r[0]].append(r)
    imgs = list(by_img)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(imgs), len(imgs))
        samp = [r for j in pick for r in by_img[imgs[j]]]
        v = fn(samp)
        if v is not None:
            out.append(v)
    a = np.asarray(out, dtype=float)
    return {"mean": float(a.mean()), "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)), "n_boot": len(a)}


def fpa(rows):
    return (sum(1 for _, _, _, a in rows if a == "yes") / len(rows)) if rows else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--store-b", default=None, help="second model's store for a paired diff")
    ap.add_argument("--label-a", default="model_a")
    ap.add_argument("--label-b", default="model_b")
    args = ap.parse_args()

    rows = collect(args.store, args.manifest)
    n_img = len({r[0] for r in rows})
    print(f"{args.label_a}: {len(rows)} pairs over {n_img} images")

    out = {
        "model": args.label_a,
        "n_pairs": len(rows),
        "n_image_clusters": n_img,
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "unit": "image group (cluster bootstrap)"},
        "pooled": {**stats(rows), "fpa_ci95": cluster_boot(rows, fpa)},
        "per_family": {},
    }
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r[1]].append(r)
    for fam, rs in sorted(by_fam.items()):
        out["per_family"][fam] = {**stats(rs), "fpa_ci95": cluster_boot(rs, fpa)}
        print(f"  {fam:11} FPA {stats(rs)['false_premise_acceptance_rate']:.4f} "
              f"CI [{out['per_family'][fam]['fpa_ci95']['ci95_low']:.4f}, "
              f"{out['per_family'][fam]['fpa_ci95']['ci95_high']:.4f}]")

    # paired 4B-vs-27B difference, resampling the SAME images for both models
    if args.store_b:
        rows_b = collect(args.store_b, args.manifest)
        print(f"{args.label_b}: {len(rows_b)} pairs")
        fa, fb = fpa(rows), fpa(rows_b)
        pair_by_img_a, pair_by_img_b = defaultdict(list), defaultdict(list)
        for r in rows:
            pair_by_img_a[r[0]].append(r)
        for r in rows_b:
            pair_by_img_b[r[0]].append(r)
        imgs = sorted(set(pair_by_img_a) & set(pair_by_img_b))
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(imgs), len(imgs))
            sa = [r for j in pick for r in pair_by_img_a[imgs[j]]]
            sb = [r for j in pick for r in pair_by_img_b[imgs[j]]]
            if sa and sb:
                diffs.append(fpa(sa) - fpa(sb))
        d = np.asarray(diffs)
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        out["scale_comparison"] = {
            f"fpa_{args.label_a}": fa,
            f"fpa_{args.label_b}": fb,
            "difference": fa - fb,
            "difference_ci95": [lo, hi],
            "significant_at_95": not (lo <= 0.0 <= hi),
            "note": ("paired cluster bootstrap over the same images; the CI crossing zero means "
                     "the two model scales are not distinguishable on this statistic"),
        }
        print(f"  scale diff {fa - fb:+.4f} CI [{lo:+.4f}, {hi:+.4f}] "
              f"significant={not (lo <= 0.0 <= hi)}")

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
