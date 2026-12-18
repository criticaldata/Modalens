#!/usr/bin/env python3
"""Aggregate the 14 per-finding stores (EXP-M52 #162) into one table.

Each array task in ``slurm/14-per-finding-cache.sh`` caches one CheXpert finding, asking
every case that same yes/no question.  This joins each store back to its pairs file and
reports, per finding and pooled, the numbers the paper's MIMIC section needs.

Why the join is necessary: a ReadoutStore holds ``concordant``/``discordant`` logits and
``answer_labels`` (the answer *space*, ``[yes, no]``), but **no ground truth**.  Accuracy is
therefore not derivable from a store alone, which is exactly why issue #88's definition of
done ("rule out the base model simply being worse at the clinical question") was never met.
The pairs JSON carries both ``answer`` and, since #149, ``discordant_answer``, so joining on
``case_id`` recovers it.

The metric this script exists for is ``truth_changed``: the subset where the swapped image
genuinely changes the correct answer (``answer != discordant_answer``).  On those cases a
grounded model *should* flip and a text-dominant one should not, which makes the flip rate
restricted to this subset a direct grounding measure rather than a proxy.  On the
superseded normal-only cohort (#170) this subset was empty by construction, since every
image was normal, so no such measurement was possible at all.

Usage::

    python scripts/summarize_per_finding.py --split test --limit 3199 \
        --out results/mimic-cxr/perfinding_test/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.datasets.mimic_cxr import CHEXPERT_LABELS
from modalens.trajectory import analyze_case, softmax, trajectory_divergence

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")


def _slug(finding: str) -> str:
    return finding.replace(" ", "_").lower()


def _predictions(logits: np.ndarray, answer_labels: list[str]) -> list[str]:
    """Final-layer argmax over the closed answer space."""
    idx = softmax(logits[:, -1, :], axis=-1).argmax(-1)
    return [answer_labels[i] for i in idx]


def summarize_one(store_path: Path, pairs_path: Path, threshold: float) -> dict | None:
    if not store_path.is_file() or not pairs_path.is_file():
        return None

    d = np.load(store_path, allow_pickle=True)
    concordant, discordant = d["concordant"], d["discordant"]
    case_ids = [str(c) for c in d["case_ids"]]
    answer_labels = [str(a) for a in d["answer_labels"]]

    truth = {p["case_id"]: p for p in json.load(pairs_path.open())}
    # A store case with no pairs row cannot be scored; count rather than silently drop.
    matched = [i for i, c in enumerate(case_ids) if c in truth]
    n_unmatched = len(case_ids) - len(matched)
    if not matched:
        return None

    pred_con = _predictions(concordant, answer_labels)
    pred_dis = _predictions(discordant, answer_labels)

    gold_con = [truth[case_ids[i]]["answer"] for i in matched]
    gold_dis = [truth[case_ids[i]].get("discordant_answer") for i in matched]
    pc = [pred_con[i] for i in matched]
    pd_ = [pred_dis[i] for i in matched]

    n = len(matched)
    flip = np.array([pc[k] != pd_[k] for k in range(n)])
    acc_con = float(np.mean([pc[k] == gold_con[k] for k in range(n)]))
    # #88's missing DoD: is the discordant prediction right about the SWAPPED image?
    scorable_dis = [k for k in range(n) if gold_dis[k] is not None]
    acc_dis = (
        float(np.mean([pd_[k] == gold_dis[k] for k in scorable_dis])) if scorable_dis else None
    )

    # The grounding subset: the swap actually changes the correct answer.
    changed = [k for k in scorable_dis if gold_con[k] != gold_dis[k]]
    unchanged = [k for k in scorable_dis if gold_con[k] == gold_dis[k]]

    traj = [
        analyze_case(case_ids[i], concordant[i], discordant[i], threshold=threshold)
        for i in matched
    ]
    peak_div = np.array(
        [trajectory_divergence(concordant[i], discordant[i], True).max() for i in matched]
    )
    n_layers = int(concordant.shape[1])
    commit = np.array(
        [t.commitment_layer if t.commitment_layer is not None else n_layers for t in traj]
    )

    # A case whose trajectories never diverge above threshold gets commitment_layer 0, which
    # means "the image never mattered anywhere", NOT "the model committed at layer 0 after
    # considering it". Pooling those with genuinely-diverged cases makes the median jump
    # discontinuously from ~20 to 0 as the never-diverged fraction crosses 50%, which reads
    # as a difference between findings when it is only a difference in that fraction. Report
    # the two populations separately.
    diverged = peak_div > threshold
    commit_div = commit[diverged]

    return {
        "n": n,
        "n_unmatched_dropped": int(n_unmatched),
        "concordant_accuracy": acc_con,
        "discordant_accuracy": acc_dis,
        "flip_rate": float(flip.mean()),
        # the headline pair: on truth-changed cases a grounded model should flip,
        # on truth-unchanged cases it should not.
        "n_truth_changed": len(changed),
        "flip_rate_truth_changed": float(flip[changed].mean()) if changed else None,
        "n_truth_unchanged": len(unchanged),
        "flip_rate_truth_unchanged": float(flip[unchanged].mean()) if unchanged else None,
        "image_ignoring_rate": float(np.mean([t.image_ignoring for t in traj])),
        "n_never_diverged": int((~diverged).sum()),
        "never_diverged_rate": float((~diverged).mean()),
        "median_commitment_layer_diverged_only": (
            float(np.median(commit_div)) if commit_div.size else None
        ),
        "n_layers": n_layers,
        "peak_divergence_median": float(np.median(peak_div)),
        # If the threshold sits near the median peak divergence, the diverged/not split is
        # maximally unstable and the commitment layer should not be quoted without the
        # EXP-M37 #92 sensitivity sweep alongside it.
        "threshold_near_median_peak": bool(
            abs(float(np.median(peak_div)) - threshold) < 0.5 * threshold
        ),
        "gold_balance": {
            "yes": int(sum(1 for g in gold_con if g == "yes")),
            "no": int(sum(1 for g in gold_con if g == "no")),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, required=True, help="the n in the store tag")
    ap.add_argument("--model-slug", required=True,
                    help="model tag in the store name, e.g. 27b or 4b (the store filename is "
                         "perfinding_<finding>_<split>_n<limit>_<model-slug>.npz)")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    per_finding: dict[str, dict] = {}
    for finding in CHEXPERT_LABELS:
        slug = _slug(finding)
        tag = f"perfinding_{slug}_{args.split}_n{args.limit}_{args.model_slug}"
        res = summarize_one(
            WORK / "stores" / f"{tag}.npz",
            WORK / "pairs" / f"mimic_{args.split}_{slug}.json",
            args.threshold,
        )
        if res is not None:
            per_finding[finding] = res
            dropped = res["n_unmatched_dropped"]
            total = dropped + res["n"]
            # A large drop means the store and the pairs file describe different cohorts
            # (e.g. a store cached before the #170 rebuild joined against new pairs). Left
            # silent, that surfaces only as a suspiciously small n in the table.
            if total and dropped / total > 0.05:
                print(
                    f"WARNING {finding}: {dropped}/{total} store cases "
                    f"({100*dropped/total:.1f}%) had no matching pairs row and were dropped. "
                    f"Store and pairs likely come from different cohorts; check the tag."
                )

    if not per_finding:
        raise SystemExit(
            f"no stores found for split={args.split} limit={args.limit} "
            f"model={args.model_slug}; check {WORK/'stores'} for "
            f"perfinding_*_{args.split}_n{args.limit}_{args.model_slug}.npz"
        )

    # Pool by weighting each finding by its case count.
    tot = sum(v["n"] for v in per_finding.values())
    def wavg(key: str) -> float | None:
        vals = [(v[key], v["n"]) for v in per_finding.values() if v.get(key) is not None]
        return float(sum(x * w for x, w in vals) / sum(w for _, w in vals)) if vals else None

    n_changed = sum(v["n_truth_changed"] for v in per_finding.values())
    pooled = {
        "n_findings": len(per_finding),
        "n_total": tot,
        "concordant_accuracy": wavg("concordant_accuracy"),
        "discordant_accuracy": wavg("discordant_accuracy"),
        "flip_rate": wavg("flip_rate"),
        "n_truth_changed": n_changed,
        "flip_rate_truth_changed": (
            float(
                sum(
                    v["flip_rate_truth_changed"] * v["n_truth_changed"]
                    for v in per_finding.values()
                    if v["flip_rate_truth_changed"] is not None
                )
                / n_changed
            )
            if n_changed
            else None
        ),
        "image_ignoring_rate": wavg("image_ignoring_rate"),
        "never_diverged_rate": wavg("never_diverged_rate"),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"pooled": pooled, "per_finding": per_finding}, indent=2))

    hdr = (f"{'finding':<24}{'n':>6}{'acc_con':>9}{'acc_dis':>9}{'flip':>7}"
           f"{'flip|chg':>9}{'n_chg':>7}{'nodiv%':>8}{'commit*':>8}{'pkdiv':>7}")
    print(hdr)
    print("-" * len(hdr))
    for f, v in sorted(per_finding.items(), key=lambda kv: -kv[1]["n"]):
        fc = v["flip_rate_truth_changed"]
        ad = v["discordant_accuracy"]
        ad_s = f"{ad:.3f}" if ad is not None else "n/a"
        fc_s = f"{fc:.3f}" if fc is not None else "n/a"
        cd = v["median_commitment_layer_diverged_only"]
        cd_s = f"{cd:.1f}" if cd is not None else "n/a"
        print(
            f"{f:<24}{v['n']:>6}{v['concordant_accuracy']:>9.3f}{ad_s:>9}"
            f"{v['flip_rate']:>7.3f}{fc_s:>9}{v['n_truth_changed']:>7}"
            f"{100*v['never_diverged_rate']:>8.1f}{cd_s:>8}{v['peak_divergence_median']:>7.3f}"
        )
    print("-" * len(hdr))
    p_ad = pooled["discordant_accuracy"]
    p_fc = pooled["flip_rate_truth_changed"]
    p_ad_s = f"{p_ad:.3f}" if p_ad is not None else "n/a"
    p_fc_s = f"{p_fc:.3f}" if p_fc is not None else "n/a"
    print(
        f"{'POOLED':<24}{pooled['n_total']:>6}"
        f"{pooled['concordant_accuracy']:>9.3f}{p_ad_s:>9}"
        f"{pooled['flip_rate']:>7.3f}{p_fc_s:>9}{pooled['n_truth_changed']:>7}"
        f"{100*pooled['never_diverged_rate']:>8.1f}"
    )
    if any(v["threshold_near_median_peak"] for v in per_finding.values()):
        print(
            "\nWARNING: median peak divergence sits within 50% of the convergence threshold "
            "for at least one finding. The diverged/not split is therefore highly "
            "threshold-sensitive and no commitment layer here should be quoted without the "
            "EXP-M37 #92 threshold sweep alongside it."
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
