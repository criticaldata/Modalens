#!/usr/bin/env python3
"""EXP-M64 #270: condition_accuracy on MIMIC, split by clinical actionability.

Every MIMIC number so far measures CONSISTENCY: the image-ignoring rate says the answer did not
change when the image did. It does not say the answer was right. ``eval.condition_accuracy``
scores each condition against its OWN ground truth (``answer`` for concordant,
``discordant_answer`` for discordant), which is the distinction that matters here because
``discordant_answer`` is non-null on 100% of test pairs and DIFFERS from ``answer`` on 2321 of
3199 (72.6%). For nearly three quarters of the cohort, being right after the swap means giving a
different answer, so consistency and correctness are opposite predictions there.

The tier grouping below is committed in the same commit as this driver, BEFORE any result is
read, so it cannot be tuned to the outcome. Tier 1 is the number a clinical reader cares about
most: a high overall accuracy that hides a tier-1 false-negative problem is exactly the failure
this exists to surface.

CPU only. The per-finding readouts are already cached, so predictions are read from the stores
rather than re-decoded; a GPU slot here would sit idle on numpy and is better spent on the
decode-bound experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.eval import condition_accuracy
from modalens.schema import Pair
from modalens.trajectory import final_answer, label_image_ignoring

# PRE-REGISTERED, committed before results are read. Do not reorder on the basis of any output.
TIERS: dict[str, tuple[str, ...]] = {
    "tier1_immediately_actionable": ("pneumothorax", "pleural_effusion"),
    "tier2_clinically_significant": (
        "consolidation", "pneumonia", "edema", "cardiomegaly", "lung_lesion",
    ),
    "tier3_incidental_descriptive": (
        "support_devices", "lung_opacity", "atelectasis", "fracture",
        "enlarged_cardiomediastinum", "pleural_other", "no_finding",
    ),
}

# Refuse to print a rate off a denominator this small; a 0/2 reads as 0% and means nothing.
MIN_N_FOR_RATE = 30

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def subject_of(pair: Pair) -> str:
    match = _SUBJECT_RE.search(pair.concordant_image_id or "")
    return match.group(1) if match else pair.case_id


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tier_of(finding: str) -> str:
    for tier, members in TIERS.items():
        if finding in members:
            return tier
    raise KeyError(f"finding {finding!r} is in no tier; the grouping must cover all 14 findings")


def rate(numer: int, denom: int) -> float | None:
    """None rather than a number when the denominator is below the committed minimum."""
    return numer / denom if denom >= MIN_N_FOR_RATE else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores-dir", type=Path, required=True)
    ap.add_argument("--pairs-dir", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model-slug", default="27b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    findings = sorted(f for members in TIERS.values() for f in members)
    per_finding = []
    pooled: dict[str, list] = {
        "correct_concordant": [], "correct_discordant": [], "ignoring": [],
        "fn_tier": [], "label_positive": [], "subject": [], "tier": [],
    }

    for finding in findings:
        store_path = None
        for suffix in ("_resid", ""):
            candidate = (args.stores_dir /
                         f"perfinding_{finding}_{args.split}_n3199_{args.model_slug}{suffix}.npz")
            if candidate.is_file():
                store_path = candidate
                break
        pairs_path = args.pairs_dir / f"mimic_{args.split}_{finding}.json"
        if store_path is None or not pairs_path.is_file():
            print(f"{finding:32s} SKIP (no cached store or pair file)", flush=True)
            per_finding.append({"finding": finding, "tier": tier_of(finding), "status": "missing"})
            continue

        store = ReadoutStore.load(store_path)
        by_id = {d["case_id"]: d for d in json.loads(pairs_path.read_text())}
        keep = [i for i, cid in enumerate(store.case_ids) if cid in by_id]
        pairs = [Pair(**by_id[store.case_ids[i]]) for i in keep]
        labels = store.answer_labels or ["yes", "no"]

        # Predictions from the FINAL layer of each cached readout: the model's real answer under
        # each condition. final_answer returns an index into answer_labels.
        con_pred = [labels[final_answer(store.concordant[i])] for i in keep]
        dis_pred = [labels[final_answer(store.discordant[i])] for i in keep]
        acc = condition_accuracy(pairs, con_pred, dis_pred)

        ignoring = np.array([
            label_image_ignoring(store.concordant[i], store.discordant[i]) for i in keep
        ])
        # False negative on the CONCORDANT arm: truth is the finding present ("yes") and the
        # model said absent. This is the clinically costly direction and the reason tier 1 is
        # broken out; a symmetric accuracy would hide it.
        positive = labels[0]
        fn = np.array([
            p.answer == positive and pred != positive
            for p, pred in zip(pairs, con_pred)
        ])
        n_positive = int(sum(p.answer == positive for p in pairs))
        subjects = np.array([subject_of(p) for p in pairs], dtype=object)
        tier = tier_of(finding)

        row = {
            "finding": finding,
            "tier": tier,
            "status": "ok",
            "store": store_path.name,
            "n_cases": len(pairs),
            "n_patients": int(len(np.unique(subjects))),
            "accuracy_concordant": acc.concordant,
            "accuracy_discordant": acc.discordant,
            "n_concordant": acc.n_concordant,
            "n_discordant": acc.n_discordant,
            "ignoring_rate": float(ignoring.mean()) if len(ignoring) else None,
            "n_label_positive": n_positive,
            "n_false_negative": int(fn.sum()),
            "false_negative_rate": rate(int(fn.sum()), n_positive),
        }
        per_finding.append(row)
        fnr = row["false_negative_rate"]
        print(f"{finding:32s} tier={tier[:5]} n={row['n_cases']:5d} "
              f"acc_con={acc.concordant if acc.concordant is None else round(acc.concordant, 4)} "
              f"acc_dis={acc.discordant if acc.discordant is None else round(acc.discordant, 4)} "
              f"ign={row['ignoring_rate']:.4f} "
              f"FNR={'n/a' if fnr is None else round(fnr, 4)} (n+={n_positive})", flush=True)

        pooled["label_positive"].extend([p.answer == positive for p in pairs])
        pooled["correct_concordant"].extend(
            [p.answer is not None and pred == p.answer for p, pred in zip(pairs, con_pred)])
        pooled["correct_discordant"].extend(
            [p.discordant_answer is not None and pred == p.discordant_answer
             for p, pred in zip(pairs, dis_pred)])
        pooled["ignoring"].extend(ignoring.tolist())
        pooled["fn_tier"].extend(fn.tolist())
        pooled["subject"].extend(subjects.tolist())
        pooled["tier"].extend([tier] * len(pairs))

    tier_summary = {}
    subj = np.array(pooled["subject"], dtype=object)
    tiers_arr = np.array(pooled["tier"], dtype=object)
    for tier in TIERS:
        mask = tiers_arr == tier
        if not mask.any():
            tier_summary[tier] = {"status": "no data"}
            continue
        con = np.array(pooled["correct_concordant"])[mask].astype(float)
        dis = np.array(pooled["correct_discordant"])[mask].astype(float)
        ign = np.array(pooled["ignoring"])[mask].astype(float)
        fn = np.array(pooled["fn_tier"])[mask]
        pos = np.array(pooled["label_positive"])[mask]
        groups = subj[mask]
        # Patient-clustered bootstrap: 3199 pairs come from 293 patients, so a case-level
        # interval would look far tighter than the data supports.
        uniq = np.unique(groups)
        rng = np.random.default_rng(args.seed)

        def cluster_ci(values: np.ndarray) -> list[float]:
            by = {g: values[groups == g] for g in uniq}
            stats = np.array([
                np.concatenate([by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]).mean()
                for _ in range(args.n_boot)
            ])
            return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]

        def cluster_ci_subset(values: np.ndarray, subset: np.ndarray) -> list[float]:
            """Patient-clustered CI over a SUBSET (e.g. label-positive cases only).

            Resamples whole patients, then keeps each drawn patient's in-subset cases. Patients
            with no in-subset case contribute nothing, which is correct: they carry no
            information about a rate defined only over positives. Restricting to patients who
            have at least one instead would condition the resample on the outcome.
            """
            by = {g: values[(groups == g) & subset] for g in uniq}
            stats = []
            for _ in range(args.n_boot):
                drawn = [by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]
                pool = np.concatenate(drawn) if drawn else np.array([])
                if pool.size:
                    stats.append(pool.mean())
            if not stats:
                return [float("nan"), float("nan")]
            arr = np.array(stats)
            return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

        tier_summary[tier] = {
            "n_cases": int(mask.sum()),
            "n_patients": int(len(uniq)),
            "accuracy_concordant": float(con.mean()),
            "accuracy_concordant_ci95": cluster_ci(con),
            "accuracy_discordant": float(dis.mean()),
            "accuracy_discordant_ci95": cluster_ci(dis),
            "ignoring_rate": float(ign.mean()),
            "ignoring_rate_ci95": cluster_ci(ign),
            "n_false_negative": int(fn.sum()),
            "false_negative_rate_over_cases": float(fn.mean()),
            "false_negative_rate_ci95": cluster_ci(fn.astype(float)),
            # The clinically meaningful denominator is label-POSITIVE cases, not all cases: a
            # missed pneumothorax can only occur where a pneumothorax is present, and dividing by
            # the whole cohort dilutes the rate by the negative prevalence. Both are reported so
            # the denominator is never ambiguous, and this is the one to quote.
            "n_label_positive": int(pos.sum()),
            "false_negative_rate_over_positives": (
                float(fn[pos].mean()) if pos.sum() >= MIN_N_FOR_RATE else None
            ),
            "false_negative_rate_over_positives_ci95": (
                cluster_ci_subset(fn.astype(float), pos) if pos.sum() >= MIN_N_FOR_RATE else None
            ),
        }
        t = tier_summary[tier]
        print(f"\n{tier}: n={t['n_cases']} patients={t['n_patients']}", flush=True)
        print(f"  acc concordant {t['accuracy_concordant']:.4f} "
              f"CI {[round(v, 4) for v in t['accuracy_concordant_ci95']]}", flush=True)
        print(f"  acc discordant {t['accuracy_discordant']:.4f} "
              f"CI {[round(v, 4) for v in t['accuracy_discordant_ci95']]}", flush=True)
        print(f"  ignoring       {t['ignoring_rate']:.4f} "
              f"CI {[round(v, 4) for v in t['ignoring_rate_ci95']]}", flush=True)
        print(f"  FN rate /cases {t['false_negative_rate_over_cases']:.4f} "
              f"CI {[round(v, 4) for v in t['false_negative_rate_ci95']]}", flush=True)
        fnp = t["false_negative_rate_over_positives"]
        print(f"  FN rate /pos   {'n/a' if fnp is None else round(fnp, 4)} "
              f"CI {t['false_negative_rate_over_positives_ci95']} "
              f"(n+={t['n_label_positive']})", flush=True)

    headline = None
    t1 = tier_summary.get("tier1_immediately_actionable", {})
    if t1.get("n_cases"):
        fnp = t1["false_negative_rate_over_positives"]
        headline = (
            f"Tier 1 (pneumothorax, pleural effusion): false-negative rate over label-positive "
            f"cases {'n/a' if fnp is None else round(fnp, 4)} "
            f"CI {t1['false_negative_rate_over_positives_ci95']} on "
            f"{t1['n_label_positive']} positives, and {t1['false_negative_rate_over_cases']:.4f} "
            f"CI {[round(v, 4) for v in t1['false_negative_rate_ci95']]} over all {t1['n_cases']} "
            f"cases / {t1['n_patients']} patients. Concordant accuracy "
            f"{t1['accuracy_concordant']:.4f}, discordant accuracy "
            f"{t1['accuracy_discordant']:.4f}. The gap between those two is correctness, not "
            f"consistency: discordant_answer differs from answer on 72.6% of the test cohort."
        )
        print(f"\nHEADLINE: {headline}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#270",
        "experiment": "EXP-M64 condition_accuracy by actionability tier",
        "split": args.split,
        "model_slug": args.model_slug,
        "tiers_preregistered": {k: list(v) for k, v in TIERS.items()},
        "min_n_for_rate": MIN_N_FOR_RATE,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "per_finding": per_finding,
        "per_tier": tier_summary,
        "headline": headline,
        # Stated, not silently relied on: the pre-registered random-swap filter is a no-op
        # because there are zero random swaps in any pair file on disk.
        "random_swap_filter": "no-op, zero random swaps present in any pair file",
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
