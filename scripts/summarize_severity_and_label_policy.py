#!/usr/bin/env python3
"""EXP-M22 #80 (severity dose-response) and EXP-M46 #101 (label-noise policy), combined.

Both need the same thing neither the manifest nor the pairs file carries: the FULL 14-column
CheXpert profile (including the -1.0 uncertain value) for both the concordant and discordant
image of every pair, joined from the raw ``mimic-cxr-2.0.0-chexpert.csv.gz`` by
(subject_id, study_id) parsed out of the image path. Sharing one join keeps the two analyses
from silently drifting onto different label tables.

CPU only, reads already-cached readout stores, no model load and no re-caching.

#80 SEVERITY DOSE-RESPONSE. Bucket each pair by the Hamming distance between the concordant and
discordant image's binarized (positive-vs-not) 14-label profile: how many findings differ, not
just whether the ONE asked-about finding differs. A Spearman trend test asks whether the flip
rate and (diverged-only) commitment layer move monotonically with that distance, on the
truth-changed subset only (mirrors #79's grounding-subset logic: only there does a genuinely
grounded model have any reason to flip).

#101 LABEL-NOISE POLICY SENSITIVITY. ``_primary_finding`` in the production adapter currently
drops -1.0 (uncertain) the same as blank, "uncertain-dropped". This recomputes the pooled
concordant/discordant accuracy and flip-rate-on-truth-changed under three policies applied to
the SAME cached predictions (never re-decoded, since the model's answer does not depend on how
we later score it against a relabelled ground truth):

* ``uncertain_dropped``   the shipped policy: -1.0 treated as no usable label for that column.
* ``uncertain_negative``  -1.0 treated as 0.0 (finding absent).
* ``uncertain_positive``  -1.0 treated as 1.0 (finding present).

Plus the high-confidence core: cases where the CheXpert label and the report TEXT agree (the
report contains the finding's own name or a close synonym), a cruder but real second cut per the
issue's own ask.

THE SENTINEL TRAP, again. Commitment medians here route through the diverged-only split
(never-diverged reported as a rate, never pooled into the median), the same #241-class guard
every other summarizer in this project already applies.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from modalens.datasets.mimic_cxr import CHEXPERT_LABELS
from modalens.eval import spearman_trend
from modalens.trajectory import analyze_case, softmax

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
RAW_CHEXPERT = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz")
_ID_RE = re.compile(r"/p(\d+)/s(\d+)/")

FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]


def _ids_of(image_id: str) -> tuple[str, str] | None:
    m = _ID_RE.search(image_id or "")
    return (m.group(1), m.group(2)) if m else None


def _load_raw_chexpert() -> dict[tuple[str, str], dict[str, float | None]]:
    """(subject_id, study_id) -> {CheXpert column: raw value, NaN dropped to None}."""
    import csv
    import gzip

    table: dict[tuple[str, str], dict[str, float | None]] = {}
    with gzip.open(RAW_CHEXPERT, "rt") as f:
        for row in csv.DictReader(f):
            key = (row["subject_id"], row["study_id"])
            table[key] = {
                col: (float(row[col]) if row.get(col) not in (None, "", "NaN") else None)
                for col in CHEXPERT_LABELS
                if col != "No Finding"
            }
    return table


def _profile_under_policy(raw: dict[str, float | None], policy: str) -> dict[str, float]:
    out = {}
    for col, v in raw.items():
        if v is None:
            out[col] = 0.0
        elif v == -1.0:
            out[col] = {"uncertain_dropped": 0.0, "uncertain_negative": 0.0,
                        "uncertain_positive": 1.0}[policy]
        else:
            out[col] = v
    return out


def _hamming(a: dict[str, float], b: dict[str, float]) -> int:
    return sum(1 for k in a if a[k] != b.get(k, 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out-severity", required=True)
    ap.add_argument("--out-label-policy", required=True)
    args = ap.parse_args()

    print("loading raw CheXpert table (227,827 studies)...", flush=True)
    raw_table = _load_raw_chexpert()

    severity_rows = []
    policy_rows: dict[str, list[dict]] = {
        "uncertain_dropped": [], "uncertain_negative": [], "uncertain_positive": [],
    }
    high_confidence_rows = []

    for finding in FINDINGS:
        store_path = WORK / "stores" / f"perfinding_{finding}_{args.split}_n3199_27b.npz"
        pairs_path = WORK / "pairs" / f"mimic_{args.split}_{finding}.json"
        if not store_path.is_file() or not pairs_path.is_file():
            continue
        data = np.load(store_path, allow_pickle=True)
        case_ids = [str(c) for c in data["case_ids"]]
        con, dis = data["concordant"], data["discordant"]
        answer_labels = [str(a) for a in data["answer_labels"]]
        by_case = {r["case_id"]: r for r in json.loads(pairs_path.read_text())}

        pred_con = [answer_labels[int(softmax(con[i, -1]).argmax())] for i in range(len(case_ids))]
        pred_dis = [answer_labels[int(softmax(dis[i, -1]).argmax())] for i in range(len(case_ids))]

        for i, cid in enumerate(case_ids):
            row = by_case.get(cid)
            if row is None:
                continue
            con_ids = _ids_of(row["concordant_image_id"])
            dis_ids = _ids_of(row["discordant_image_id"])
            if con_ids is None or dis_ids is None:
                continue
            con_raw = raw_table.get(con_ids)
            dis_raw = raw_table.get(dis_ids)
            if con_raw is None or dis_raw is None:
                continue

            traj = analyze_case(cid, con[i], dis[i], threshold=args.threshold)
            flip = pred_con[i] != pred_dis[i]
            gold_con, gold_dis = row.get("answer"), row.get("discordant_answer")
            truth_changed = gold_dis is not None and gold_con != gold_dis

            # --- #80: severity, uncertain_dropped policy (the shipped one) for the label used
            # to compute Hamming distance, since #101 is the arm that varies that choice.
            con_prof = _profile_under_policy(con_raw, "uncertain_dropped")
            dis_prof = _profile_under_policy(dis_raw, "uncertain_dropped")
            severity_rows.append({
                "case_id": cid, "finding": finding,
                "hamming_distance": _hamming(con_prof, dis_prof),
                "flip": bool(flip), "truth_changed": bool(truth_changed),
                "commitment_layer": traj.commitment_layer,
                "never_diverged": bool(traj.never_diverged),
                "n_layers": int(con.shape[1]),
            })

            # --- #101: label-noise policy sensitivity on the PRIMARY finding's own column only
            # (that is the column the question is actually asked about).
            col = " ".join(w.capitalize() if w != "of" else w for w in finding.split("_"))
            col = {"No Finding": "No Finding"}.get(col, col)
            raw_val = con_raw.get(col) if col in con_raw else (1.0 if finding == "no_finding" else None)
            for policy in policy_rows:
                if raw_val is None:
                    resolved = 0.0
                elif raw_val == -1.0:
                    resolved = {"uncertain_dropped": None, "uncertain_negative": 0.0,
                                "uncertain_positive": 1.0}[policy]
                else:
                    resolved = raw_val
                if resolved is None:
                    continue  # uncertain_dropped: this case has no usable label under this policy
                gold = "yes" if resolved == 1.0 else "no"
                policy_rows[policy].append({
                    "pred_con": pred_con[i], "gold_con": gold,
                    "pred_dis": pred_dis[i], "flip": flip,
                    "truth_changed_under_policy": (gold_dis is not None and gold != gold_dis),
                })

            # High-confidence core: label and report text agree in the crude sense that a
            # positive label's own finding name (lowercased) appears somewhere in the report.
            report_lower = (row.get("report") or "").lower()
            finding_words = finding.replace("_", " ")
            label_positive = raw_val == 1.0
            text_mentions = finding_words in report_lower
            if label_positive == text_mentions:
                high_confidence_rows.append({
                    "case_id": cid, "finding": finding, "flip": bool(flip),
                    "truth_changed": bool(truth_changed),
                })

    # ===== #80 output =====
    buckets: dict[int, list[dict]] = {}
    for r in severity_rows:
        if r["truth_changed"]:
            buckets.setdefault(r["hamming_distance"], []).append(r)
    dose = []
    for dist in sorted(buckets):
        rows = buckets[dist]
        n_layers = rows[0]["n_layers"]
        commit = np.array(
            [n_layers if r["never_diverged"] else
             (r["commitment_layer"] if r["commitment_layer"] is not None else n_layers)
             for r in rows]
        )
        never_div = np.array([r["never_diverged"] for r in rows])
        dose.append({
            "hamming_distance": dist,
            "n": len(rows),
            "flip_rate": float(np.mean([r["flip"] for r in rows])),
            "never_diverged_rate": float(never_div.mean()),
            "median_commitment_layer_diverged_only": (
                float(np.median(commit[~never_div])) if (~never_div).any() else None
            ),
        })
    # spearman_trend raises on a constant array (e.g. every bucket has the same flip rate)
    # rather than silently returning NaN; that is a real "cannot test this trend" state, not
    # an error in this driver, so it is reported as None rather than crashing the summary
    # (matches the _safe_trend pattern in run_mimic_swap_severity_dose_response.py).
    def _safe_trend(x, y):
        if len(x) <= 2:
            return None
        try:
            return spearman_trend(x, y)
        except ValueError:
            return None

    levels = np.array([d["hamming_distance"] for d in dose])
    flip_vals = np.array([d["flip_rate"] for d in dose])
    trend_flip = _safe_trend(levels, flip_vals)
    commit_vals = np.array([
        d["median_commitment_layer_diverged_only"] for d in dose
        if d["median_commitment_layer_diverged_only"] is not None
    ])
    commit_levels = np.array([
        d["hamming_distance"] for d in dose if d["median_commitment_layer_diverged_only"] is not None
    ])
    trend_commit = _safe_trend(commit_levels, commit_vals)

    out_severity = Path(args.out_severity)
    out_severity.parent.mkdir(parents=True, exist_ok=True)
    out_severity.write_text(json.dumps({
        "issue": "#80",
        "experiment": "EXP-M22 swap-severity dose-response",
        "n_pairs_scored": len(severity_rows),
        "n_truth_changed": sum(r["truth_changed"] for r in severity_rows),
        "dose_response": dose,
        "trend_flip_rate": {
            "rho": trend_flip.rho, "p_two_sided": trend_flip.p_two_sided
        } if trend_flip else None,
        "trend_commitment_layer": {
            "rho": trend_commit.rho, "p_two_sided": trend_commit.p_two_sided
        } if trend_commit else None,
    }, indent=2))
    print(f"wrote {out_severity}", flush=True)
    print(f"#80 severity dose-response: {len(dose)} buckets, "
          f"trend_flip rho={trend_flip.rho if trend_flip else None} "
          f"p={trend_flip.p_two_sided if trend_flip else None}", flush=True)

    # ===== #101 output =====
    policy_summary = {}
    for policy, rows in policy_rows.items():
        if not rows:
            policy_summary[policy] = {"n": 0}
            continue
        acc_con = float(np.mean([r["pred_con"] == r["gold_con"] for r in rows]))
        flips = np.array([r["flip"] for r in rows])
        changed = [r for r in rows if r["truth_changed_under_policy"]]
        policy_summary[policy] = {
            "n": len(rows),
            "concordant_accuracy": acc_con,
            "flip_rate": float(flips.mean()),
            "n_truth_changed": len(changed),
            "flip_rate_truth_changed": (
                float(np.mean([r["flip"] for r in changed])) if changed else None
            ),
        }
    if high_confidence_rows:
        hc_changed = [r for r in high_confidence_rows if r["truth_changed"]]
        high_confidence_summary = {
            "n": len(high_confidence_rows),
            "flip_rate": float(np.mean([r["flip"] for r in high_confidence_rows])),
            "n_truth_changed": len(hc_changed),
            "flip_rate_truth_changed": (
                float(np.mean([r["flip"] for r in hc_changed])) if hc_changed else None
            ),
        }
    else:
        high_confidence_summary = {"n": 0}

    out_policy = Path(args.out_label_policy)
    out_policy.parent.mkdir(parents=True, exist_ok=True)
    out_policy.write_text(json.dumps({
        "issue": "#101",
        "experiment": "EXP-M46 CheXpert label-noise / uncertain-label policy sensitivity",
        "policies": policy_summary,
        "high_confidence_core": high_confidence_summary,
        "primary_policy": "uncertain_dropped",
        "note": (
            "uncertain_dropped is the shipped production policy (modalens.datasets.mimic_cxr."
            "_primary_finding); the other two are recomputed here on the SAME cached "
            "predictions, never re-decoded, since the model's answer does not depend on how "
            "the ground truth is later scored"
        ),
    }, indent=2))
    print(f"wrote {out_policy}", flush=True)
    for policy, s in policy_summary.items():
        print(f"#101 {policy:20s} n={s.get('n')} acc={s.get('concordant_accuracy')} "
              f"flip={s.get('flip_rate')}", flush=True)


if __name__ == "__main__":
    main()
