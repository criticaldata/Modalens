#!/usr/bin/env python3
"""Cohen's kappa for the image-ignoring rate on every MIMIC-CXR finding. CPU only.

The image-ignoring rate is an agreement statistic: it asks whether the concordant and the
discordant readout landed on the same answer. Agreement has a chance-expected level that
depends only on the two branches' marginal answer rates, so the paper reports it corrected
(`modalens.bias_floor`, #418). The paper's table prints five of the fourteen findings and
says all fourteen are computed; until this script no committed record held the other nine,
so the claim rested on a sweep that scored five stores. This scores all fourteen per-finding
test stores with the two-marginal (Cohen) form and writes one summary the supplement reads.

Per finding, at n = 3,199 cases each:

  * observed agreement: the image-ignoring rate, final-layer argmax equal across branches;
  * chance-expected, condition-specific: p_c p_d + (1 - p_c)(1 - p_d), where p_c and p_d
    are the yes-rates of the concordant and discordant branches, Cohen's chance agreement;
  * chance-expected, pooled: p^2 + (1 - p)^2 at the pooled yes-rate, the one-marginal form
    the paper also quotes, kept here so the two can be compared;
  * raw excess: observed minus expected, bounded above by 1 - expected;
  * kappa: (observed - expected) / (1 - expected), using the condition-specific expectation.

    python scripts/mimic_perfinding_kappa.py --stores-dir <dir> --pairs <mimic_test.json> \
        --out results/mimic-cxr/<run_dir>/summary.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from modalens.bias_floor import bias_floor
from modalens.trajectory import final_answer

# CheXpert's fourteen labels, in the order the paper's per-finding stores use.
FINDINGS = (
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
    "Fracture", "Lung Lesion", "Lung Opacity", "Pleural Effusion", "Pleural Other",
    "Pneumonia", "Pneumothorax", "Support Devices", "No Finding",
)


def store_name(finding: str, variant: str) -> str:
    return f"perfinding_{re.sub(r'[^a-z0-9]+', '_', finding.lower())}_test_n3199_{variant}.npz"


_KAPPA_SUBJECT_RE = re.compile(r"/(p\d{7,8})/")


def patient_of(image_path: str, fallback: str) -> str:
    """MIMIC subject id from the image path, the same rule summarize_all14_no_report.py uses.

    Case ids are dicom ids, one per case, so clustering on them would give a case-level
    bootstrap with 3,199 groups instead of the 293 patients the interval must cluster on.
    """
    match = _KAPPA_SUBJECT_RE.search(image_path or "")
    return match.group(1) if match else fallback


def _kappa_from_sums(agree: float, con_yes: float, dis_yes: float, n: float) -> float:
    """Cohen's kappa from resampled sums; nan where the chance level leaves no room."""
    if n <= 0:
        return float("nan")
    observed = agree / n
    p_c, p_d = con_yes / n, dis_yes / n
    expected = p_c * p_d + (1.0 - p_c) * (1.0 - p_d)
    if 1.0 - expected <= 1e-12:
        return float("nan")
    return (observed - expected) / (1.0 - expected)


def bootstrap_kappa_ci(agree: np.ndarray, con_yes: np.ndarray, dis_yes: np.ndarray,
                       patients: np.ndarray, n_boot: int, seed: int) -> dict:
    """Patient-clustered percentile CIs for observed agreement and for kappa.

    Kappa depends on both branches' marginals, so it cannot be bootstrapped as the mean of a
    per-case scalar: each draw has to recompute the marginals from the resampled cases. The
    three indicator vectors are therefore resampled JOINTLY, by patient, and kappa is rebuilt
    from the resampled sums. Resampling them separately would break the pairing that makes the
    chance level condition-specific in the first place.
    """
    uniq, inverse = np.unique(patients, return_inverse=True)
    if len(uniq) < 2:
        nan2 = [float("nan"), float("nan")]
        return {"observed_agreement_ci95": nan2, "kappa_ci95": nan2, "n_patients": int(len(uniq))}
    k = len(uniq)
    s_agree = np.bincount(inverse, weights=agree.astype(float), minlength=k)
    s_con = np.bincount(inverse, weights=con_yes.astype(float), minlength=k)
    s_dis = np.bincount(inverse, weights=dis_yes.astype(float), minlength=k)
    counts = np.bincount(inverse, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    obs_boot = np.empty(n_boot)
    kap_boot = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        n = counts[pick].sum()
        obs_boot[b] = s_agree[pick].sum() / n if n > 0 else float("nan")
        kap_boot[b] = _kappa_from_sums(s_agree[pick].sum(), s_con[pick].sum(),
                                       s_dis[pick].sum(), n)
    return {
        "observed_agreement_ci95": [float(np.nanpercentile(obs_boot, 2.5)),
                                    float(np.nanpercentile(obs_boot, 97.5))],
        "kappa_ci95": [float(np.nanpercentile(kap_boot, 2.5)),
                       float(np.nanpercentile(kap_boot, 97.5))],
        "n_patients": int(k),
    }


def score_store(path: Path, expected_case_ids: set[str] | None,
                patient_by_case: dict[str, str] | None = None,
                n_boot: int = 2000, seed: int = 0) -> dict:
    data = np.load(path, allow_pickle=True)
    con, dis = np.asarray(data["concordant"]), np.asarray(data["discordant"])
    if con.shape != dis.shape or con.ndim != 3:
        raise SystemExit(f"{path.name}: unexpected readout shape {con.shape} vs {dis.shape}")
    labels = [str(a) for a in data["answer_labels"]]
    if labels != ["yes", "no"]:
        raise SystemExit(f"{path.name}: answer labels {labels}, expected ['yes', 'no']")
    case_ids = [str(c) for c in data["case_ids"]]
    n_in_pairs = (sum(1 for c in case_ids if c in expected_case_ids)
                  if expected_case_ids is not None else None)
    # decide logits-vs-probabilities from every row, not one sampled row (#389)
    as_logits = not np.allclose(con.sum(-1), 1.0, atol=1e-3)
    con_pred = np.array([final_answer(con[i], as_logits) for i in range(len(case_ids))])
    dis_pred = np.array([final_answer(dis[i], as_logits) for i in range(len(case_ids))])
    observed = float(np.mean(con_pred == dis_pred))
    yes = labels.index("yes")
    # Patient-clustered intervals. Reviews 1 (major 7) asked for these; every other headline in
    # the paper is bracketed and this table said "No intervals were computed."
    patients = np.array([(patient_by_case or {}).get(c, c) for c in case_ids])
    cis = bootstrap_kappa_ci((con_pred == dis_pred).astype(float),
                             (con_pred == yes).astype(float),
                             (dis_pred == yes).astype(float),
                             patients, n_boot, seed)
    cis = {k: ([round(x, 4) for x in v] if isinstance(v, list) else v) for k, v in cis.items()}
    cohen = bias_floor(observed, con_pred, labels=labels, other_predictions=dis_pred)
    pooled = bias_floor(observed, np.concatenate([con_pred, dis_pred]), labels=labels)
    return {
        "store": path.name,
        "model": str(data["model_name"]) if "model_name" in data.files else None,
        "model_revision": (str(data["model_revision"])
                           if "model_revision" in data.files else None),
        "readout": str(data["readout_method"]) if "readout_method" in data.files else None,
        "n": int(len(case_ids)),
        "n_case_ids_in_pairs_file": n_in_pairs,
        "yes_rate_concordant": round(float(np.mean(con_pred == yes)), 4),
        "yes_rate_discordant": round(float(np.mean(dis_pred == yes)), 4),
        "observed_agreement": round(cohen.observed, 4),
        "chance_expected_condition_specific": round(cohen.floor, 4),
        "chance_expected_pooled": round(pooled.floor, 4),
        "raw_excess": round(cohen.excess, 4),
        "kappa": round(cohen.normalized_excess, 4),
        "kappa_pooled_marginal": round(pooled.normalized_excess, 4),
        **cis,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stores-dir", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=None,
                    help="the test pairs file, to confirm every store case id is in it")
    ap.add_argument("--variant", default="27b")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    expected: set[str] | None = None
    patient_by_case: dict[str, str] | None = None
    if args.pairs is not None:
        rows = json.loads(args.pairs.read_text())
        expected = {str(r.get("case_id", r.get("id"))) for r in rows if isinstance(r, dict)}
        patient_by_case = {
            str(r.get("case_id", r.get("id"))): patient_of(
                str(r.get("concordant_image_id", "")), str(r.get("case_id", r.get("id"))))
            for r in rows if isinstance(r, dict)}

    rows = []
    for finding in FINDINGS:
        path = args.stores_dir / store_name(finding, args.variant)
        if not path.is_file():
            raise SystemExit(f"missing store for {finding}: {path}")
        row = score_store(path, expected, patient_by_case, args.n_boot, args.seed)
        row = {"finding": finding, **row}
        rows.append(row)
        print(f"{finding:28s} n={row['n']} observed={row['observed_agreement']:.3f} "
              f"expected={row['chance_expected_condition_specific']:.3f} "
              f"kappa={row['kappa']:.3f}")

    kappas = [r["kappa"] for r in rows]
    max_marginal_gap = max(abs(r["yes_rate_concordant"] - r["yes_rate_discordant"])
                           for r in rows)
    max_form_gap = max(abs(r["chance_expected_condition_specific"]
                           - r["chance_expected_pooled"]) for r in rows)
    summary = {
        "task": "Cohen's kappa for the image-ignoring rate on all 14 MIMIC-CXR findings, "
                "condition-specific marginals",
        "n_findings": len(rows),
        "n_per_finding": sorted({r["n"] for r in rows}),
        "pooled_observed_agreement": round(float(np.mean(
            [r["observed_agreement"] for r in rows])), 4),
        "kappa_min": round(min(kappas), 4),
        "kappa_max": round(max(kappas), 4),
        "kappa_median": round(float(np.median(kappas)), 4),
        "max_yes_rate_gap_between_conditions": round(max_marginal_gap, 4),
        "max_gap_between_chance_forms": round(max_form_gap, 4),
        "definition": {
            "observed_agreement": "final-layer argmax equal across the concordant and "
                                  "discordant branches (the image-ignoring rate)",
            "chance_expected_condition_specific": "p_c * p_d + (1 - p_c) * (1 - p_d), the "
                                                  "yes-rates of the two branches (Cohen)",
            "chance_expected_pooled": "p^2 + (1 - p)^2 at the pooled yes-rate",
            "kappa": "(observed - expected) / (1 - expected), condition-specific expected",
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}: {len(rows)} findings, kappa {min(kappas):.3f} to "
          f"{max(kappas):.3f}, marginals differ by at most {max_marginal_gap:.3f}")


if __name__ == "__main__":
    main()
