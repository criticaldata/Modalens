#!/usr/bin/env python3
"""Signed, target-aligned soft-margin analysis of the MIMIC-CXR image swap (CPU only).

The paper's soft-logit paragraph reports the UNSIGNED change in the answer margin
``m = log p(yes) - log p(no)`` between the concordant and the discordant image (mean |delta|
0.690, 29.4% of argmax-unchanged trials moving by more than 0.5). Unsigned movement says the
image reaches the output; it does not say whether the movement is in the direction the
substituted image's own label calls for. This script adds the sign.

Definitions, per (case, finding) trial, at the OUTPUT layer (the last row of the cached
layerwise readout, the same ``logits[:, -1, :]`` every other summarizer in ``scripts/`` uses):

* ``m_c`` and ``m_d``: the yes-minus-no margin on the concordant and the discordant image.
  With a two-way answer space the log-softmax difference equals the logit difference exactly,
  so ``m`` is read straight off the cached pair.
* ``y_c`` and ``y_d`` in {-1, +1}: the report-derived label of the original and of the
  substituted image FOR THE FINDING ASKED (+1 = yes). ``y_c`` is the pairs record's own
  ``answer``. ``y_d`` is looked up in that finding's manifest by the discordant image id, the
  correction #453 / #455 established (the pairs record's ``discordant_answer`` field tracks the
  swapped image's primary CheXpert label, not the asked finding, and is not used here).
* changed-label trials, ``y_d != y_c``: ``Delta_aligned = y_d * (m_d - m_c)``. Positive means
  the swap moved the margin toward the substituted image's label.
* same-label trials, ``y_d == y_c``: ``|m_d - m_c|`` is the instability control, the movement
  the swap produces when the correct answer does not change.
* transitions on changed-label trials use the hard argmax readout: original correct and
  substituted correct, original correct becoming wrong, original wrong becoming correct, both
  wrong.
* the hard flip rate split by group, changed-label against same-label, with the difference
  (changed minus same). This is the paper's label-changed vs label-unchanged split under the
  asked-finding gold; the same split under the pairs record's ``discordant_answer`` field
  (``pairsfield_*``) is written beside it so the paper can state both definitions.

Uncertain and absent CheXpert labels are negative throughout, the paper's convention: the
manifests already score only ``1.0`` as positive, so ``-1.0`` and blank columns read as ``no``.
The 147 swap-source images whose every CheXpert column is blank or uncertain carry a blank
manifest answer; under the same convention they are ``no`` for every question, which is also
what ``modalens.datasets.mimic_cxr._discordant_answer`` returns for an empty positive set.
``--blank-gold drop`` instead excludes those trials (the #453 treatment), and the pooled
numbers under that policy are written as a sensitivity block.

Every interval is a percentile bootstrap that resamples PATIENTS, not trials (the MIMIC subject
directory in the image path, ``scripts/summarize_full_pool_cis.py:_patient_of``): a patient's
trials across all findings move together in a draw. All statistics of one population share
the same draws.

Also written, for the paper to state its own baseline per table: the label counts, majority
baseline, micro, balanced and macro (per-finding mean) accuracy of the concordant readout on
the full 44,786-trial set.

CPU only, no GPU, no model load; reads the cached ``.npz`` stores, the pairs files and the
per-finding manifests. Usage::

    python scripts/summarize_aligned_margin.py --out-dir results/mimic-cxr/<run>/metrics
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from modalens.trajectory import softmax

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")

# one name per bootstrapped statistic, in the order _stats returns them
STAT_NAMES = [
    "changed_mean_delta_aligned",
    "changed_median_delta_aligned",
    "changed_frac_delta_aligned_positive",
    "changed_mean_abs_delta",
    "changed_frac_orig_correct_sub_correct",
    "changed_frac_orig_correct_sub_wrong",
    "changed_frac_orig_wrong_sub_correct",
    "changed_frac_orig_wrong_sub_wrong",
    "same_mean_abs_delta",
    "same_frac_abs_delta_gt_0p5",
    "flip_rate_hard_argmax",
    "flip_rate_changed_label",
    "flip_rate_same_label",
    "flip_rate_diff_changed_minus_same",
    "pairsfield_flip_rate_changed_label",
    "pairsfield_flip_rate_same_label",
    "pairsfield_flip_rate_diff_changed_minus_same",
    "baseline_micro_accuracy_concordant",
    "baseline_balanced_accuracy_concordant",
]


def _patient_of(image_id: str, case_id: str) -> str:
    """``scripts/summarize_full_pool_cis.py:_patient_of``: the MIMIC subject directory in the
    image path, falling back to the case id as a singleton group."""
    m = _SUBJECT_RE.search(image_id or "")
    return m.group(1) if m else case_id


def asked_finding_gold(finding: str, split: str) -> dict[str, str]:
    """Per-image ground truth for the asked finding, from that finding's own manifest
    (``scripts/summarize_pairing_tiers.py:asked_finding_gold``). A blank answer is kept as
    the empty string so the caller can apply the blank-gold policy explicitly."""
    manifest = WORK / "manifests" / f"mimic_{split}_{finding}.csv"
    gold: dict[str, str] = {}
    with manifest.open() as fh:
        for row in csv.DictReader(fh):
            image = row.get("image_id")
            if image:
                gold[image] = str(row.get("answer", "")).strip().lower()
    return gold


def load_finding(finding: str, split: str, model: str, limit: int, blank_gold: str) -> dict:
    """One finding's trials as flat arrays, in store order. Same store, pairs file and
    prediction rule as ``summarize_pairing_tiers.py`` / ``summarize_full_pool_cis.py``."""
    store = WORK / "stores" / f"perfinding_{finding}_{split}_n{limit}_{model}.npz"
    pairs_path = WORK / "pairs" / f"mimic_{split}_{finding}.json"
    d = np.load(store, allow_pickle=True)
    concordant, discordant = d["concordant"], d["discordant"]
    case_ids = [str(c) for c in d["case_ids"]]
    answer_labels = [str(a) for a in d["answer_labels"]]
    i_yes, i_no = answer_labels.index("yes"), answer_labels.index("no")

    rows = {p["case_id"]: p for p in json.loads(pairs_path.read_text())}
    matched = [i for i, c in enumerate(case_ids) if c in rows]
    if len(matched) != len(case_ids):
        raise SystemExit(f"{finding}: {len(case_ids) - len(matched)} store cases not in pairs")

    # output-layer readout, the last cached layer, as every other summarizer reads it
    out_c = concordant[:, -1, :].astype(np.float64)
    out_d = discordant[:, -1, :].astype(np.float64)
    m_c = out_c[:, i_yes] - out_c[:, i_no]
    m_d = out_d[:, i_yes] - out_d[:, i_no]
    pred_c = softmax(out_c, axis=-1).argmax(-1)
    pred_d = softmax(out_d, axis=-1).argmax(-1)
    pred_c_yes = pred_c == i_yes
    pred_d_yes = pred_d == i_yes

    gold = asked_finding_gold(finding, split)
    y_c, y_d, keep, patients, blank, prev_changed = [], [], [], [], 0, []
    for i in matched:
        rec = rows[case_ids[i]]
        con = str(rec.get("answer", "")).strip().lower()
        if con not in ("yes", "no"):
            raise SystemExit(f"{finding}: case {case_ids[i]} has no concordant answer")
        if gold.get(rec["concordant_image_id"], con) != con:
            raise SystemExit(f"{finding}: pairs answer disagrees with manifest for {case_ids[i]}")
        image = rec.get("discordant_image_id")
        if image not in gold:
            raise SystemExit(f"{finding}: swapped image {image} not in manifest")
        sub = gold[image]
        if sub == "":
            blank += 1
            if blank_gold == "drop":
                keep.append(False)
                sub = "no"  # placeholder, row is dropped below
            else:
                keep.append(True)
                sub = "no"  # absent label read as negative
        else:
            keep.append(True)
        prev = str(rec.get("discordant_answer", "")).strip().lower()
        prev_changed.append(prev in ("yes", "no") and prev != con)
        y_c.append(1 if con == "yes" else -1)
        y_d.append(1 if sub == "yes" else -1)
        patients.append(_patient_of(rec.get("concordant_image_id", ""), case_ids[i]))

    keep = np.asarray(keep, dtype=bool)
    idx = np.asarray(matched)[keep]
    y_c = np.asarray(y_c)[keep]
    y_d = np.asarray(y_d)[keep]
    return {
        "finding": finding,
        "n_store": len(case_ids),
        "n_blank_gold_swapped": blank,
        "changed_pairsfield": np.asarray(prev_changed, dtype=bool)[keep],
        "patient": np.asarray(patients)[keep],
        "y_c": y_c,
        "y_d": y_d,
        "m_c": m_c[idx],
        "m_d": m_d[idx],
        "pred_c_yes": pred_c_yes[idx],
        "pred_d_yes": pred_d_yes[idx],
        "swap_source": np.asarray([rows[case_ids[i]].get("swap_source") for i in matched])[keep],
    }


def concat(parts: list[dict], key: str) -> np.ndarray:
    return np.concatenate([p[key] for p in parts])


def _stats(t: dict, sel: np.ndarray | None = None) -> np.ndarray:
    """All bootstrapped statistics of one population (optionally a resampled index)."""
    if sel is None:
        sel = slice(None)
    changed = t["changed"][sel]
    same = ~changed
    da = t["delta_aligned"][sel]
    ad = t["abs_delta"][sel]
    ok_c = t["orig_ok"][sel]
    ok_d = t["sub_ok"][sel]
    y_yes = t["y_c_yes"][sel]
    flip = t["flip"][sel]
    changed_pf = t["changed_pairsfield"][sel]
    n_ch = max(int(changed.sum()), 1)
    n_same = max(int(same.sum()), 1)
    tpr = ok_c[y_yes].mean() if y_yes.any() else np.nan
    tnr = ok_c[~y_yes].mean() if (~y_yes).any() else np.nan
    return np.array([
        da[changed].mean() if changed.any() else np.nan,
        np.median(da[changed]) if changed.any() else np.nan,
        (da[changed] > 0).sum() / n_ch,
        ad[changed].mean() if changed.any() else np.nan,
        (ok_c[changed] & ok_d[changed]).sum() / n_ch,
        (ok_c[changed] & ~ok_d[changed]).sum() / n_ch,
        (~ok_c[changed] & ok_d[changed]).sum() / n_ch,
        (~ok_c[changed] & ~ok_d[changed]).sum() / n_ch,
        ad[same].mean() if same.any() else np.nan,
        (ad[same] > 0.5).sum() / n_same,
        flip.mean(),
        flip[changed].mean() if changed.any() else np.nan,
        flip[same].mean() if same.any() else np.nan,
        (flip[changed].mean() - flip[same].mean()) if (changed.any() and same.any()) else np.nan,
        flip[changed_pf].mean() if changed_pf.any() else np.nan,
        flip[~changed_pf].mean() if (~changed_pf).any() else np.nan,
        (flip[changed_pf].mean() - flip[~changed_pf].mean()) if (changed_pf.any() and (~changed_pf).any()) else np.nan,
        ok_c.mean(),
        (tpr + tnr) / 2,
    ])


def trial_table(parts: list[dict]) -> dict:
    y_c, y_d = concat(parts, "y_c"), concat(parts, "y_d")
    m_c, m_d = concat(parts, "m_c"), concat(parts, "m_d")
    pc, pd = concat(parts, "pred_c_yes"), concat(parts, "pred_d_yes")
    y_c_yes, y_d_yes = y_c > 0, y_d > 0
    return {
        "patient": concat(parts, "patient"),
        "changed": y_c != y_d,
        "delta_aligned": y_d * (m_d - m_c),
        "abs_delta": np.abs(m_d - m_c),
        "orig_ok": pc == y_c_yes,
        "sub_ok": pd == y_d_yes,
        "y_c_yes": y_c_yes,
        "flip": pc != pd,
        "changed_pairsfield": concat(parts, "changed_pairsfield"),
    }


def bootstrap(t: dict, n_boot: int, seed: int, alpha: float = 0.05) -> dict:
    """Patient-clustered percentile bootstrap of every statistic at once. Same resampling
    rule as ``summarize_full_pool_cis.py:_patient_bootstrap_ci``: draw patients with
    replacement, keep every trial of each drawn patient."""
    point = _stats(t)
    patients = t["patient"]
    uniq, inverse = np.unique(patients, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(uniq.size + 1))
    by_patient = [order[bounds[k]:bounds[k + 1]] for k in range(uniq.size)]
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, point.size))
    for b in range(n_boot):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        sel = np.concatenate([by_patient[k] for k in pick])
        boots[b] = _stats(t, sel)
    lo = np.nanquantile(boots, alpha / 2, axis=0)
    hi = np.nanquantile(boots, 1 - alpha / 2, axis=0)
    out = {}
    for k, name in enumerate(STAT_NAMES):
        out[name] = {"point": _f(point[k]), "low": _f(lo[k]), "high": _f(hi[k])}
    out["_n_patients"] = int(uniq.size)
    return out


def _f(x) -> float | None:
    return None if (x is None or not np.isfinite(x)) else float(x)


def counts(t: dict, parts: list[dict]) -> dict:
    changed = t["changed"]
    y_yes = t["y_c_yes"]
    n = int(changed.size)
    n_yes = int(y_yes.sum())
    n_no = n - n_yes
    per_finding_acc = [float((p["pred_c_yes"] == (p["y_c"] > 0)).mean()) for p in parts]
    return {
        "n_trials": n,
        "n_changed_label": int(changed.sum()),
        "n_same_label": int((~changed).sum()),
        "n_changed_no_to_yes": int((changed & ~y_yes).sum()),
        "n_changed_yes_to_no": int((changed & y_yes).sum()),
        "n_patients": int(np.unique(t["patient"]).size),
        "n_yes_labels_concordant": n_yes,
        "n_no_labels_concordant": n_no,
        "majority_baseline": max(n_yes, n_no) / n,
        "baseline_macro_accuracy_concordant": float(np.mean(per_finding_acc)) if len(parts) > 1 else per_finding_acc[0],
        "n_blank_gold_swapped": int(sum(p["n_blank_gold_swapped"] for p in parts)),
        "n_flips_hard_argmax": int(t["flip"].sum()),
        "n_flips_changed_label": int((t["flip"] & changed).sum()),
        "n_flips_same_label": int((t["flip"] & ~changed).sum()),
        "n_changed_by_pairs_record_field": int(t["changed_pairsfield"].sum()),
        "n_same_by_pairs_record_field": int((~t["changed_pairsfield"]).sum()),
        "n_flips_pairsfield_changed_label": int((t["flip"] & t["changed_pairsfield"]).sum()),
        "n_flips_pairsfield_same_label": int((t["flip"] & ~t["changed_pairsfield"]).sum()),
        "swap_source": dict(Counter(concat(parts, "swap_source").tolist())),
    }


def summarize(parts: list[dict], n_boot: int, seed: int) -> dict:
    t = trial_table(parts)
    return {"counts": counts(t, parts), "stats": bootstrap(t, n_boot, seed)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="27b")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blank-gold", choices=["negative", "drop"], default="negative",
                    help="how a swapped image with no usable CheXpert label is scored: "
                         "'negative' (the paper's absent-as-negative convention, default) "
                         "or 'drop' (excluded, the #453 treatment)")
    ap.add_argument("--no-sensitivity", action="store_true",
                    help="skip the pooled re-run under the other blank-gold policy")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    parts = [load_finding(f, args.split, args.model, args.limit, args.blank_gold)
             for f in FINDINGS]
    pooled = summarize(parts, args.n_boot, args.seed)
    per_finding = []
    for p in parts:
        one = summarize([p], args.n_boot, args.seed)
        per_finding.append({"finding": p["finding"], **one})

    other = "drop" if args.blank_gold == "negative" else "negative"
    sensitivity = None
    if not args.no_sensitivity:
        alt = [load_finding(f, args.split, args.model, args.limit, other) for f in FINDINGS]
        sensitivity = {"blank_gold": other, **summarize(alt, args.n_boot, args.seed)}

    config = {
        "split": args.split, "model": args.model, "limit": args.limit,
        "n_boot": args.n_boot, "seed": args.seed, "blank_gold": args.blank_gold,
        "readout_layer": "last cached layer (output), logits[:, -1, :]",
        "margin": "log p(yes) - log p(no) = logit_yes - logit_no over the two-way answer space",
        "delta_aligned": "y_d * (m_d - m_c) on trials with y_d != y_c, y in {-1,+1}, +1 = yes",
        "y_c_source": "pairs record answer, cross-checked against the finding's manifest",
        "y_d_source": "finding-specific manifest answer looked up by discordant image id; "
                      "uncertain and absent CheXpert labels are negative",
        "bootstrap": "percentile, patient-clustered (MIMIC subject id from the image path), "
                     "all statistics of a population share the same draws",
        "findings": FINDINGS,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(
        {"config": config, "pooled": pooled, "sensitivity": sensitivity}, indent=2) + "\n")
    (args.out_dir / "per_finding.json").write_text(json.dumps(per_finding, indent=2) + "\n")

    c, s = pooled["counts"], pooled["stats"]
    print(f"n_trials={c['n_trials']} changed={c['n_changed_label']} same={c['n_same_label']} "
          f"patients={c['n_patients']} blank_gold_swapped={c['n_blank_gold_swapped']}")
    for name in STAT_NAMES:
        v = s[name]
        print(f"{name:42s} {v['point']:.4f} [{v['low']:.4f}, {v['high']:.4f}]")
    print(f"majority_baseline={c['majority_baseline']:.4f} "
          f"macro_accuracy={c['baseline_macro_accuracy_concordant']:.4f} "
          f"yes={c['n_yes_labels_concordant']} no={c['n_no_labels_concordant']}")
    print(f"wrote {args.out_dir}/summary.json and per_finding.json")


if __name__ == "__main__":
    main()
