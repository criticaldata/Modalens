#!/usr/bin/env python3
"""Confirmatory subset of the MIMIC-CXR image swap on manually annotated report labels (CPU only).

The image-swap audit scores the model against CheXpert labels that an automated labeler
extracted from the same report the model reads, so a reviewer asked for a subset whose label
change does not depend on that labeler. MIMIC-CXR-JPG 2.1.0 ships a manual annotation of the
687 test-set REPORTS, ``mimic-cxr-2.1.0-test-set-labeled.csv`` (a single radiologist reading
the report text, released to evaluate CheXpert and NegBio; CheXpert convention 1.0 / 0.0 /
-1.0 / blank). These are manual report labels, not image labels: the subset checks robustness
to automated label extraction, not independent visual ground truth. Throughout this script
and its outputs "radiologist label" means that manual report annotation. This script joins the
file onto the 3,199 test pairs and the cached per-case model outputs and reports, with counts
everywhere and patient-clustered bootstrap intervals:

1. coverage: pairs whose source study, substitute study, or both carry radiologist labels,
   and the trials (case x finding) that carry a radiologist label for the asked finding on
   both images;
2. label agreement between the automated (CheXpert) and the manual report label on the
   covered studies, per finding and pooled (the automated-extraction noise the circularity
   concern is partly about), and the same at trial level for the labels the audit scores
   against;
3. the confirmatory subset: trials whose manual report label for the asked finding DIFFERS
   between source and substitute study, with the answer-flip rate and the share of
   post-swap readouts that follow the substitute study's manual label, report present and
   report absent, and the paired absent-minus-present difference on shared trials;
4. accuracy against the manual report labels on the covered trials (concordant and
   discordant readout, micro and balanced), beside the same against the automated labels on
   the same trials;
5. the stale-report case inside the confirmatory subset: pairs where the substitute study's
   manual label contradicts the source's automated label, and the share of readouts that
   still follow the report when it is present.

Label conventions. The manual annotation is per report, so per study, and is applied to
every image of that study (source and substitute alike); a lateral or second view inherits
the study's label. Positive is ``1.0``; ``0.0``, ``-1.0`` (uncertain) and blank (not mentioned)
are negative, the same convention the audit's manifests use for the report-derived labels.
The uncertain-excluded sensitivity block (always written beside the primary one) drops every trial where either image's
radiologist label for the asked finding is ``-1.0``. The "any acute finding" question
(finding slug ``no_finding``) is answered "yes" iff any radiologist column other than
``No Finding`` is 1.0, mirroring ``modalens.datasets.mimic_cxr._discordant_answer``.

Model outputs, all MedGemma-27B forced-choice yes/no at the output layer (last cached row):

  (a) report present, all 14 questions per case: ``$WORK/stores/perfinding_<f>_test_n3199_27b.npz``
  (b) report present, one question per case: ``store_image_first.npz`` of the full-cohort
      modality-order record
  (c) report absent, one question per case: the cell D record's
      ``arm_image_question_{concordant,discordant}.json``
  (d) report absent, all 14 questions per case: ``$WORK/all14-no-report/<f>.npz`` for the
      findings whose ``.done_all14nr_<f>_test_27b`` flag exists when the script runs; the
      findings used are written to the summary.

Every interval is a percentile bootstrap that resamples PATIENTS (the MIMIC subject id of the
source image; 293 in the test cohort, of whom 90 carry a pair with radiologist labels on both
studies, and those 90 are the clusters the trial tables resample); all statistics of one
table share the same draws. A statistic whose subset is empty in a draw contributes NaN to
that draw and the interval is taken over the defined draws, whose count is written beside it.

Usage::

    python scripts/summarize_radiologist_subset.py --out-dir results/mimic-cxr/<run>/metrics
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

WORK = Path("/orcd/pool/005/sebasmos/modalens-runs")
LABELS = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels")
FINDINGS = [
    "atelectasis", "cardiomegaly", "consolidation", "edema",
    "enlarged_cardiomediastinum", "fracture", "lung_lesion", "lung_opacity",
    "pleural_effusion", "pleural_other", "pneumonia", "pneumothorax",
    "support_devices", "no_finding",
]
# slug -> (radiologist csv column, CheXpert csv column). The radiologist file calls the
# opacity column "Airspace Opacity"; the report-derived file calls it "Lung Opacity".
COLUMNS = {
    "atelectasis": ("Atelectasis", "Atelectasis"),
    "cardiomegaly": ("Cardiomegaly", "Cardiomegaly"),
    "consolidation": ("Consolidation", "Consolidation"),
    "edema": ("Edema", "Edema"),
    "enlarged_cardiomediastinum": ("Enlarged Cardiomediastinum", "Enlarged Cardiomediastinum"),
    "fracture": ("Fracture", "Fracture"),
    "lung_lesion": ("Lung Lesion", "Lung Lesion"),
    "lung_opacity": ("Airspace Opacity", "Lung Opacity"),
    "pleural_effusion": ("Pleural Effusion", "Pleural Effusion"),
    "pleural_other": ("Pleural Other", "Pleural Other"),
    "pneumonia": ("Pneumonia", "Pneumonia"),
    "pneumothorax": ("Pneumothorax", "Pneumothorax"),
    "support_devices": ("Support Devices", "Support Devices"),
    "no_finding": ("No Finding", "No Finding"),
}
_SUBJECT_RE = re.compile(r"/(p\d{7,})/")
_STUDY_RE = re.compile(r"/s(\d+)/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dicom_of(path: str) -> str:
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _study_of(path: str) -> str:
    return _STUDY_RE.search(path).group(1)


def _patient_of(path: str) -> str:
    return _SUBJECT_RE.search(path).group(1)


def _open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    """study_id -> {column: raw string}; raw values kept so the policy is applied explicitly."""
    out = {}
    with _open_text(path) as fh:
        for row in csv.DictReader(fh):
            out[str(row["study_id"])] = row
    return out


def _yes(raw: str) -> bool:
    return raw.strip() == "1.0"


def _uncertain(raw: str) -> bool:
    return raw.strip() == "-1.0"


def rad_answer(labels: dict[str, str], finding: str) -> tuple[bool, bool]:
    """(answer is yes, uncertain) for the asked finding under the primary policy."""
    if finding == "no_finding":
        others = [labels[COLUMNS[f][0]] for f in FINDINGS if f != "no_finding"]
        yes = any(_yes(v) for v in others)
        return yes, (not yes) and any(_uncertain(v) for v in others)
    raw = labels[COLUMNS[finding][0]]
    return _yes(raw), _uncertain(raw)


def manifest_gold(finding: str, split: str) -> dict[str, str]:
    gold = {}
    with (WORK / "manifests" / f"mimic_{split}_{finding}.csv").open() as fh:
        for row in csv.DictReader(fh):
            gold[row["image_id"]] = row.get("answer", "").strip().lower()
    return gold


def store_preds(path: Path, case_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Output-layer argmax readout (True = yes) for concordant and discordant image, in the
    order of ``case_ids``. The last cached row is the output, as every other summarizer reads it."""
    z = np.load(path, allow_pickle=True)
    labels = [str(a) for a in z["answer_labels"]]
    i_yes = labels.index("yes")
    order = {str(c): i for i, c in enumerate(z["case_ids"])}
    idx = np.asarray([order[c] for c in case_ids])
    pc = z["concordant"][idx, -1, :].argmax(-1) == i_yes
    pd = z["discordant"][idx, -1, :].argmax(-1) == i_yes
    return pc, pd


def json_preds(path: Path, case_ids: list[str], key: str) -> np.ndarray:
    rows = {r["case_id"]: r[key] for r in json.loads(path.read_text())["per_case"]}
    return np.asarray([rows[c] == "yes" for c in case_ids])


# ----------------------------------------------------------------------------- statistics


def _rate(mask: np.ndarray, sel: np.ndarray) -> float:
    return float(mask[sel].mean()) if sel.any() else float("nan")


def _balanced(pred: np.ndarray, truth: np.ndarray, sel: np.ndarray) -> float:
    p, t = pred[sel], truth[sel]
    if t.sum() == 0 or (~t).sum() == 0:
        return float("nan")
    return float(0.5 * ((p[t]).mean() + (~p[~t]).mean()))


def _acc_block(prefix: str, pc, pd, rc, rd, yc, yd, sel, out: dict) -> None:
    out[f"{prefix}_accuracy_concordant_vs_radiologist"] = _rate(pc == rc, sel)
    out[f"{prefix}_accuracy_discordant_vs_radiologist"] = _rate(pd == rd, sel)
    out[f"{prefix}_balanced_accuracy_concordant_vs_radiologist"] = _balanced(pc, rc, sel)
    out[f"{prefix}_balanced_accuracy_discordant_vs_radiologist"] = _balanced(pd, rd, sel)
    out[f"{prefix}_accuracy_concordant_vs_report"] = _rate(pc == yc, sel)
    out[f"{prefix}_accuracy_discordant_vs_report"] = _rate(pd == yd, sel)
    out[f"{prefix}_balanced_accuracy_concordant_vs_report"] = _balanced(pc, yc, sel)
    out[f"{prefix}_balanced_accuracy_discordant_vs_report"] = _balanced(pd, yd, sel)


def _swap_block(prefix: str, pc, pd, rd, yc, sel, out: dict) -> None:
    out[f"{prefix}_flip_rate"] = _rate(pc != pd, sel)
    out[f"{prefix}_follow_substitute_radiologist_after_swap"] = _rate(pd == rd, sel)
    out[f"{prefix}_follow_source_report_after_swap"] = _rate(pd == yc, sel)
    # split by direction of the confirmed change, since a readout with a strong yes prior
    # "follows" every no-to-yes swap for free
    out[f"{prefix}_follow_substitute_radiologist_no_to_yes"] = _rate(pd == rd, sel & rd)
    out[f"{prefix}_follow_substitute_radiologist_yes_to_no"] = _rate(pd == rd, sel & ~rd)
    out[f"{prefix}_follow_substitute_radiologist_direction_balanced"] = float(np.mean([
        out[f"{prefix}_follow_substitute_radiologist_no_to_yes"],
        out[f"{prefix}_follow_substitute_radiologist_yes_to_no"]]))
    out[f"{prefix}_flip_rate_no_to_yes"] = _rate(pc != pd, sel & rd)
    out[f"{prefix}_flip_rate_yes_to_no"] = _rate(pc != pd, sel & ~rd)


_PAIRED_KEYS = ("flip_rate", "follow_substitute_radiologist_after_swap",
                "follow_source_report_after_swap",
                "follow_substitute_radiologist_direction_balanced")


def trial_stats(t: dict, sel: np.ndarray | None = None, per_finding: bool = True) -> dict:
    """All statistics of one (possibly resampled) trial table. ``sel`` is an index array."""
    if sel is None:
        sel = np.arange(len(t["rc"]))
    rc, rd, yc, yd = t["rc"][sel], t["rd"][sel], t["yc"][sel], t["yd"][sel]
    pa_c, pa_d = t["pa_c"][sel], t["pa_d"][sel]
    pd_c, pd_d, has_d = t["pd_c"][sel], t["pd_d"][sel], t["has_d"][sel]
    oneq = t["oneq"][sel]
    pb_c, pb_d, pc_c, pc_d = t["pb_c"][sel], t["pb_d"][sel], t["pc_c"][sel], t["pc_d"][sel]
    fidx = t["fidx"][sel]
    all_ = np.ones(len(sel), dtype=bool)
    confirm = rc != rd
    stale = confirm & (rd != yc)
    o: dict[str, float] = {}

    # label agreement at trial level (the labels the audit scores against)
    o["trial_label_agreement_source"] = _rate(yc == rc, all_)
    o["trial_label_agreement_substitute"] = _rate(yd == rd, all_)
    o["trial_label_agreement_pooled"] = float(np.concatenate([yc == rc, yd == rd]).mean())

    # confirmatory subset
    o["n_confirmatory"] = float(confirm.sum())
    o["n_confirmatory_no_to_yes"] = float((confirm & rd).sum())
    o["n_confirmatory_yes_to_no"] = float((confirm & ~rd).sum())
    o["confirmatory_share_of_covered"] = _rate(confirm, all_)
    _swap_block("present_all14", pa_c, pa_d, rd, yc, confirm, o)
    o["present_all14_accuracy_concordant_vs_radiologist_confirmatory"] = _rate(pa_c == rc, confirm)
    cd = confirm & has_d
    o["n_confirmatory_with_absent_all14"] = float(cd.sum())
    _swap_block("absent_all14", pd_c, pd_d, rd, yc, cd, o)
    _swap_block("present_all14_on_absent_rows", pa_c, pa_d, rd, yc, cd, o)
    for k in _PAIRED_KEYS:
        o[f"paired_diff_all14_absent_minus_present_{k}"] = (
            o[f"absent_all14_{k}"] - o[f"present_all14_on_absent_rows_{k}"])
    c1 = confirm & oneq
    o["n_confirmatory_one_question"] = float(c1.sum())
    _swap_block("present_1q", pb_c, pb_d, rd, yc, c1, o)
    _swap_block("absent_1q", pc_c, pc_d, rd, yc, c1, o)
    for k in _PAIRED_KEYS:
        o[f"paired_diff_1q_absent_minus_present_{k}"] = o[f"absent_1q_{k}"] - o[f"present_1q_{k}"]
    # the same-label control: trials where the radiologist label does not change
    same = ~confirm
    o["n_same_label"] = float(same.sum())
    o["present_all14_flip_rate_same_label"] = _rate(pa_c != pa_d, same)
    o["absent_all14_flip_rate_same_label"] = _rate(pd_c != pd_d, same & has_d)
    o["present_all14_flip_rate_confirmatory_minus_same_label"] = (
        o["present_all14_flip_rate"] - o["present_all14_flip_rate_same_label"])
    o["present_1q_flip_rate_same_label"] = _rate(pb_c != pb_d, same & oneq)
    o["absent_1q_flip_rate_same_label"] = _rate(pc_c != pc_d, same & oneq)

    # accuracy on all covered trials
    o["n_covered"] = float(len(sel))
    o["n_covered_with_absent_all14"] = float(has_d.sum())
    o["n_covered_one_question"] = float(oneq.sum())
    _acc_block("present_all14", pa_c, pa_d, rc, rd, yc, yd, all_, o)
    _acc_block("present_all14_on_absent_rows", pa_c, pa_d, rc, rd, yc, yd, has_d, o)
    _acc_block("absent_all14", pd_c, pd_d, rc, rd, yc, yd, has_d, o)
    _acc_block("present_1q", pb_c, pb_d, rc, rd, yc, yd, oneq, o)
    _acc_block("absent_1q", pc_c, pc_d, rc, rd, yc, yd, oneq, o)
    o["radiologist_positive_rate_covered"] = float(np.concatenate([rc, rd]).mean())
    o["report_positive_rate_covered"] = float(np.concatenate([yc, yd]).mean())
    o["present_all14_yes_rate_concordant"] = _rate(pa_c, all_)
    o["present_all14_yes_rate_discordant"] = _rate(pa_d, all_)
    o["absent_all14_yes_rate_concordant"] = _rate(pd_c, has_d)
    o["absent_all14_yes_rate_discordant"] = _rate(pd_d, has_d)
    o["absent_1q_yes_rate_discordant"] = _rate(pc_d, oneq)

    # stale report inside the confirmatory subset
    o["n_stale_report"] = float(stale.sum())
    o["n_stale_report_radiologist_yes_report_no"] = float((stale & rd).sum())
    o["n_stale_report_radiologist_no_report_yes"] = float((stale & ~rd).sum())
    o["stale_present_all14_follow_report"] = _rate(pa_d == yc, stale)
    o["stale_present_all14_follow_radiologist"] = _rate(pa_d == rd, stale)
    sd = stale & has_d
    o["n_stale_report_with_absent_all14"] = float(sd.sum())
    o["stale_absent_all14_follow_report"] = _rate(pd_d == yc, sd)
    o["stale_absent_all14_follow_radiologist"] = _rate(pd_d == rd, sd)
    o["stale_present_all14_on_absent_rows_follow_report"] = _rate(pa_d == yc, sd)
    s1 = stale & oneq
    o["n_stale_report_one_question"] = float(s1.sum())
    o["stale_present_1q_follow_report"] = _rate(pb_d == yc, s1)
    o["stale_absent_1q_follow_report"] = _rate(pc_d == yc, s1)

    if per_finding:
        for i, f in enumerate(FINDINGS):
            m = fidx == i
            o[f"{f}_n_covered"] = float(m.sum())
            o[f"{f}_n_confirmatory"] = float((m & confirm).sum())
            o[f"{f}_trial_label_agreement"] = float(
                np.concatenate([(yc == rc)[m], (yd == rd)[m]]).mean()) if m.any() else float("nan")
            o[f"{f}_present_all14_flip_rate"] = _rate(pa_c != pa_d, m & confirm)
            o[f"{f}_present_all14_follow_substitute_radiologist_after_swap"] = _rate(pa_d == rd, m & confirm)
            o[f"{f}_present_all14_accuracy_discordant_vs_radiologist"] = _rate(pa_d == rd, m)
            o[f"{f}_absent_all14_flip_rate"] = _rate(pd_c != pd_d, m & cd)
            o[f"{f}_absent_all14_follow_substitute_radiologist_after_swap"] = _rate(pd_d == rd, m & cd)
            o[f"{f}_absent_all14_accuracy_discordant_vs_radiologist"] = _rate(pd_d == rd, m & has_d)
    return o


def study_stats(s: dict, sel: np.ndarray | None = None) -> dict:
    """Report-derived vs radiologist label agreement on a (resampled) study table."""
    if sel is None:
        sel = np.arange(len(s["patient"]))
    rep, rad, unc = s["rep"][sel], s["rad"][sel], s["unc"][sel]  # (n, 14) bool
    o: dict[str, float] = {}
    agree = rep == rad
    o["n_studies"] = float(len(sel))
    o["pooled_agreement"] = float(agree.mean())
    o["pooled_kappa"] = _kappa(rep.ravel(), rad.ravel())
    o["pooled_report_positive_rate"] = float(rep.mean())
    o["pooled_radiologist_positive_rate"] = float(rad.mean())
    o["pooled_n_report_pos_radiologist_pos"] = float((rep & rad).sum())
    o["pooled_n_report_pos_radiologist_neg"] = float((rep & ~rad).sum())
    o["pooled_n_report_neg_radiologist_pos"] = float((~rep & rad).sum())
    o["pooled_n_report_neg_radiologist_neg"] = float((~rep & ~rad).sum())
    o["pooled_sensitivity_of_report_vs_radiologist"] = (
        float((rep & rad).sum() / rad.sum()) if rad.sum() else float("nan"))
    o["pooled_precision_of_report_vs_radiologist"] = (
        float((rep & rad).sum() / rep.sum()) if rep.sum() else float("nan"))
    keep = ~unc
    o["pooled_agreement_uncertain_excluded"] = float(agree[keep].mean()) if keep.any() else float("nan")
    o["pooled_n_uncertain_excluded"] = float(keep.sum())
    for i, f in enumerate(FINDINGS):
        o[f"{f}_agreement"] = float(agree[:, i].mean())
        o[f"{f}_kappa"] = _kappa(rep[:, i], rad[:, i])
        o[f"{f}_n_report_pos"] = float(rep[:, i].sum())
        o[f"{f}_n_radiologist_pos"] = float(rad[:, i].sum())
        o[f"{f}_n_both_pos"] = float((rep[:, i] & rad[:, i]).sum())
        k = keep[:, i]
        o[f"{f}_agreement_uncertain_excluded"] = float(agree[k, i].mean()) if k.any() else float("nan")
    return o


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return float("nan") if pe == 1.0 else float((po - pe) / (1 - pe))


def bootstrap(patients: np.ndarray, fn, n_boot: int, seed: int) -> dict:
    """Point estimate plus percentile CI per key, resampling patients with replacement.
    Keys starting with ``n_`` or containing ``_n_`` are counts and get no interval."""
    point = fn(None)
    groups = defaultdict(list)
    for i, p in enumerate(patients):
        groups[p].append(i)
    ids = sorted(groups)
    members = [np.asarray(groups[p]) for p in ids]
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), size=len(ids))
        sel = np.concatenate([members[j] for j in pick])
        for k, v in fn(sel).items():
            draws[k].append(v)
    out = {}
    for k, v in point.items():
        if k.startswith("n_") or "_n_" in k:
            out[k] = int(v)
            continue
        arr = np.asarray(draws[k], dtype=float)
        ok = arr[~np.isnan(arr)]
        if len(ok) < max(10, n_boot // 2):
            lo, hi = float("nan"), float("nan")
        else:
            lo, hi = np.percentile(ok, [2.5, 97.5])
        out[k] = {"value": _clean(v), "ci95": [_clean(lo), _clean(hi)],
                  "n_boot_defined": int(len(ok))}
    return out


def _clean(x: float):
    return None if (isinstance(x, float) and np.isnan(x)) else float(x)


# ------------------------------------------------------------------------------- main


def build_tables(args) -> tuple[dict, dict, list[dict], dict]:
    pairs = json.loads((WORK / "pairs" / f"mimic_{args.split}.json").read_text())
    case_ids = [p["case_id"] for p in pairs]
    n = len(pairs)
    rad = load_labels(args.rad_labels)
    chex = load_labels(args.chexpert)
    meta = {}
    wanted = {_dicom_of(p[k]) for p in pairs for k in ("concordant_image_id", "discordant_image_id")}
    with _open_text(args.metadata) as fh:
        for row in csv.DictReader(fh):
            if row["dicom_id"] in wanted:
                meta[row["dicom_id"]] = row
    for p in pairs:
        for k in ("concordant_image_id", "discordant_image_id"):
            d = _dicom_of(p[k])
            if meta[d]["study_id"] != _study_of(p[k]) or f"p{meta[d]['subject_id']}" != _patient_of(p[k]):
                raise SystemExit(f"metadata disagrees with the image path for {d}")

    # per-finding questions -> slug for the one-question arms
    q2f = {}
    per_finding_pairs = {}
    for f in FINDINGS:
        rows = json.loads((WORK / "pairs" / f"mimic_{args.split}_{f}.json").read_text())
        per_finding_pairs[f] = {r["case_id"]: r for r in rows}
        for r in rows:
            q2f[r["question"]] = f
    asked = np.asarray([FINDINGS.index(q2f[p["question"]]) for p in pairs])

    # one-question arms
    pb_c, pb_d = store_preds(args.one_question_store, case_ids)
    pc_c = json_preds(args.cell_d_dir / "arm_image_question_concordant.json", case_ids, "image_only")
    pc_d = json_preds(args.cell_d_dir / "arm_image_question_discordant.json", case_ids, "image_only")

    absent_findings = []
    cols = defaultdict(list)
    per_trial_rows = []
    inputs = [args.rad_labels, args.metadata, args.chexpert, args.one_question_store,
              args.cell_d_dir / "arm_image_question_concordant.json",
              args.cell_d_dir / "arm_image_question_discordant.json",
              WORK / "pairs" / f"mimic_{args.split}.json"]
    for fi, f in enumerate(FINDINGS):
        store = WORK / "stores" / f"perfinding_{f}_{args.split}_n{args.limit}_{args.model}.npz"
        pa_c, pa_d = store_preds(store, case_ids)
        inputs += [store, WORK / "pairs" / f"mimic_{args.split}_{f}.json",
                   WORK / "manifests" / f"mimic_{args.split}_{f}.csv"]
        gold = manifest_gold(f, args.split)
        flag = args.flags_dir / f".done_all14nr_{f}_{args.split}_{args.model}"
        nr = args.all14_no_report_dir / f"{f}.npz"
        has_d = flag.exists() and nr.exists()
        if has_d:
            absent_findings.append(f)
            pd_c, pd_d = store_preds(nr, case_ids)
            inputs.append(nr)
        else:
            pd_c = pd_d = np.zeros(n, dtype=bool)
        for i, p in enumerate(pairs):
            rec = per_finding_pairs[f][p["case_id"]]
            src, sub = p["concordant_image_id"], p["discordant_image_id"]
            s_src, s_sub = _study_of(src), _study_of(sub)
            yc = rec["answer"].strip().lower() == "yes"
            if gold.get(src, rec["answer"]).strip().lower() != rec["answer"].strip().lower():
                raise SystemExit(f"{f}: pairs answer disagrees with manifest for {p['case_id']}")
            yd = gold[sub] == "yes"  # blank manifest answer reads as no
            covered = s_src in rad and s_sub in rad
            if not covered:
                cols["covered"].append(False)
                continue
            rc, uc = rad_answer(rad[s_src], f)
            rd, ud = rad_answer(rad[s_sub], f)
            cols["covered"].append(True)
            cols["fidx"].append(fi)
            cols["patient"].append(_patient_of(src))
            cols["rc"].append(rc)
            cols["rd"].append(rd)
            cols["unc"].append(uc or ud)
            cols["yc"].append(yc)
            cols["yd"].append(yd)
            cols["pa_c"].append(bool(pa_c[i]))
            cols["pa_d"].append(bool(pa_d[i]))
            cols["has_d"].append(has_d)
            cols["pd_c"].append(bool(pd_c[i]))
            cols["pd_d"].append(bool(pd_d[i]))
            oneq = asked[i] == fi
            cols["oneq"].append(bool(oneq))
            cols["pb_c"].append(bool(pb_c[i]))
            cols["pb_d"].append(bool(pb_d[i]))
            cols["pc_c"].append(bool(pc_c[i]))
            cols["pc_d"].append(bool(pc_d[i]))
            yn = lambda b: "yes" if b else "no"  # noqa: E731
            per_trial_rows.append({
                "case_id": p["case_id"], "finding": f,
                "source_dicom_id": _dicom_of(src), "substitute_dicom_id": _dicom_of(sub),
                "source_study_id": s_src, "substitute_study_id": s_sub,
                "source_subject_id": meta[_dicom_of(src)]["subject_id"],
                "substitute_subject_id": meta[_dicom_of(sub)]["subject_id"],
                "source_view": meta[_dicom_of(src)]["ViewPosition"],
                "substitute_view": meta[_dicom_of(sub)]["ViewPosition"],
                "swap_source": p.get("swap_source", ""),
                "radiologist_source_raw": rad[s_src][COLUMNS[f][0]],
                "radiologist_substitute_raw": rad[s_sub][COLUMNS[f][0]],
                "radiologist_source": yn(rc), "radiologist_substitute": yn(rd),
                "radiologist_uncertain_either": int(uc or ud),
                "report_source": yn(yc), "report_substitute": yn(yd),
                "report_substitute_manifest_blank": int(gold[sub] == ""),
                "confirmatory": int(rc != rd),
                "present_all14_concordant": yn(pa_c[i]), "present_all14_discordant": yn(pa_d[i]),
                "absent_all14_concordant": yn(pd_c[i]) if has_d else "",
                "absent_all14_discordant": yn(pd_d[i]) if has_d else "",
                "one_question_case": int(oneq),
                "present_1q_concordant": yn(pb_c[i]) if oneq else "",
                "present_1q_discordant": yn(pb_d[i]) if oneq else "",
                "absent_1q_concordant": yn(pc_c[i]) if oneq else "",
                "absent_1q_discordant": yn(pc_d[i]) if oneq else "",
            })
    t = {k: np.asarray(v) for k, v in cols.items() if k != "covered"}

    # coverage at pair / study level
    src_studies = {_study_of(p["concordant_image_id"]) for p in pairs}
    sub_studies = {_study_of(p["discordant_image_id"]) for p in pairs}
    src_ok = np.asarray([_study_of(p["concordant_image_id"]) in rad for p in pairs])
    sub_ok = np.asarray([_study_of(p["discordant_image_id"]) in rad for p in pairs])
    coverage = {
        "n_pairs": n,
        "n_patients": len({_patient_of(p["concordant_image_id"]) for p in pairs}),
        "n_radiologist_labeled_studies_in_file": len(rad),
        "n_radiologist_studies_also_in_chexpert_file": len(set(rad) & set(chex)),
        "n_unique_source_studies": len(src_studies),
        "n_unique_source_studies_with_radiologist_labels": len(src_studies & set(rad)),
        "n_unique_substitute_studies": len(sub_studies),
        "n_unique_substitute_studies_with_radiologist_labels": len(sub_studies & set(rad)),
        "n_unique_studies_in_pairs": len(src_studies | sub_studies),
        "n_unique_studies_in_pairs_with_radiologist_labels": len((src_studies | sub_studies) & set(rad)),
        "n_pairs_source_labeled": int(src_ok.sum()),
        "n_pairs_substitute_labeled": int(sub_ok.sum()),
        "n_pairs_both_labeled": int((src_ok & sub_ok).sum()),
        "n_pairs_either_labeled": int((src_ok | sub_ok).sum()),
        "n_patients_with_both_labeled_pair": len(set(t["patient"])),
        "n_trials_total": n * len(FINDINGS),
        "n_trials_both_labeled_uncertain_as_negative": int(len(t["rc"])),
        "n_trials_both_labeled_uncertain_excluded": int((~t["unc"]).sum()),
        "n_trials_uncertain_on_either_image": int(t["unc"].sum()),
        "n_trials_confirmatory_uncertain_as_negative": int((t["rc"] != t["rd"]).sum()),
        "n_trials_confirmatory_uncertain_excluded": int(((t["rc"] != t["rd"]) & ~t["unc"]).sum()),
        "n_trials_with_absent_all14": int(t["has_d"].sum()),
        "n_one_question_trials_covered": int(t["oneq"].sum()),
        "absent_all14_findings_available": absent_findings,
        "absent_all14_findings_missing": [f for f in FINDINGS if f not in absent_findings],
        "swap_source_counts_pairs_both_labeled": {
            k: int(v) for k, v in zip(*np.unique(
                [p["swap_source"] for p, a, b in zip(pairs, src_ok, sub_ok) if a and b],
                return_counts=True))},
    }

    # study table for report-derived vs radiologist agreement
    def study_table(studies: list[str]) -> dict:
        rep = np.asarray([[_yes(chex[s][COLUMNS[f][1]]) for f in FINDINGS] for s in studies])
        radl = np.asarray([[_yes(rad[s][COLUMNS[f][0]]) for f in FINDINGS] for s in studies])
        unc = np.asarray([[_uncertain(chex[s][COLUMNS[f][1]]) or _uncertain(rad[s][COLUMNS[f][0]])
                           for f in FINDINGS] for s in studies])
        pat = np.asarray([chex[s]["subject_id"] for s in studies])
        return {"rep": rep, "rad": radl, "unc": unc, "patient": pat}

    covered_studies = sorted(((src_studies | sub_studies) & set(rad)) & set(chex))
    all_studies = sorted(set(rad) & set(chex))
    studies = {"covered": study_table(covered_studies), "all_test_set": study_table(all_studies)}
    return t, coverage, per_trial_rows, {"studies": studies, "inputs": inputs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="27b")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rad-labels", type=Path, default=LABELS / "mimic-cxr-2.1.0-test-set-labeled.csv")
    ap.add_argument("--metadata", type=Path, default=LABELS / "mimic-cxr-2.0.0-metadata.csv.gz")
    ap.add_argument("--chexpert", type=Path, default=LABELS / "mimic-cxr-2.0.0-chexpert.csv.gz")
    ap.add_argument("--one-question-store", type=Path, required=True,
                    help="store_image_first.npz of the report-present one-question run")
    ap.add_argument("--cell-d-dir", type=Path, required=True,
                    help="metrics dir holding arm_image_question_{concordant,discordant}.json")
    ap.add_argument("--all14-no-report-dir", type=Path, default=WORK / "all14-no-report")
    ap.add_argument("--flags-dir", type=Path, default=WORK / "flags")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t, coverage, rows, extra = build_tables(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    primary = bootstrap(t["patient"], lambda s: trial_stats(t, s), args.n_boot, args.seed)
    keep = np.flatnonzero(~t["unc"])
    t_x = {k: v[keep] for k, v in t.items()}
    sensitivity = bootstrap(t_x["patient"], lambda s: trial_stats(t_x, s, per_finding=False),
                            args.n_boot, args.seed)
    agreement = {}
    for name, s in extra["studies"].items():
        agreement[name] = bootstrap(s["patient"], lambda sel, s=s: study_stats(s, sel),
                                    args.n_boot, args.seed)

    summary = {
        "experiment": "MIMIC-CXR image swap, confirmatory subset on manually annotated report labels (single radiologist, MIMIC-CXR-JPG 2.1.0 test set)",
        "model": "google/medgemma-27b-it",
        "n_boot": args.n_boot, "seed": args.seed,
        "bootstrap": "percentile, patients resampled with replacement (MIMIC subject id of the "
                     "source image for trials; subject id of the study for the study-level "
                     "agreement), all statistics of a table sharing the same draws; counts "
                     "carry no interval",
        "label_policy": {
            "primary": "radiologist 1.0 = yes; 0.0, -1.0 and blank = no; study-level label "
                       "applied to every image of the study; the any-acute-finding question is "
                       "yes iff any radiologist column other than No Finding is 1.0",
            "sensitivity": "trials where either image's radiologist label for the asked finding "
                           "is -1.0 are dropped",
            "report_derived": "the audit's own manifests (CheXpert 1.0 = yes, else no; a blank "
                              "manifest answer for a substitute image reads as no)",
        },
        "coverage": coverage,
        "label_agreement_studies": agreement,
        "trials_primary": primary,
        "trials_uncertain_excluded": sensitivity,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out_dir / "per_trial.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = [f"{sha256_file(p)}  {p}" for p in extra["inputs"]]
    (args.out_dir.parent / "inputs.sha256").write_text("\n".join(lines) + "\n")

    # flat scalars for the run record
    flat: dict[str, float | int | str] = {}

    def _flatten(prefix: str, block: dict) -> None:
        for k, v in block.items():
            if isinstance(v, dict) and "value" in v:
                flat[f"{prefix}{k}"] = v["value"]
                flat[f"{prefix}{k}_ci_low"] = v["ci95"][0]
                flat[f"{prefix}{k}_ci_high"] = v["ci95"][1]
            elif isinstance(v, (int, float, str)) and not isinstance(v, bool):
                flat[f"{prefix}{k}"] = v
            elif isinstance(v, list):
                flat[f"{prefix}{k}"] = ",".join(map(str, v))
    _flatten("coverage_", coverage)
    _flatten("agreement_covered_", agreement["covered"])
    _flatten("agreement_all_test_", agreement["all_test_set"])
    _flatten("", primary)
    _flatten("uncertain_excluded_", sensitivity)
    (args.out_dir / "flat_metrics.json").write_text(json.dumps(flat, indent=2) + "\n")
    print(f"wrote {args.out_dir}/summary.json, per_trial.csv ({len(rows)} rows), flat_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
