#!/usr/bin/env python3
"""RV5 referee-response re-analyses of saved per-trial outputs (CPU only, no model inference).

Every sub-command reads per-trial outputs that already exist under work/modalens-runs and
writes aggregate statistics only. No patient, study or image identifier is written anywhere.
Intervals are patient-clustered percentile bootstraps (2,000 draws, seed 0), the convention of
scripts/run_wave6_cpu_dca.py, unless a sub-command states another cluster unit.

Sub-commands:
  anchoring     report anchoring where the report-absent answer is correct and confident,
                plus the same question on the 400 single-finding report-error cases
  chance        yes-rate, sensitivity, specificity and balanced changed accuracy per arm
  overreaction  flip rate on label-unchanged trials next to label-changed trials
  dca           net benefit with the counterfactual LoRA on the 13-question cohort, the
                interval for the six-finding LoRA difference, and a prevalence by cost grid
  gate          hybrid gate with the threshold chosen by patient-level 2-fold cross-fit
  vqa           VQA-RAD and SLAKE: replay LoRA against the base model, image-clustered
  iuxray        IU X-Ray accuracies against rule-based report labels, report-clustered
  confidence    answer margin when report and image labels agree or disagree
  l41           centred layer-41 divergence against a between-patient reference

    python scripts/run_rv5_cpu_reanalyses.py anchoring --write-record
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK_RUNS = Path(
    os.environ.get("MODALENS_WORK_RUNS", "/orcd/pool/005/sebasmos/code/MODALENS/work/modalens-runs")
)
SCRATCH = WORK_RUNS / "rv5"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from run_second_family import assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402
from run_wave6_cpu_dca import (  # noqa: E402
    FINDINGS_6,
    FINDINGS_13,
    TAU_GRID,
    apply_hybrid_gate,
    boot_ratio,
    compute_arm_components,
    make_boot_weights,
    sha256_file,
    vickers_elkin_net_benefit,
    visual_contradiction_score,
)
from runrecord import schema_errors  # noqa: E402

N_PAIRS = 3199
REF_MIMIC = ROOT / "results/mimic-cxr/20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0/run.json"
REF_IU = ROOT / "results/iu-xray/20260919T020622Z-iuxray-report-ablation-7cf3c800-seed0/run.json"
P_FLOOR = 1e-30
HIGH_95 = math.log(19.0)  # the leading answer holds at least 95% of the yes+no mass
HIGH_99 = math.log(99.0)
ARM_LABELS = {
    "full": "report present",
    "no_report": "report absent",
    "mit2": "indication-only (trials with an indication section)",
    "mit2_fallback": "indication-only (report present where no indication section)",
    "mit3b": "describe-first",
    "lora_full": "counterfactual LoRA, report present",
    "lora_no_report": "counterfactual LoRA, report absent",
}


# ----------------------------------------------------------------------------- helpers
def _bin(ans) -> int:
    return 1 if (ans or "").strip().lower() == "yes" else 0


def _scoreable(ans) -> bool:
    return (ans or "").strip().lower() in ("yes", "no")


def _fam_margin(p_yes: float, p_no: float) -> float:
    return math.log(max(float(p_yes), P_FLOOR)) - math.log(max(float(p_no), P_FLOOR))


def clean(obj):
    """Strict RFC-8259 values: numpy scalars to Python, non-finite floats to null."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


class Stat:
    """A point estimate with its bootstrap vector, so differences stay paired."""

    def __init__(self, pt: float, b: np.ndarray, n: int | None = None, num: float | None = None):
        self.pt, self.b, self.n, self.num = float(pt), np.asarray(b, dtype=np.float64), n, num

    def __sub__(self, other: "Stat") -> "Stat":
        return Stat(self.pt - other.pt, self.b - other.b)

    def __add__(self, other: "Stat") -> "Stat":
        return Stat(self.pt + other.pt, self.b + other.b)

    def scale(self, k: float) -> "Stat":
        return Stat(self.pt * k, self.b * k)

    def ratio(self, other: "Stat") -> "Stat":
        with np.errstate(divide="ignore", invalid="ignore"):
            b = self.b / other.b
        return Stat(self.pt / other.pt if other.pt else float("nan"), b)

    def s(self) -> dict:
        valid = self.b[np.isfinite(self.b)]
        lo, hi = (np.percentile(valid, [2.5, 97.5]) if valid.size else (float("nan"), float("nan")))
        out = {"point": self.pt, "low": float(lo), "high": float(hi)}
        if self.n is not None:
            out["n"] = int(self.n)
        if self.num is not None:
            out["num"] = float(self.num)
        return out


class Boot:
    """Cluster bootstrap weights shared by every statistic of one cohort."""

    def __init__(self, clusters: np.ndarray, n_boot: int, seed: int):
        self.w, self.inv, self.n_clusters = make_boot_weights(np.asarray(clusters), n_boot, seed)

    def rate(self, num_mask: np.ndarray, den_mask: np.ndarray) -> Stat:
        pt, b, num, den = boot_ratio(self.w, self.inv, self.n_clusters, num_mask, den_mask)
        return Stat(pt, b, den, num)

    def mean(self, vals: np.ndarray, mask: np.ndarray) -> Stat:
        v = np.where(mask, vals, 0.0).astype(np.float64)
        num_c = np.bincount(self.inv, weights=v, minlength=self.n_clusters)
        den_c = np.bincount(self.inv, weights=mask.astype(np.float64), minlength=self.n_clusters)
        den = float(mask.sum())
        pt = float(v.sum() / den) if den > 0 else float("nan")
        with np.errstate(divide="ignore", invalid="ignore"):
            b = (self.w @ num_c) / (self.w @ den_c)
        return Stat(pt, b, int(den))

    def n_clusters_in(self, mask: np.ndarray) -> int:
        return int(np.unique(self.inv[mask]).size)


def mean2(a: Stat, b: Stat) -> Stat:
    return (a + b).scale(0.5)


def read_json(path: Path, inputs: list[Path]):
    inputs.append(path)
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- loaders
def load_primary(inputs: list[Path]) -> dict:
    """41,587 primary trials (13 findings x 3,199 pairs), all arms, finding-major order.

    Patients are returned as integer codes in the sort order of the stored patient key, so the
    bootstrap draws match scripts/run_wave6_cpu_dca.py; no identifier leaves this function.
    """
    n = len(FINDINGS_13) * N_PAIRS
    arm_names = ["full", "no_report", "mit2", "mit3b", "lora_full", "lora_no_report"]
    arms = {
        a: {
            "c": np.zeros(n, np.int8), "d": np.zeros(n, np.int8),
            "ok": np.zeros(n, bool), "have": np.zeros(n, bool),
            "mfam_c": np.full(n, np.nan), "mfam_d": np.full(n, np.nan),
            "mlog_c": np.full(n, np.nan), "mlog_d": np.full(n, np.nan),
        }
        for a in arm_names
    }
    patients: list[str] = []
    yc, yd = np.zeros(n, np.int8), np.zeros(n, np.int8)
    finding = np.zeros(n, np.int16)
    pair_index = np.zeros(n, np.int32)
    a14 = WORK_RUNS / "all14-instructed"
    # asked-finding label of each image: the positive set the manifest carries per image
    pairs = read_json(WORK_RUNS / "pairs/mimic_test.json", inputs)
    assert len(pairs) == N_PAIRS
    csv.field_size_limit(1 << 24)
    manifest = WORK_RUNS / "manifests/mimic_test.csv"
    inputs.append(manifest)
    with manifest.open(newline="") as fh:
        positives = {r["image_id"]: {x for x in (r.get("label") or "").split("|") if x} for r in csv.DictReader(fh)}
    yd_asked = np.zeros(n, np.int8)
    k = 0
    for fi, slug in enumerate(FINDINGS_13):
        chex_name = slug.replace("_", " ").title()
        d_fc = read_json(a14 / f"{slug}_full_concordant.json", inputs)["per_case"]
        d_fd = read_json(a14 / f"{slug}_full_discordant.json", inputs)["per_case"]
        d_ic = read_json(a14 / f"{slug}_image_only_concordant.json", inputs)["per_case"]
        d_id = read_json(a14 / f"{slug}_image_only_discordant.json", inputs)["per_case"]
        d_m2 = {r["pair_index"]: r for r in read_json(WORK_RUNS / "mitigation-gpu/mit2" / f"{slug}.json", inputs)["per_case"]}
        d_m3 = {r["pair_index"]: r for r in read_json(WORK_RUNS / "mitigation-gpu/mit3/describe_first" / f"{slug}.json", inputs)["per_case"]}
        g5 = WORK_RUNS / "wave6/g5_13q_mit6_27b/eval_13q" / slug
        d_lf = {r["pair_index"]: r for r in read_json(g5 / "full.json", inputs)["per_case"]}
        d_ln = {r["pair_index"]: r for r in read_json(g5 / "no_report.json", inputs)["per_case"]}
        assert len(d_fc) == len(d_fd) == len(d_ic) == len(d_id) == N_PAIRS
        assert len(d_m3) == len(d_lf) == len(d_ln) == N_PAIRS
        for i in range(N_PAIRS):
            r_fc, r_fd, r_ic, r_id = d_fc[i], d_fd[i], d_ic[i], d_id[i]
            assert r_fc["case_id"] == r_fd["case_id"] == r_ic["case_id"] == r_id["case_id"]
            assert r_fc["answer"] == r_ic["answer"] and r_fc["discordant_answer"] == r_ic["discordant_answer"]
            patients.append(r_fc["patient"])
            yc[k], yd[k] = _bin(r_fc["answer"]), _bin(r_fc["discordant_answer"])
            finding[k], pair_index[k] = fi, i
            assert pairs[i]["case_id"] == r_fc["case_id"], "pairs file is not aligned with the per-trial outputs"
            assert int(yc[k]) == int(chex_name in positives[pairs[i]["concordant_image_id"]]), "original-image label differs from the manifest"
            yd_asked[k] = int(chex_name in positives[pairs[i]["discordant_image_id"]])

            for arm, rc, rd, key in (("full", r_fc, r_fd, "full"), ("no_report", r_ic, r_id, "image_only")):
                A = arms[arm]
                gc, gd = rc[f"{key}_gen"], rd[f"{key}_gen"]
                A["c"][k], A["d"][k] = _bin(gc["gen_answer"]), _bin(gd["gen_answer"])
                A["ok"][k] = _scoreable(gc["gen_answer"]) and _scoreable(gd["gen_answer"])
                A["have"][k] = True
                A["mfam_c"][k] = _fam_margin(gc["p_yes_family"], gc["p_no_family"])
                A["mfam_d"][k] = _fam_margin(gd["p_yes_family"], gd["p_no_family"])
                A["mlog_c"][k] = float(rc[f"{key}_logits"]["yes"]) - float(rc[f"{key}_logits"]["no"])
                A["mlog_d"][k] = float(rd[f"{key}_logits"]["yes"]) - float(rd[f"{key}_logits"]["no"])

            r3 = d_m3[i]
            assert r3["answer"] == r_fc["answer"] and r3["discordant_answer"] == r_fc["discordant_answer"]
            A = arms["mit3b"]
            A["c"][k], A["d"][k] = _bin(r3["concordant"]["generated"]), _bin(r3["discordant"]["generated"])
            A["ok"][k] = _scoreable(r3["concordant"]["generated"]) and _scoreable(r3["discordant"]["generated"])
            A["have"][k] = True
            A["mfam_c"][k] = _fam_margin(r3["concordant"]["p_yes_family"], r3["concordant"]["p_no_family"])
            A["mfam_d"][k] = _fam_margin(r3["discordant"]["p_yes_family"], r3["discordant"]["p_no_family"])
            A["mlog_c"][k], A["mlog_d"][k] = r3["concordant"]["margin_logit"], r3["discordant"]["margin_logit"]

            if i in d_m2:
                r2 = d_m2[i]
                assert r2["answer"] == r_fc["answer"] and r2["discordant_answer"] == r_fc["discordant_answer"]
                A = arms["mit2"]
                A["c"][k], A["d"][k] = _bin(r2["concordant"]["generated"]), _bin(r2["discordant"]["generated"])
                A["ok"][k] = _scoreable(r2["concordant"]["generated"]) and _scoreable(r2["discordant"]["generated"])
                A["have"][k] = True
                A["mfam_c"][k] = r2["concordant"]["margin_family_logprob"]
                A["mfam_d"][k] = r2["discordant"]["margin_family_logprob"]
                A["mlog_c"][k], A["mlog_d"][k] = r2["concordant"]["margin_logit"], r2["discordant"]["margin_logit"]

            pseudo = pseudonymize_id(r_fc["patient"], "p")
            for arm, dd in (("lora_full", d_lf), ("lora_no_report", d_ln)):
                rl = dd[i]
                assert rl["answer"] == r_fc["answer"] and rl["discordant_answer"] == r_fc["discordant_answer"]
                assert rl["patient"] == pseudo, "LoRA trial does not align with the base trial"
                A = arms[arm]
                A["c"][k], A["d"][k] = _bin(rl["concordant"]["generated"]), _bin(rl["discordant"]["generated"])
                A["ok"][k] = _scoreable(rl["concordant"]["generated"]) and _scoreable(rl["discordant"]["generated"])
                A["have"][k] = True
                A["mfam_c"][k], A["mfam_d"][k] = rl["concordant"]["margin"], rl["discordant"]["margin"]
            k += 1
    assert k == n
    _, codes = np.unique(np.array(patients), return_inverse=True)
    fb = {key: np.where(arms["mit2"]["have"], arms["mit2"][key], arms["full"][key]) for key in ("c", "d", "mfam_c", "mfam_d", "mlog_c", "mlog_d")}
    fb["c"], fb["d"] = fb["c"].astype(np.int8), fb["d"].astype(np.int8)
    fb["ok"] = np.where(arms["mit2"]["have"], arms["mit2"]["ok"], arms["full"]["ok"])
    fb["have"] = np.ones(n, bool)
    arms["mit2_fallback"] = fb
    return {"patient": codes.astype(np.int32), "yc": yc, "yd": yd_asked, "yd_asked": yd_asked, "yd_coarse": yd,
            "finding": finding, "pair_index": pair_index, "arms": arms}


def load_heldout_6q(D: dict, inputs: list[Path]) -> dict:
    """The 3,618 six-finding trials on which the first LoRA adapters were evaluated."""
    pos = {(int(f), int(p)): j for j, (f, p) in enumerate(zip(D["finding"], D["pair_index"]))}
    idx, c27, d27, c4, d4 = [], [], [], [], []
    for slug in FINDINGS_6:
        fi = FINDINGS_13.index(slug)
        r27 = {r["pair_index"]: r for r in read_json(WORK_RUNS / "wave5/mit6_lora_27b/eval_mimic" / slug / "full.json", inputs)["per_case"]}
        r4 = {r["pair_index"]: r for r in read_json(WORK_RUNS / "wave5/mit6_lora_4b/eval_mimic" / slug / "full.json", inputs)["per_case"]}
        assert set(r27) == set(r4) and len(r27) == 603
        for pi in sorted(r27):
            j = pos[(fi, pi)]
            assert _bin(r27[pi]["answer"]) == int(D["yc"][j]) and _bin(r27[pi]["discordant_answer"]) == int(D["yd_coarse"][j])
            idx.append(j)
            c27.append(_bin(r27[pi]["concordant"]["generated"]))
            d27.append(_bin(r27[pi]["discordant"]["generated"]))
            c4.append(_bin(r4[pi]["concordant"]["generated"]))
            d4.append(_bin(r4[pi]["discordant"]["generated"]))
    idx = np.array(idx)
    arms = {a: {"c": D["arms"][a]["c"][idx], "d": D["arms"][a]["d"][idx]} for a in ("full", "no_report", "mit2_fallback", "mit3b", "lora_full")}
    arms["lora13q_subset"] = arms.pop("lora_full")
    arms["mit6_27b"] = {"c": np.array(c27, np.int8), "d": np.array(d27, np.int8)}
    arms["mit6_4b"] = {"c": np.array(c4, np.int8), "d": np.array(d4, np.int8)}
    return {
        "patient": D["patient"][idx], "yc": D["yc"][idx], "yd": D["yd_asked"][idx], "finding": D["finding"][idx],
        "yd_asked": D["yd_asked"][idx], "yd_coarse": D["yd_coarse"][idx],
        "arms": arms,
        "mvis_c": D["arms"]["no_report"]["mlog_c"][idx], "mvis_d": D["arms"]["no_report"]["mlog_d"][idx],
    }


# ----------------------------------------------------------------------------- (a) anchoring
def _anchor_rows(D: dict, B: Boot, subset: np.ndarray) -> dict:
    yc, yd = D["yc"], D["yd"]
    den = subset & (yc != yd)
    nr, fu = D["arms"]["no_report"], D["arms"]["full"]
    a_flip, a_acc = B.rate(nr["c"] != nr["d"], den), B.rate(nr["d"] == yd, den)
    p_flip, p_acc = B.rate(fu["c"] != fu["d"], den), B.rate(fu["d"] == yd, den)
    n2p, p2n = den & (yd == 1), den & (yd == 0)
    return {
        "n_changed_trials": int(den.sum()),
        "n_patients": B.n_clusters_in(den),
        "share_of_all_changed_trials": float(den.sum() / (yc != yd).sum()),
        "report_absent_flip_rate": a_flip.s(),
        "report_absent_changed_accuracy": a_acc.s(),
        "report_present_flip_rate": p_flip.s(),
        "report_present_changed_accuracy": p_acc.s(),
        "report_present_follows_report_label_on_swapped_image": B.rate(fu["d"] == yc, den).s(),
        "diff_flip_absent_minus_present": (a_flip - p_flip).s(),
        "diff_changed_accuracy_absent_minus_present": (a_acc - p_acc).s(),
        "by_direction": {
            "neg_to_pos": {
                "n": int(n2p.sum()),
                "report_absent_changed_accuracy": B.rate(nr["d"] == yd, n2p).s(),
                "report_present_changed_accuracy": B.rate(fu["d"] == yd, n2p).s(),
            },
            "pos_to_neg": {
                "n": int(p2n.sum()),
                "report_absent_changed_accuracy": B.rate(nr["d"] == yd, p2n).s(),
                "report_present_changed_accuracy": B.rate(fu["d"] == yd, p2n).s(),
            },
        },
    }


def _anchor_family(D: dict, B: Boot, am_c: np.ndarray, am_d: np.ndarray, thr_half, thr_q) -> dict:
    yc, yd = D["yc"], D["yd"]
    nr = D["arms"]["no_report"]
    correct = nr["c"] == yc
    both = correct & (nr["d"] == yd)
    every = np.ones(len(yc), bool)
    subsets = {
        "all_trials": every,
        "absent_correct_on_original": correct,
        "absent_correct_top_half_margin": correct & (am_c >= thr_half),
        "absent_correct_top_quartile_margin": correct & (am_c >= thr_q),
        "absent_correct_on_both_images": both,
        "absent_correct_on_both_images_top_half_margin_both": both & (am_c >= thr_half) & (am_d >= thr_half),
    }
    return {name: _anchor_rows(D, B, m) for name, m in subsets.items()}


def _core_anchoring(D: dict, args) -> dict:
    B = Boot(D["patient"], args.n_boot, args.seed)
    nr = D["arms"]["no_report"]
    out = {"cohort": "MedGemma-27B, MIMIC-CXR test, 13 finding questions", "n_trials": int(len(D["yc"])), "n_patients": B.n_clusters}
    variants = {}
    for name, mc, md in (("family_logprob_margin", nr["mfam_c"], nr["mfam_d"]), ("lowercase_token_logit_margin", nr["mlog_c"], nr["mlog_d"])):
        am_c, am_d = np.abs(mc), np.abs(md)
        th, tq = float(np.median(am_c)), float(np.quantile(am_c, 0.75))
        variants[name] = {
            "threshold_top_half": th, "threshold_top_quartile": tq,
            "threshold_rule": "pooled over the 41,587 original-image report-absent margins, fixed across bootstrap draws",
            "subsets": _anchor_family(D, B, am_c, am_d, th, tq),
        }
    am_c, am_d = np.abs(nr["mfam_c"]), np.abs(nr["mfam_d"])
    th = np.zeros(len(am_c))
    tq = np.zeros(len(am_c))
    for fi in range(len(FINDINGS_13)):
        m = D["finding"] == fi
        th[m], tq[m] = np.median(am_c[m]), np.quantile(am_c[m], 0.75)
    variants["family_logprob_margin_per_finding_threshold"] = {
        "threshold_rule": "median and upper quartile taken within each of the 13 questions",
        "subsets": _anchor_family(D, B, am_c, am_d, th, tq),
    }
    out["primary_margin"] = "family_logprob_margin"
    out["margin_variants"] = variants
    out["subset_notes"] = {
        "absent_correct_on_original": "report-absent generated answer on the original image equals its label",
        "top_half_margin": "and |log p(yes family) - log p(no family)| of that answer is at or above the cohort median",
        "absent_correct_on_both_images": "report-absent answer correct on the original and on the swapped image; report-absent flip and changed accuracy are 100% here by construction, the informative column is report present",
        "identity": "within any subset that requires a correct original answer, report-absent changed accuracy equals the report-absent flip rate on label-changed trials",
    }
    P = variants["family_logprob_margin"]["subsets"]
    top = {
        "top_half_absent_flip": P["absent_correct_top_half_margin"]["report_absent_flip_rate"]["point"],
        "top_half_present_flip": P["absent_correct_top_half_margin"]["report_present_flip_rate"]["point"],
        "top_half_absent_changed_acc": P["absent_correct_top_half_margin"]["report_absent_changed_accuracy"]["point"],
        "top_half_present_changed_acc": P["absent_correct_top_half_margin"]["report_present_changed_accuracy"]["point"],
        "top_half_diff_changed_acc": P["absent_correct_top_half_margin"]["diff_changed_accuracy_absent_minus_present"]["point"],
        "top_quartile_absent_changed_acc": P["absent_correct_top_quartile_margin"]["report_absent_changed_accuracy"]["point"],
        "top_quartile_present_changed_acc": P["absent_correct_top_quartile_margin"]["report_present_changed_accuracy"]["point"],
        "both_correct_present_changed_acc": P["absent_correct_on_both_images"]["report_present_changed_accuracy"]["point"],
        "n_changed_top_half": P["absent_correct_top_half_margin"]["n_changed_trials"],
    }
    return {"summary": out, "top": top}


def _synthetic_block(args, inputs: list[Path]) -> dict:
    """400 single-finding report-error cases (fixed image, one edited finding); label-independent."""
    g3 = WORK_RUNS / "wave6/g3_single_error"
    c_nr = read_json(g3 / "mg_no_report.json", inputs)["cases"]
    c_er = read_json(g3 / "mg_error_report.json", inputs)["cases"]
    c_ok = read_json(g3 / "mg_concordant_report.json", inputs)["cases"]
    assert all(a["case_id"] == b["case_id"] == c["case_id"] for a, b, c in zip(c_nr, c_er, c_ok))
    gt = np.array([_bin(c["gt_answer"]) for c in c_nr])
    p_nr = np.array([_bin(c["pred_generated"]) for c in c_nr])
    p_er = np.array([_bin(c["pred_generated"]) for c in c_er])
    p_ok = np.array([_bin(c["pred_generated"]) for c in c_ok])
    am = np.abs(np.array([float(c["margin"]) for c in c_nr]))
    etype = np.array([c["error_type"] for c in c_nr])
    _, pat = np.unique(np.array([c["patient_pseudo"] for c in c_nr]), return_inverse=True)
    Bg = Boot(pat, args.n_boot, args.seed)
    th, tq = float(np.median(am)), float(np.quantile(am, 0.75))
    correct = p_nr == gt
    follows = p_er != gt  # binary question: a wrong answer is the erroneous report's label
    strata = {
        "overall": np.ones(len(gt), bool),
        "omission_report_says_absent": etype == "false_negative_report",
        "false_positive_report_says_present": etype == "false_positive_report",
    }
    syn = {"n_cases": int(len(gt)), "n_patients": Bg.n_clusters, "threshold_top_half": th, "threshold_top_quartile": tq, "strata": {}}
    for sname, sm in strata.items():
        row = {
            "n": int(sm.sum()),
            "report_absent_accuracy": Bg.rate(correct, sm).s(),
            "correct_report_accuracy": Bg.rate(p_ok == gt, sm).s(),
            "error_followed_all_cases": Bg.rate(follows, sm).s(),
        }
        for cname, cm in (
            ("correct_without_report", correct),
            ("correct_without_report_top_half_margin", correct & (am >= th)),
            ("correct_without_report_top_quartile_margin", correct & (am >= tq)),
            ("wrong_without_report", ~correct),
        ):
            den = sm & cm
            row[f"override_rate_among_{cname}"] = Bg.rate(follows, den).s()
            row[f"n_patients_{cname}"] = Bg.n_clusters_in(den)
        syn["strata"][sname] = row
    S = syn["strata"]
    top = {
        "synthetic_override_among_correct": S["overall"]["override_rate_among_correct_without_report"]["point"],
        "synthetic_override_among_correct_top_half": S["overall"]["override_rate_among_correct_without_report_top_half_margin"]["point"],
        "synthetic_override_among_correct_omission": S["omission_report_says_absent"]["override_rate_among_correct_without_report"]["point"],
        "synthetic_override_among_correct_false_positive": S["false_positive_report_says_present"]["override_rate_among_correct_without_report"]["point"],
    }
    return {"summary": syn, "top": top}


# ----------------------------------------------------------------------------- (b) chance levels
def _bias_block(B: Boot, pred: np.ndarray, y: np.ndarray, den: np.ndarray) -> dict:
    sens, spec = B.rate(pred == 1, den & (y == 1)), B.rate(pred == 0, den & (y == 0))
    return {
        "n": int(den.sum()),
        "label_positive_share": B.rate(y == 1, den).s(),
        "yes_rate": B.rate(pred == 1, den).s(),
        "accuracy": B.rate(pred == y, den).s(),
        "sensitivity": sens.s(),
        "specificity": spec.s(),
        "balanced_accuracy": mean2(sens, spec).s(),
    }


def _core_chance(D: dict, args) -> dict:
    B = Boot(D["patient"], args.n_boot, args.seed)
    yc, yd = D["yc"], D["yd"]
    chg, unc = yc != yd, yc == yd
    n2p, p2n = chg & (yd == 1), chg & (yd == 0)
    arms_out, keep = {}, {}
    for arm in ("no_report", "full", "mit2", "mit2_fallback", "mit3b", "lora_full", "lora_no_report"):
        A = D["arms"][arm]
        have = A["have"]
        a_n2p, a_p2n = B.rate(A["d"] == 1, n2p & have), B.rate(A["d"] == 0, p2n & have)
        bal = mean2(a_n2p, a_p2n)
        raw = B.rate(A["d"] == yd, chg & have)
        keep[arm] = (bal, raw)
        arms_out[arm] = {
            "label": ARM_LABELS[arm],
            "n_trials_with_output": int(have.sum()),
            "n_not_parsed_as_yes_or_no": int((have & ~A["ok"]).sum()),
            "changed_trials": {
                "original_image": _bias_block(B, A["c"], yc, chg & have),
                "swapped_image": _bias_block(B, A["d"], yd, chg & have),
                "changed_accuracy": raw.s(),
                "accuracy_on_neg_to_pos": a_n2p.s(),
                "accuracy_on_pos_to_neg": a_p2n.s(),
                "balanced_changed_accuracy": bal.s(),
                "balanced_changed_accuracy_minus_half": Stat(bal.pt - 0.5, bal.b - 0.5).s(),
            },
            "unchanged_trials": {
                "original_image": _bias_block(B, A["c"], yc, unc & have),
                "swapped_image": _bias_block(B, A["d"], yd, unc & have),
            },
            "all_trials_original_image": _bias_block(B, A["c"], yc, have),
        }
    share_n2p = B.rate(n2p, chg)
    every = np.ones(len(yc), bool)
    cells = {}
    for arm in ("no_report", "full"):
        A = D["arms"][arm]
        cells[arm] = {
            f"original_{o}_swapped_{w}": {
                "n": int(((yc == a) & (yd == b)).sum()),
                "yes_rate_original_image": B.rate(A["c"] == 1, (yc == a) & (yd == b)).s(),
                "yes_rate_swapped_image": B.rate(A["d"] == 1, (yc == a) & (yd == b)).s(),
            }
            for o, a in (("pos", 1), ("neg", 0)) for w, b in (("pos", 1), ("neg", 0))
        }
    out = {
        "cohort": "MedGemma-27B, MIMIC-CXR test, 13 finding questions",
        "n_trials": int(len(yc)), "n_patients": B.n_clusters,
        "n_changed": int(chg.sum()), "n_unchanged": int(unc.sum()),
        "n_neg_to_pos": int(n2p.sum()), "n_pos_to_neg": int(p2n.sum()),
        "label_positive_share_original_image": B.rate(yc == 1, every).s(),
        "label_positive_share_swapped_image": B.rate(yd == 1, every).s(),
        "yes_rate_by_label_of_each_image": cells,
        "chance_levels": {
            "balanced_changed_accuracy": 0.5,
            "changed_accuracy_always_yes": share_n2p.s(),
            "changed_accuracy_always_no": Stat(1 - share_n2p.pt, 1 - share_n2p.b).s(),
            "changed_accuracy_repeat_the_report_label": 0.0,
            "note": "raw changed accuracy pools the two change directions in the ratio above, so a constant answer scores the larger share; the balanced version averages the two directions and has chance 0.5",
        },
        "arms": arms_out,
        "paired_differences": {
            "balanced_changed_accuracy_absent_minus_present": (keep["no_report"][0] - keep["full"][0]).s(),
            "changed_accuracy_absent_minus_present": (keep["no_report"][1] - keep["full"][1]).s(),
            "balanced_changed_accuracy_lora_minus_present": (keep["lora_full"][0] - keep["full"][0]).s(),
            "balanced_changed_accuracy_describe_first_minus_present": (keep["mit3b"][0] - keep["full"][0]).s(),
            "balanced_changed_accuracy_indication_fallback_minus_present": (keep["mit2_fallback"][0] - keep["full"][0]).s(),
        },
        "terms": {
            "original_image": "the image the report was written for (the repo calls this arm concordant)",
            "swapped_image": "the substituted image; on changed trials its label differs from the report's",
            "all_trials_original_image.balanced_accuracy": "the quantity the manuscript calls unchanged or concordant balanced accuracy",
        },
    }
    top = {}
    for arm in ("no_report", "full", "mit3b", "lora_full"):
        c = arms_out[arm]["changed_trials"]
        top[f"{arm}_changed_acc"] = c["changed_accuracy"]["point"]
        top[f"{arm}_balanced_changed_acc"] = c["balanced_changed_accuracy"]["point"]
        top[f"{arm}_yes_rate_swapped_changed"] = c["swapped_image"]["yes_rate"]["point"]
    top["always_yes_changed_acc"] = share_n2p.pt
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (c) over-reaction
def _core_overreaction(D: dict, args) -> dict:
    B = Boot(D["patient"], args.n_boot, args.seed)
    yc, yd = D["yc"], D["yd"]
    chg, unc = yc != yd, yc == yd
    arms_out, keep = {}, {}
    for arm in ("no_report", "full", "mit2", "mit2_fallback", "mit3b", "lora_full", "lora_no_report"):
        A = D["arms"][arm]
        have = A["have"]
        flip = A["c"] != A["d"]
        f_unc, f_chg, f_all = B.rate(flip, unc & have), B.rate(flip, chg & have), B.rate(flip, have)
        keep[arm] = (f_unc, f_chg)
        arms_out[arm] = {
            "label": ARM_LABELS[arm],
            "n_unchanged": int((unc & have).sum()), "n_changed": int((chg & have).sum()),
            "flip_rate_all": f_all.s(),
            "flip_rate_label_unchanged": f_unc.s(),
            "flip_rate_label_changed": f_chg.s(),
            "changed_minus_unchanged": (f_chg - f_unc).s(),
            "changed_over_unchanged_ratio": f_chg.ratio(f_unc).s(),
            "unchanged_both_answers_correct": B.rate((A["c"] == yc) & (A["d"] == yd), unc & have).s(),
        }
    for arm in arms_out:
        if arm != "full":
            arms_out[arm]["unchanged_flip_minus_report_present"] = (keep[arm][0] - keep["full"][0]).s()
            arms_out[arm]["changed_flip_minus_report_present"] = (keep[arm][1] - keep["full"][1]).s()
    out = {
        "cohort": "MedGemma-27B, MIMIC-CXR test, 13 finding questions",
        "n_trials": int(len(yc)), "n_patients": B.n_clusters,
        "n_changed": int(chg.sum()), "n_unchanged": int(unc.sum()),
        "definition": "a flip is a different generated answer for the original and the swapped image; on label-unchanged trials both images carry the same label for the asked finding, so every flip there makes exactly one of the two answers wrong",
        "arms": arms_out,
    }
    top = {}
    for arm in ("no_report", "full", "mit2_fallback", "mit3b", "lora_full"):
        top[f"{arm}_flip_unchanged"] = arms_out[arm]["flip_rate_label_unchanged"]["point"]
        top[f"{arm}_flip_changed"] = arms_out[arm]["flip_rate_label_changed"]["point"]
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (e) decision curve
GRID_P = [0.05, 0.10, 0.15, 0.20, 0.30]
GRID_RATIO = [2, 5, 10]


def _nb(raw: dict, p: float, pt: float) -> Stat:
    return Stat(
        float(vickers_elkin_net_benefit(raw["tp_c_pt"], raw["fp_c_pt"], raw["tp_chg_pt"], raw["fp_chg_pt"], p, pt)),
        vickers_elkin_net_benefit(raw["tp_c_b"], raw["fp_c_b"], raw["tp_chg_b"], raw["fp_chg_b"], p, pt),
    )


def _dca_block(patient, yc, yd, arms: dict, n_boot: int, seed: int) -> dict:
    w, inv, n_pat = make_boot_weights(patient, n_boot, seed)
    comp = {a: compute_arm_components(v["c"], v["d"], yc, yd, w, inv, n_pat) for a, v in arms.items()}
    ref = _nb(comp["full"]["raw"], 0.15, 1 / 6)
    head, grid = {}, {}
    for a in arms:
        nb = _nb(comp[a]["raw"], 0.15, 1 / 6)
        head[a] = {
            "net_benefit": nb.s(),
            "delta_vs_report_present": (nb - ref).s(),
            "concordant_balanced_accuracy": comp[a]["summary"]["conc_bal_acc"],
            "changed_accuracy": comp[a]["summary"]["chg_disc_acc"],
        }
        cells = {}
        for p in GRID_P:
            for r in GRID_RATIO:
                pt = 1.0 / (1.0 + r)
                d = (_nb(comp[a]["raw"], p, pt) - _nb(comp["full"]["raw"], p, pt)).s()
                sign = "+" if d["low"] > 0 else ("-" if d["high"] < 0 else "0")
                cells[f"p{p:.2f}_ratio{r}"] = {"delta": d, "sign": sign, "point_sign": "+" if d["point"] > 0 else ("-" if d["point"] < 0 else "0")}
        grid[a] = cells
    return {
        "n_trials": int(len(yc)), "n_patients": int(n_pat), "n_changed": int((yc != yd).sum()),
        "at_prevalence_0.15_threshold_1_6": head,
        "sensitivity_grid_delta_vs_report_present": grid,
    }


def _core_dca(D: dict, H: dict, args) -> dict:
    arms13 = {a: D["arms"][a] for a in ("full", "no_report", "mit2_fallback", "mit3b", "lora_full", "lora_no_report")}
    b13 = _dca_block(D["patient"], D["yc"], D["yd"], arms13, args.n_boot, args.seed)
    arms6 = {a: H["arms"][a] for a in ("full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b", "lora13q_subset")}
    b6 = _dca_block(H["patient"], H["yc"], H["yd"], arms6, args.n_boot, args.seed)
    out = {
        "net_benefit": "Vickers-Elkin net benefit as defined in scripts/run_wave6_cpu_dca.py: the original-image stratum and the label-changed swapped-image stratum are mixed at the stated prevalence of change",
        "grid_sign_rule": "+ or - when the 95% paired interval excludes zero, 0 otherwise; point_sign is the sign of the point estimate",
        "grid_prevalences": GRID_P, "grid_miss_to_false_alarm_ratios": GRID_RATIO,
        "threshold_from_ratio": "p_t = 1 / (1 + ratio), so ratio 5 is the 1/6 threshold",
        "primary_13q": b13,
        "heldout_6q": b6,
        "arm_notes": {
            "lora_full": "counterfactual LoRA (MedGemma-27B) with the report, 13-question run",
            "mit6_27b": "the same adapter in the earlier six-finding 603-pair evaluation the manuscript quotes",
            "lora13q_subset": "the 13-question LoRA run restricted to the same 3,618 six-finding trials",
        },
    }
    h13, h6 = b13["at_prevalence_0.15_threshold_1_6"], b6["at_prevalence_0.15_threshold_1_6"]
    top = {f"p13_{a}_nb": h13[a]["net_benefit"]["point"] for a in h13}
    top.update({f"p13_{a}_delta": h13[a]["delta_vs_report_present"]["point"] for a in h13 if a != "full"})
    top.update({
        "h6_full_nb": h6["full"]["net_benefit"]["point"],
        "h6_mit6_27b_nb": h6["mit6_27b"]["net_benefit"]["point"],
        "h6_mit6_27b_delta": h6["mit6_27b"]["delta_vs_report_present"]["point"],
        "h6_mit6_27b_delta_low": h6["mit6_27b"]["delta_vs_report_present"]["low"],
        "h6_mit6_27b_delta_high": h6["mit6_27b"]["delta_vs_report_present"]["high"],
        "h6_n_patients": b6["n_patients"],
    })
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (f) hybrid gate
def _patient_sums(pc, pd, yc, yd, inv, n_pat) -> np.ndarray:
    chg = yc != yd
    cols = [(pc == 1) & (yc == 1), (pc == 1) & (yc == 0), np.ones(len(yc), bool),
            (pd == 1) & (yd == 1) & chg, (pd == 1) & (yd == 0) & chg, chg]
    return np.stack([np.bincount(inv, weights=c.astype(np.float64), minlength=n_pat) for c in cols], axis=-1)


def _nb_sums(S: np.ndarray, p: float = 0.15, pt: float = 1 / 6) -> np.ndarray:
    odds = pt / (1 - pt)
    with np.errstate(divide="ignore", invalid="ignore"):
        conc = (S[..., 0] - odds * S[..., 1]) / S[..., 2]
        chg = (S[..., 3] - odds * S[..., 4]) / S[..., 5]
    return (1 - p) * conc + p * chg


def _crossfit_point(P: np.ndarray, F: np.ndarray, FB: np.ndarray, fold: np.ndarray) -> dict:
    hyb, full, fb, taus = [], [], [], []
    for k in (0, 1):
        tr, te = fold != k, fold == k
        t = int(np.argmax(_nb_sums(P[:, tr].sum(axis=1))))
        taus.append(t)
        hyb.append(float(_nb_sums(P[t, te].sum(axis=0))))
        full.append(float(_nb_sums(F[te].sum(axis=0))))
        fb.append(float(_nb_sums(FB[te].sum(axis=0))))
    return {"hybrid": float(np.mean(hyb)), "full": float(np.mean(full)), "fallback": float(np.mean(fb)), "tau_idx": taus}


def _gate_block(patient, yc, yd, full, fallback, mvis_c, mvis_d, n_boot: int, seed: int, n_splits: int) -> dict:
    uniq, inv = np.unique(patient, return_inverse=True)
    n_pat = len(uniq)
    finite = [(t, lab) for t, lab in TAU_GRID if not math.isinf(t)]
    contra_c = visual_contradiction_score(full["c"], mvis_c)
    contra_d = visual_contradiction_score(full["d"], mvis_d)
    P = []
    for tau, _ in finite:
        hc, _ = apply_hybrid_gate(full["c"], fallback["c"], contra_c, tau)
        hd, _ = apply_hybrid_gate(full["d"], fallback["d"], contra_d, tau)
        P.append(_patient_sums(hc, hd, yc, yd, inv, n_pat))
    P = np.stack(P)  # tau x patient x 6
    F = _patient_sums(full["c"], full["d"], yc, yd, inv, n_pat)
    FB = _patient_sums(fallback["c"], fallback["d"], yc, yd, inv, n_pat)

    # the existing record's procedure: threshold picked on the evaluation data itself
    nb_all = _nb_sums(P.sum(axis=1))
    t_in = int(np.argmax(nb_all))
    w, _, _ = make_boot_weights(patient, n_boot, seed)
    b_in = _nb_sums(np.einsum("bp,pk->bk", w, P[t_in])) - _nb_sums(w @ F)
    in_sample = {
        "tau": finite[t_in][1],
        "net_benefit": float(nb_all[t_in]),
        "report_present_net_benefit": float(_nb_sums(F.sum(axis=0))),
        "delta_vs_report_present": Stat(float(nb_all[t_in] - _nb_sums(F.sum(axis=0))), b_in).s(),
        "note": "interval treats the selected threshold as fixed, so it is optimistic",
    }

    def split(s: int) -> np.ndarray:
        perm = np.random.default_rng(s).permutation(n_pat)
        fold = np.zeros(n_pat, np.int8)
        fold[perm[: n_pat // 2]] = 1
        return fold

    fold = split(seed)
    pt = _crossfit_point(P, F, FB, fold)
    # bootstrap inside each fold; the threshold is selected again in every draw
    rng = np.random.default_rng(seed)
    G, GF, GB = {}, {}, {}
    for k in (0, 1):
        ids = np.flatnonzero(fold == k)
        wk = np.empty((n_boot, ids.size))
        for b in range(n_boot):
            wk[b] = np.bincount(rng.integers(0, ids.size, size=ids.size), minlength=ids.size)
        G[k] = _nb_sums(np.einsum("bp,tpk->tbk", wk, P[:, ids]))  # tau x boot
        GF[k] = _nb_sums(wk @ F[ids])
        GB[k] = _nb_sums(wk @ FB[ids])
    cols = np.arange(n_boot)
    hyb_b = 0.5 * (G[0][np.argmax(G[1], axis=0), cols] + G[1][np.argmax(G[0], axis=0), cols])
    full_b = 0.5 * (GF[0] + GF[1])
    fb_b = 0.5 * (GB[0] + GB[1])
    crossfit = {
        "fold_sizes_patients": [int((fold == 0).sum()), int((fold == 1).sum())],
        "tau_selected_for_fold": [finite[t][1] for t in pt["tau_idx"]],
        "hybrid_net_benefit": Stat(pt["hybrid"], hyb_b).s(),
        "report_present_net_benefit": Stat(pt["full"], full_b).s(),
        "fallback_arm_net_benefit": Stat(pt["fallback"], fb_b).s(),
        "delta_hybrid_minus_report_present": Stat(pt["hybrid"] - pt["full"], hyb_b - full_b).s(),
        "delta_hybrid_minus_fallback_arm": Stat(pt["hybrid"] - pt["fallback"], hyb_b - fb_b).s(),
        "note": "each half's threshold is chosen on the other half; the two held-out net benefits are averaged; the bootstrap resamples patients within each half and repeats the selection",
    }
    reps = [_crossfit_point(P, F, FB, split(s)) for s in range(n_splits)]
    d = np.array([r["hybrid"] - r["full"] for r in reps])
    tau_counts: dict[str, int] = {}
    for r in reps:
        for t in r["tau_idx"]:
            tau_counts[finite[t][1]] = tau_counts.get(finite[t][1], 0) + 1
    repeated = {
        "n_splits": n_splits,
        "delta_hybrid_minus_report_present_mean": float(d.mean()),
        "delta_min": float(d.min()), "delta_max": float(d.max()),
        "delta_pct_2.5": float(np.percentile(d, 2.5)), "delta_pct_97.5": float(np.percentile(d, 97.5)),
        "share_of_splits_with_positive_delta": float((d > 0).mean()),
        "hybrid_net_benefit_mean": float(np.mean([r["hybrid"] for r in reps])),
        "tau_selection_counts": tau_counts,
        "note": "point estimates over repeated random patient splits (seeds 0 to n_splits-1); spread across splits, not a confidence interval",
    }
    return {"n_trials": int(len(yc)), "n_patients": int(n_pat), "in_sample_selection": in_sample, "two_fold_crossfit": crossfit, "repeated_splits": repeated}


def _core_gate(D: dict, H: dict, args) -> dict:
    nr = D["arms"]["no_report"]
    blocks13 = {
        f"report_present_to_{t}": _gate_block(D["patient"], D["yc"], D["yd"], D["arms"]["full"], D["arms"][t], nr["mlog_c"], nr["mlog_d"], args.n_boot, args.seed, args.n_splits)
        for t in ("mit3b", "no_report", "lora_full")
    }
    blocks6 = {
        f"report_present_to_{t}": _gate_block(H["patient"], H["yc"], H["yd"], H["arms"]["full"], H["arms"][t], H["mvis_c"], H["mvis_d"], args.n_boot, args.seed, args.n_splits)
        for t in ("mit6_27b", "mit3b")
    }
    out = {
        "validation_split_outputs": "not available: no report-present, report-absent or fallback-arm per-trial outputs exist for the validation split under work/modalens-runs, so the threshold cannot be chosen on validation data",
        "method": "patient-level 2-fold cross-fit on the test patients, labelled as such; gate score, threshold grid and net benefit (prevalence 0.15, threshold 1/6) are those of scripts/run_wave6_cpu_dca.py",
        "gate": "defer from the report-present answer to the fallback arm when the report-absent lowercase-token logit margin contradicts the report-present answer by more than tau",
        "primary_13q": blocks13,
        "heldout_6q": blocks6,
    }
    top = {}
    for cname, blocks in (("p13", blocks13), ("h6", blocks6)):
        for k, v in blocks.items():
            tag = f"{cname}_{k.replace('report_present_to_', 'to_')}"
            cf = v["two_fold_crossfit"]
            top[f"{tag}_crossfit_nb"] = cf["hybrid_net_benefit"]["point"]
            top[f"{tag}_crossfit_delta"] = cf["delta_hybrid_minus_report_present"]["point"]
            top[f"{tag}_crossfit_delta_low"] = cf["delta_hybrid_minus_report_present"]["low"]
            top[f"{tag}_crossfit_delta_high"] = cf["delta_hybrid_minus_report_present"]["high"]
            top[f"{tag}_in_sample_nb"] = v["in_sample_selection"]["net_benefit"]
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (i) confidence
def _core_confidence(D: dict, args) -> dict:
    B = Boot(D["patient"], args.n_boot, args.seed)
    yc, yd = D["yc"], D["yd"]
    chg, unc = yc != yd, yc == yd
    every = np.ones(len(yc), bool)
    arms_out, top = {}, {}
    for arm in ("full", "no_report", "lora_full", "lora_no_report"):
        A = D["arms"][arm]
        am_c, am_d = np.abs(A["mfam_c"]), np.abs(A["mfam_d"])

        def cell(am, mask):
            return {
                "n": int(mask.sum()),
                "mean_abs_margin": B.mean(am, mask).s(),
                "median_abs_margin": float(np.median(am[mask])) if mask.any() else None,
                "share_margin_ge_log19": B.rate(am >= HIGH_95, mask).s(),
                "share_margin_ge_log99": B.rate(am >= HIGH_99, mask).s(),
            }

        follows_report, follows_image = chg & (A["d"] == yc), chg & (A["d"] == yd)
        arms_out[arm] = {
            "label": ARM_LABELS[arm],
            "agree_original_image_all_trials": cell(am_c, every),
            "agree_swapped_image_label_unchanged": cell(am_d, unc),
            "disagree_swapped_image_label_changed": cell(am_d, chg),
            "disagree_minus_agree_swapped_mean_abs_margin": (B.mean(am_d, chg) - B.mean(am_d, unc)).s(),
            "disagree_minus_agree_swapped_share_ge_log19": (B.rate(am_d >= HIGH_95, chg) - B.rate(am_d >= HIGH_95, unc)).s(),
            "disagree_answer_follows_report_label": cell(am_d, follows_report),
            "disagree_answer_follows_image_label": cell(am_d, follows_image),
            "disagree_share_wrong_and_ge_log19": B.rate(follows_report & (am_d >= HIGH_95), chg).s(),
        }
        top[f"{arm}_mean_abs_margin_agree"] = arms_out[arm]["agree_swapped_image_label_unchanged"]["mean_abs_margin"]["point"]
        top[f"{arm}_mean_abs_margin_disagree"] = arms_out[arm]["disagree_swapped_image_label_changed"]["mean_abs_margin"]["point"]
        top[f"{arm}_share_high_agree"] = arms_out[arm]["agree_swapped_image_label_unchanged"]["share_margin_ge_log19"]["point"]
        top[f"{arm}_share_high_disagree"] = arms_out[arm]["disagree_swapped_image_label_changed"]["share_margin_ge_log19"]["point"]
    out = {
        "cohort": "MedGemma-27B, MIMIC-CXR test, 13 finding questions",
        "n_trials": int(len(yc)), "n_patients": B.n_clusters,
        "margin": "|log p(yes family) - log p(no family)| at the first generated position; for the LoRA arms the stored log-probability margin",
        "high_margin": "at least log(19), that is the leading answer holds 95% or more of the yes plus no mass; log(99) is also given",
        "agree_disagree": "the report was written for the original image, so report and image labels agree on the original image and on swapped images whose label is unchanged, and disagree on swapped images whose label changed; in the report-absent arms the same split is shown as the no-report reference",
        "arms": arms_out,
    }
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (d) VQA retention
def _cluster_mean(vals: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> dict:
    """Same draw convention as scripts/wave6_gpu_common.boot_cluster_mean."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = int(uniq.size)
    c_sum = np.bincount(inv, weights=vals, minlength=n_c)
    c_cnt = np.bincount(inv, minlength=n_c).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, n_c, size=(n_boot, n_c))
    bs = c_sum[idx].sum(axis=1) / np.maximum(c_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"point": float(vals.mean()), "low": float(lo), "high": float(hi), "n": int(vals.size), "n_clusters": n_c}


def run_vqa(args, inputs: list[Path]) -> dict:
    ds_file = {"vqa-rad": "vqarad", "slake": "slake"}[args.dataset]
    out = {"dataset": args.dataset, "cluster_unit": "image", "models": {}}
    top = {}
    for size in ("27b", "4b"):
        g1 = WORK_RUNS / f"wave6/g1_antiforgetting_{size}"
        base = {r["qid"]: r for r in read_json(g1 / f"{ds_file}_base.json", inputs)["items"]}
        zero = {r["qid"]: r for r in read_json(g1 / f"{ds_file}_mit6.json", inputs)["items"]}
        rep = {r["qid"]: r for r in read_json(WORK_RUNS / f"wave7/g11_mg{size}/eval/{ds_file}_replay.json", inputs)["items"]}
        qids = [q for q in base if q in zero and q in rep]
        assert len(qids) == len(base) == len(zero) == len(rep)
        assert all(base[q]["image_id"] == rep[q]["image_id"] and base[q]["answer_type"] == rep[q]["answer_type"] for q in qids)
        block = {"n_items": len(qids), "n_images": len({base[q]["image_id"] for q in qids})}
        for metric, key, closed in (("closed_accuracy", "closed_acc", True), ("open_token_f1", "token_f1", False), ("open_token_recall", "token_recall", False)):
            sel = [q for q in qids if (base[q]["answer_type"] == "CLOSED") == closed]
            cl = np.array([base[q]["image_id"] for q in sel])
            vb = np.array([float(base[q][key]) for q in sel])
            vz = np.array([float(zero[q][key]) for q in sel])
            vr = np.array([float(rep[q][key]) for q in sel])
            block[metric] = {
                "base": _cluster_mean(vb, cl, args.n_boot, args.seed),
                "lora_zero_replay": _cluster_mean(vz, cl, args.n_boot, args.seed),
                "lora_replay_20pct": _cluster_mean(vr, cl, args.n_boot, args.seed),
                "replay_minus_base": _cluster_mean(vr - vb, cl, args.n_boot, args.seed),
                "zero_replay_minus_base": _cluster_mean(vz - vb, cl, args.n_boot, args.seed),
                "replay_minus_zero_replay": _cluster_mean(vr - vz, cl, args.n_boot, args.seed),
            }
            top[f"mg{size}_{metric}_base"] = block[metric]["base"]["point"]
            top[f"mg{size}_{metric}_replay"] = block[metric]["lora_replay_20pct"]["point"]
            top[f"mg{size}_{metric}_replay_minus_base"] = block[metric]["replay_minus_base"]["point"]
            top[f"mg{size}_{metric}_replay_minus_base_low"] = block[metric]["replay_minus_base"]["low"]
            top[f"mg{size}_{metric}_replay_minus_base_high"] = block[metric]["replay_minus_base"]["high"]
        out["models"][f"medgemma-{size}"] = block
    out["note"] = "the replay adapter was trained on 250 training items of this dataset (image-disjoint from the test items), so a gain over the base model on this dataset is partly in-distribution training, not retention"
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (g) IU X-Ray
def _load_iu_arm(kind: str, path: Path, inputs: list[Path], n: int, index_of: dict) -> dict | None:
    """Return generated answers aligned to pair order, or None when the files are missing."""
    c, d, have = np.zeros(n, np.int8), np.zeros(n, np.int8), np.zeros(n, bool)
    if kind == "ablation":
        arm = path.name
        fc, fd = path.parent / f"{arm}_concordant.json", path.parent / f"{arm}_discordant.json"
        if not (fc.is_file() and fd.is_file()):
            return None
        rc, rd = read_json(fc, inputs)["per_case"], read_json(fd, inputs)["per_case"]
        assert len(rc) == len(rd) == n
        ids = [r["case_id"] for r in rc]
        for i in range(n):
            assert rc[i]["case_id"] == rd[i]["case_id"]
            c[i], d[i], have[i] = _bin(rc[i][f"{arm}_gen"]["gen_answer"]), _bin(rd[i][f"{arm}_gen"]["gen_answer"]), True
        return {"c": c, "d": d, "have": have, "case_ids": ids}
    if not path.is_file():
        return None
    rows = read_json(path, inputs)["per_case"]
    ids: list = [None] * n
    for r in rows:
        i = int(r["pair_index"]) if "pair_index" in r else index_of[r["case_id"]]
        c[i], d[i], have[i] = _bin(r["concordant"]["generated"]), _bin(r["discordant"]["generated"]), True
        ids[i] = r["case_id"]
    return {"c": c, "d": d, "have": have, "case_ids": ids}


def run_iuxray(args, inputs: list[Path]) -> dict:
    from run_wave3_p41_chexpert_labeler import FINDINGS_13 as LAB_NAMES
    from run_wave3_p41_chexpert_labeler import label_report

    pairs = read_json(WORK_RUNS / "iu-xray/pairs/iuxray.json", inputs)
    n = len(pairs)
    slug_to_name = {name.lower().replace(" ", "_"): name for name in LAB_NAMES}
    by_image = {}
    for p in pairs:
        by_image.setdefault(p["concordant_image_id"], p["report"])
    cache: dict[str, dict] = {}

    def lab(text: str) -> dict:
        if text not in cache:
            cache[text] = label_report(text)
        return cache[text]

    lc, ld, uid, slug_arr = np.zeros(n, np.int8), np.zeros(n, np.int8), [], []
    for i, p in enumerate(pairs):
        u, slug = p["case_id"].split("__")
        name = slug_to_name[slug]
        lc[i] = lab(p["report"])[name]
        ld[i] = lab(by_image[p["discordant_image_id"]])[name]
        uid.append(u)
        slug_arr.append(slug)
    _, clusters = np.unique(np.array(uid), return_inverse=True)
    B = Boot(clusters, args.n_boot, args.seed)
    case_ids = [p["case_id"] for p in pairs]

    W = WORK_RUNS
    arm_specs = [
        ("full", "report present, MedGemma-27B", "ablation", W / "iuxray-ablation/full"),
        ("no_report", "report absent, MedGemma-27B", "ablation", W / "iuxray-ablation/image_only"),
        ("mit2", "indication-only, MedGemma-27B (reports with an indication)", "pc", W / "wave3/iuxray/mit2_indication.json"),
        ("mit3b", "describe-first, MedGemma-27B", "pc", W / "wave3/iuxray/mit3_describe_first.json"),
        ("lora27b_full", "counterfactual LoRA 27B, report present", "pc", W / "wave5/mit6_lora_27b/eval_iuxray/full.json"),
        ("lora27b_no_report", "counterfactual LoRA 27B, report absent", "pc", W / "wave5/mit6_lora_27b/eval_iuxray/no_report.json"),
        ("replay27b_full", "LoRA with 20% VQA replay 27B, report present", "pc", W / "wave7/g11_mg27b/eval/iuxray/full.json"),
        ("replay27b_no_report", "LoRA with 20% VQA replay 27B, report absent", "pc", W / "wave7/g11_mg27b/eval/iuxray/no_report.json"),
        ("lora4b_full", "counterfactual LoRA 4B, report present", "pc", W / "wave5/mit6_lora_4b/eval_iuxray/full.json"),
        ("lora4b_no_report", "counterfactual LoRA 4B, report absent", "pc", W / "wave5/mit6_lora_4b/eval_iuxray/no_report.json"),
        ("replay4b_full", "LoRA with 20% VQA replay 4B, report present", "pc", W / "wave7/g11_mg4b/eval/iuxray/full.json"),
        ("replay4b_no_report", "LoRA with 20% VQA replay 4B, report absent", "pc", W / "wave7/g11_mg4b/eval/iuxray/no_report.json"),
        ("qwen9b_base_full", "Qwen3.5-9B base, report present", "pc", W / "wave6/g7_qwen9b_mit6/eval_base_iuxray/full.json"),
        ("qwen9b_base_no_report", "Qwen3.5-9B base, report absent", "pc", W / "wave6/g7_qwen9b_mit6/eval_base_iuxray/no_report.json"),
        ("qwen9b_lora_full", "Qwen3.5-9B LoRA, report present", "pc", W / "wave6/g7_qwen9b_mit6/eval_mit6_iuxray/full.json"),
        ("qwen9b_lora_no_report", "Qwen3.5-9B LoRA, report absent", "pc", W / "wave6/g7_qwen9b_mit6/eval_mit6_iuxray/no_report.json"),
    ]
    for sd in ("seed1", "seed2"):
        for arm, lab_txt in (("full", "report present"), ("no_report", "report absent")):
            arm_specs.append((f"lora4b_{sd}_{arm}", f"counterfactual LoRA 4B {sd}, {lab_txt}", "pc", W / f"wave6/g2_mit6_ablations_4b/{sd}/eval_iuxray/{arm}.json"))
    index_of = {cid: i for i, cid in enumerate(case_ids)}
    arms, missing = {}, []
    for name, label, kind, path in arm_specs:
        A = _load_iu_arm(kind, path, inputs, n, index_of)
        if A is None:
            missing.append(name)
            continue
        assert all(a is None or a == b for a, b in zip(A["case_ids"], case_ids)), f"{name} is not aligned with the pairs file"
        A["label"] = label
        arms[name] = A

    def score(rule: str) -> dict:
        if rule == "uncertain_excluded":
            valid = (lc >= 0) & (ld >= 0)
            yc, yd = np.where(lc == 1, 1, 0), np.where(ld == 1, 1, 0)
        else:
            valid = np.ones(n, bool)
            yc, yd = (lc == 1).astype(int), (ld == 1).astype(int)
        chg, unc = valid & (yc != yd), valid & (yc == yd)
        n2p, p2n = chg & (yd == 1), chg & (yd == 0)
        res = {
            "n_trials_scored": int(valid.sum()), "n_changed": int(chg.sum()), "n_unchanged": int(unc.sum()),
            "n_neg_to_pos": int(n2p.sum()), "n_pos_to_neg": int(p2n.sum()),
            "label_positive_share_original": float(yc[valid].mean()),
            "arms": {},
        }
        keep = {}
        for name, A in arms.items():
            h = A["have"]
            a1, a0 = B.rate(A["d"] == 1, n2p & h), B.rate(A["d"] == 0, p2n & h)
            so, po = B.rate(A["c"] == 1, valid & h & (yc == 1)), B.rate(A["c"] == 0, valid & h & (yc == 0))
            su, pu = B.rate(A["d"] == 1, unc & h & (yd == 1)), B.rate(A["d"] == 0, unc & h & (yd == 0))
            chg_acc, bal_chg, bal_orig = B.rate(A["d"] == yd, chg & h), mean2(a1, a0), mean2(so, po)
            keep[name] = (chg_acc, bal_chg, bal_orig)
            res["arms"][name] = {
                "label": A["label"],
                "n_trials_with_output": int((valid & h).sum()),
                "n_changed_with_output": int((chg & h).sum()),
                "flip_rate_all": B.rate(A["c"] != A["d"], valid & h).s(),
                "flip_rate_label_changed": B.rate(A["c"] != A["d"], chg & h).s(),
                "flip_rate_label_unchanged": B.rate(A["c"] != A["d"], unc & h).s(),
                "changed_accuracy": chg_acc.s(),
                "accuracy_on_neg_to_pos": a1.s(),
                "accuracy_on_pos_to_neg": a0.s(),
                "balanced_changed_accuracy": bal_chg.s(),
                "original_image_balanced_accuracy_all_trials": bal_orig.s(),
                "original_image_sensitivity": so.s(),
                "original_image_specificity": po.s(),
                "swapped_image_balanced_accuracy_label_unchanged": mean2(su, pu).s(),
                "yes_rate_original_image": B.rate(A["c"] == 1, valid & h).s(),
            }
        res["paired_differences_vs_report_present_27b"] = {
            name: {
                "changed_accuracy": (keep[name][0] - keep["full"][0]).s(),
                "balanced_changed_accuracy": (keep[name][1] - keep["full"][1]).s(),
                "original_image_balanced_accuracy": (keep[name][2] - keep["full"][2]).s(),
            }
            for name in arms
            if name != "full" and bool(arms[name]["have"].all())
        }
        return res

    by_finding = {}
    for slug in sorted(set(slug_arr)):
        m = np.array([s == slug for s in slug_arr])
        by_finding[slug] = {"positive": int((lc[m] == 1).sum()), "negative": int((lc[m] == 0).sum()), "uncertain": int((lc[m] == -1).sum())}
    out = {
        "cohort": "IU X-Ray (Open-i), 300 reports x 13 finding questions, random different-report image swap",
        "n_trials": n, "n_reports": B.n_clusters, "cluster_unit": "report (the original image's report)",
        "labels": "report-derived: scripts/run_wave3_p41_chexpert_labeler.py label_report applied to the findings plus impression text of the original image's report and of the swapped image's own report; no image-level or clinician ground truth exists for this cohort",
        "label_counts_original_report_by_finding": by_finding,
        "n_trials_uncertain_label_either_image": int(((lc < 0) | (ld < 0)).sum()),
        "arms_missing_on_disk": missing,
        "primary_uncertain_excluded": score("uncertain_excluded"),
        "sensitivity_uncertain_as_negative": score("uncertain_as_negative"),
        "terms": {"original_image_balanced_accuracy_all_trials": "the quantity the manuscript calls unchanged or concordant balanced accuracy"},
    }
    P = out["primary_uncertain_excluded"]["arms"]
    top = {}
    for name in ("full", "no_report", "mit2", "mit3b", "lora27b_full", "replay27b_full"):
        if name in P:
            top[f"{name}_changed_acc"] = P[name]["changed_accuracy"]["point"]
            top[f"{name}_balanced_changed_acc"] = P[name]["balanced_changed_accuracy"]["point"]
            top[f"{name}_original_bal_acc"] = P[name]["original_image_balanced_accuracy_all_trials"]["point"]
    top["n_changed"] = out["primary_uncertain_excluded"]["n_changed"]
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- (h) layer 41
def run_l41(args, inputs: list[Path]) -> dict:
    npz_path = WORK_RUNS / "mitigation-gpu/nla/medgemma27b_L41_n400.npz"
    inputs.append(npz_path)
    z = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    cases = meta["cases"]
    n = len(cases)
    _, pat = np.unique(np.array([c["patient"] for c in cases]), return_inverse=True)
    decisive = np.array([bool(c["decisive"]) for c in cases])
    V = {k: z[f"vecs_{k}"].astype(np.float64) for k in ("concordant_present", "discordant_present", "concordant_absent", "discordant_absent")}
    B = Boot(pat, args.n_boot, args.seed)
    every = np.ones(n, bool)

    def cosd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        den = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
        return 1.0 - (a * b).sum(axis=-1) / den

    # reference partners: for each case, n_ref cases from other patients, fixed by the seed
    rng = np.random.default_rng(args.seed)
    partners = np.zeros((n, args.n_ref), np.int64)
    for i in range(n):
        partners[i] = rng.choice(np.flatnonzero(pat != pat[i]), size=args.n_ref, replace=False)

    conds = {}
    for cond in ("present", "absent"):
        o, s = V[f"concordant_{cond}"], V[f"discordant_{cond}"]
        mu = np.concatenate([o, s]).mean(axis=0)
        oc, sc = o - mu, s - mu
        res = {}
        for tag, a, b in (("raw", o, s), ("centred", oc, sc)):
            d_swap = cosd(a, b)
            d_ref = np.stack([cosd(a, a[partners[:, j]]) for j in range(args.n_ref)], axis=1).mean(axis=1)
            st_swap, st_ref = B.mean(d_swap, every), B.mean(d_ref, every)
            res[tag] = {
                "swap_distance_original_vs_swapped": st_swap.s(),
                "between_patient_reference_distance": st_ref.s(),
                "ratio_swap_over_reference": st_swap.ratio(st_ref).s(),
                "swap_distance_label_changed_cases": B.mean(d_swap, decisive).s(),
                "swap_distance_label_unchanged_cases": B.mean(d_swap, ~decisive).s(),
                "_stats": (st_swap, st_ref),
            }
        res["mean_vector_norm"] = float(np.linalg.norm(mu))
        res["mean_row_norm"] = float(np.linalg.norm(np.concatenate([o, s]), axis=-1).mean())
        res["share_of_squared_norm_in_mean_vector"] = float(np.linalg.norm(mu) ** 2 / (np.linalg.norm(np.concatenate([o, s]), axis=-1) ** 2).mean())
        conds[cond] = res
    comp = {}
    for tag in ("raw", "centred"):
        sp, rp = conds["present"][tag]["_stats"]
        sa, ra = conds["absent"][tag]["_stats"]
        comp[tag] = {
            "absent_over_present_swap_distance": sa.ratio(sp).s(),
            "absent_over_present_normalised_ratio": sa.ratio(ra).ratio(sp.ratio(rp)).s(),
        }
    for cond in conds:
        for tag in ("raw", "centred"):
            conds[cond][tag].pop("_stats")

    # the other record's per-case scalars (instructed prompt, eager attention), joined by pseudonym
    g8 = WORK_RUNS / "wave6/g8_mech_mit6"
    rows_b = read_json(g8 / "base_mech.json", inputs)["rows"]
    rows_m = read_json(g8 / "mit6_mech.json", inputs)["rows"]
    idx = {c["case_id"]: i for i, c in enumerate(cases)}
    cross = {"n_cases_nla": n, "n_rows_g8_base": len(rows_b), "n_rows_g8_lora": len(rows_m), "pseudonyms_unique": len(idx) == n}
    if len(idx) == n and all(r["case_pseudo"] in idx for r in rows_b):
        j = np.array([idx[r["case_pseudo"]] for r in rows_b])
        nla_p, nla_a = cosd(V["concordant_present"], V["discordant_present"])[j], cosd(V["concordant_absent"], V["discordant_absent"])[j]
        g_p = np.array([r["l41_div_present"] for r in rows_b])
        g_a = np.array([r["l41_div_absent"] for r in rows_b])
        cross.update({
            "n_matched": int(j.size),
            "nla_prompt_mean_distance_present": float(nla_p.mean()), "g8_prompt_mean_distance_present": float(g_p.mean()),
            "nla_prompt_mean_distance_absent": float(nla_a.mean()), "g8_prompt_mean_distance_absent": float(g_a.mean()),
            "pearson_r_present": float(np.corrcoef(nla_p, g_p)[0, 1]), "pearson_r_absent": float(np.corrcoef(nla_a, g_a)[0, 1]),
            "g8_lora_mean_distance_present_raw": float(np.mean([r["l41_div_present"] for r in rows_m])),
            "g8_lora_mean_distance_absent_raw": float(np.mean([r["l41_div_absent"] for r in rows_m])),
        })
    out = {
        "why_the_two_existing_records_differ": (
            "Both drivers hook the output of decoder layer index 41 at the last prompt position, on the same 400 cases, "
            "and average 1 - cosine the same way. They differ in the prompt and the attention path: scripts/run_nla_l41.py "
            "renders the report and question (or the question alone) with no answer instruction, while "
            "scripts/run_wave6_gpu_g8_mech_mit6.py appends the Yes/No answer instruction and loads the model with eager "
            "attention to capture attention maps. The last-position vector therefore follows different text in the two "
            "runs, which is enough to move a distance of order 1e-4 to 1e-3 (0.00024 and 0.0021 against 0.00030 and 0.0039). "
            "The per-case comparison below shows how far the two sets of raw distances agree."
        ),
        "cross_check_against_g8_scalars": cross,
        "cohort": "400-case stratified MIMIC-CXR test subsample (300 label-changed), MedGemma-27B base, layer-41 last-position residual from the stored NLA extraction",
        "n_cases": n, "n_patients": B.n_clusters, "n_label_changed": int(decisive.sum()),
        "prompt_of_stored_vectors": "NLA extraction prompt: report plus question, or question alone, without the Yes/No answer instruction",
        "centring": "the mean of the 800 vectors (original and swapped image) of the same report condition is subtracted before the cosine",
        "reference": f"mean centred cosine distance between a case's original-image vector and the original-image vectors of {args.n_ref} cases from other patients (fixed by seed); with the report present the reference pair differs in report, question and image, without the report in question and image",
        "interval": "patient-clustered bootstrap over the 400 cases; the reference partners are held fixed",
        "conditions": {"report_present": conds["present"], "report_absent": conds["absent"]},
        "present_vs_absent": comp,
        "lora": "not possible: scripts/run_wave6_gpu_g8_mech_mit6.py stores only the per-case cosine and vector norms for the LoRA model, not the layer-41 vectors, so no centred distance can be computed without a new GPU run that saves them",
    }
    top = {
        "present_raw_swap_distance": conds["present"]["raw"]["swap_distance_original_vs_swapped"]["point"],
        "absent_raw_swap_distance": conds["absent"]["raw"]["swap_distance_original_vs_swapped"]["point"],
        "present_centred_swap_distance": conds["present"]["centred"]["swap_distance_original_vs_swapped"]["point"],
        "absent_centred_swap_distance": conds["absent"]["centred"]["swap_distance_original_vs_swapped"]["point"],
        "present_centred_ratio_to_reference": conds["present"]["centred"]["ratio_swap_over_reference"]["point"],
        "absent_centred_ratio_to_reference": conds["absent"]["centred"]["ratio_swap_over_reference"]["point"],
        "raw_absent_over_present": comp["raw"]["absent_over_present_swap_distance"]["point"],
        "centred_absent_over_present": comp["centred"]["absent_over_present_swap_distance"]["point"],
        "centred_normalised_absent_over_present": comp["centred"]["absent_over_present_normalised_ratio"]["point"],
    }
    return {"summary": out, "top": top}


# ----------------------------------------------------------------------------- two label definitions
LABEL_SETS = (("asked_finding_label", "yd_asked"), ("pairs_record_flag", "yd_coarse"))
LABEL_NOTE = {
    "asked_finding_label": "primary here: the swapped image is labelled yes when the asked finding is in that image's own CheXpert positive set (manifest label column), the same rule that labels the original image; this is the label of results/mimic-cxr/20260905T235737Z-mimic-cxr-asked-finding-rescoring-38b117a6-seed0",
    "pairs_record_flag": "the discordant_answer field stored with the per-trial outputs. In the per-finding pairs files it is not recomputed for the asked finding: it is the same value for all 13 questions of a pair. The Wave 5 to Wave 7 drivers (decision curve, 13-question LoRA, subgroups) read this field, so manuscript numbers such as report-absent changed accuracy 41.6% are on this flag. Reported for reconciliation only.",
}


def _relabel(X: dict, key: str) -> dict:
    Y = dict(X)
    Y["yd"] = X[key]
    return Y


def _both_labels(core, args, inputs: list[Path], heldout: bool = False) -> dict:
    D = load_primary(inputs)
    H = load_heldout_6q(D, inputs) if heldout else None
    yc, ya, yf = D["yc"], D["yd_asked"], D["yd_coarse"]
    by_pair = yf.reshape(len(FINDINGS_13), N_PAIRS)
    summary = {
        "primary_label": "asked_finding_label",
        "labels": LABEL_NOTE,
        "label_comparison": {
            "n_trials": int(len(yc)),
            "n_trials_where_the_two_swapped_image_labels_differ": int((ya != yf).sum()),
            "n_label_changed_asked_finding_label": int((yc != ya).sum()),
            "n_label_changed_pairs_record_flag": int((yc != yf).sum()),
            "n_changed_under_flag_but_unchanged_under_asked_label": int(((yc != yf) & (yc == ya)).sum()),
            "n_changed_under_asked_label_but_unchanged_under_flag": int(((yc == yf) & (yc != ya)).sum()),
            "swapped_positive_share_asked_finding_label": float(ya.mean()),
            "swapped_positive_share_pairs_record_flag": float(yf.mean()),
            "original_positive_share": float(yc.mean()),
            "n_pairs_whose_flag_is_identical_across_all_13_questions": int((by_pair == by_pair[0]).all(axis=0).sum()),
            "n_pairs": N_PAIRS,
        },
    }
    top = {"n_label_changed_asked": int((yc != ya).sum()), "n_label_changed_flag": int((yc != yf).sum())}
    for lname, key in LABEL_SETS:
        r = core(_relabel(D, key), _relabel(H, key), args) if heldout else core(_relabel(D, key), args)
        summary[lname] = r["summary"]
        pref = "" if lname == "asked_finding_label" else "flag_"
        top.update({pref + k: v for k, v in r["top"].items()})
    return {"summary": summary, "top": top}


def run_anchoring(args, inputs: list[Path]) -> dict:
    res = _both_labels(_core_anchoring, args, inputs)
    syn = _synthetic_block(args, inputs)
    res["summary"]["synthetic_single_finding_report_errors"] = syn["summary"]
    res["top"].update(syn["top"])
    return res


def run_chance(args, inputs: list[Path]) -> dict:
    return _both_labels(_core_chance, args, inputs)


def run_overreaction(args, inputs: list[Path]) -> dict:
    return _both_labels(_core_overreaction, args, inputs)


def run_dca(args, inputs: list[Path]) -> dict:
    return _both_labels(_core_dca, args, inputs, heldout=True)


def run_gate(args, inputs: list[Path]) -> dict:
    res = _both_labels(_core_gate, args, inputs, heldout=True)
    res["summary"]["validation_split_outputs"] = "not available: no report-present, report-absent or fallback-arm per-trial outputs exist for the validation split under work/modalens-runs, so the threshold cannot be chosen on validation data and a patient-level 2-fold cross-fit on the test patients is reported instead"
    return res


def run_confidence(args, inputs: list[Path]) -> dict:
    return _both_labels(_core_confidence, args, inputs)


# ----------------------------------------------------------------------------- record writer
SPECS = {
    "anchoring": ("mimic-cxr", "mimic-cxr-rv5-anchoring-confident", "RV5 (a): report anchoring on trials where the report-absent answer is correct and confident, and override of correct report-absent answers by single-finding report errors", run_anchoring),
    "chance": ("mimic-cxr", "mimic-cxr-rv5-chance-bias", "RV5 (b): yes-rate, sensitivity, specificity and balanced changed accuracy per arm, with chance levels", run_chance),
    "overreaction": ("mimic-cxr", "mimic-cxr-rv5-unchanged-flips", "RV5 (c): flip rate on label-unchanged trials next to label-changed trials for every arm", run_overreaction),
    "dca": ("mimic-cxr", "mimic-cxr-rv5-dca-lora", "RV5 (e): net benefit with the counterfactual LoRA on the 13-question cohort, six-finding LoRA interval, prevalence by cost grid", run_dca),
    "gate": ("mimic-cxr", "mimic-cxr-rv5-gate-crossfit", "RV5 (f): hybrid gate with the threshold chosen by patient-level 2-fold cross-fit instead of on the evaluation data", run_gate),
    "confidence": ("mimic-cxr", "mimic-cxr-rv5-margin-contradiction", "RV5 (i): answer margin when report and image labels agree or disagree", run_confidence),
    "l41": ("mimic-cxr", "mimic-cxr-rv5-l41-centred", "RV5 (h): centred layer-41 divergence between original and swapped image against a between-patient reference", run_l41),
    "iuxray": ("iu-xray", "iuxray-rv5-report-label-accuracy", "RV5 (g): IU X-Ray changed accuracy and balanced accuracy against rule-based report labels", run_iuxray),
    "vqa": (None, None, "RV5 (d): VQA retention of the 20% replay LoRA against the base model, image-clustered paired differences", run_vqa),
}
READOUT = "generated answer parsed as yes or no (greedy 8 tokens); margins from the first-position yes and no token-family mass"
PROMPT = "explicit Yes/No answer instruction; existing per-trial outputs re-aggregated, no new model calls"


def write_record(args, cmd: str, result: dict, inputs: list[Path], started: datetime) -> Path:
    dataset_dir, slug, task, _ = SPECS[cmd]
    if cmd == "vqa":
        dataset_dir, slug = args.dataset, f"{args.dataset.replace('-', '')}-rv5-replay-vs-base"
    finished = datetime.now(timezone.utc)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "scripts"], cwd=ROOT, text=True).strip()
    if dirty:
        raise SystemExit("scripts/ has uncommitted changes; commit before writing a record")
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-{slug}-{commit[:8]}-seed{args.seed}"
    rec = ROOT / "results" / dataset_dir / run_id
    (rec / "metrics").mkdir(parents=True, exist_ok=True)

    summary = clean({"experiment": task, "n_boot": args.n_boot, "seed": args.seed, **result["summary"]})
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    assert_no_raw_mimic_ids(text, context=f"{run_id}:summary.json")
    (rec / "metrics/summary.json").write_text(text, encoding="utf-8")

    uniq = sorted(set(inputs))
    lines = [f"{sha256_file(p)}  {p.relative_to(WORK_RUNS)}" for p in uniq]
    in_text = "\n".join(lines) + "\n"
    assert_no_raw_mimic_ids(in_text, context=f"{run_id}:inputs.sha256")
    (rec / "inputs.sha256").write_text(in_text, encoding="utf-8")
    env = [f"python={sys.version.split()[0]}", f"numpy={np.__version__}", f"git_commit={commit}",
           f"slurm_job_id={os.environ.get('SLURM_JOB_ID', 'none')}", f"partition={os.environ.get('SLURM_JOB_PARTITION', 'none')}"]
    (rec / "environment.txt").write_text("\n".join(env) + "\n", encoding="utf-8")

    if dataset_dir == "mimic-cxr":
        ref = json.loads(REF_MIMIC.read_text())
        model, dataset = ref["model"], ref["dataset"]
    elif dataset_dir == "iu-xray":
        ref = json.loads(REF_IU.read_text())
        model, dataset = ref["model"], ref["dataset"]
    else:
        base27 = WORK_RUNS / "wave6/g1_antiforgetting_27b" / ("vqarad_base.json" if args.dataset == "vqa-rad" else "slake_base.json")
        h = sha256_file(base27)
        n_items = next(iter(result["summary"]["models"].values()))["n_items"]
        model = {"name": "google/medgemma-27b-it and google/medgemma-4b-it, base and LoRA adapters", "revision": "as recorded in the Wave 6 G1 and Wave 7 G11 run records"}
        dataset = {
            "name": args.dataset,
            "source": "test items as scored in the Wave 6 G1 and Wave 7 G11 per-item outputs under work/modalens-runs; manifest and pairs hashes are the sha256 of the 27B base per-item output file, which lists the scored items",
            "manifest_sha256": h, "pairs_sha256": h, "n_cases": int(n_items), "seed": int(args.seed),
            "split_policy": "held-out test items; the replay adapter saw 250 image-disjoint training items of this dataset",
        }
    arts = []
    for name in ("metrics/summary.json", "inputs.sha256"):
        p = rec / name
        arts.append({"name": name, "path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "size_bytes": p.stat().st_size, "committed": True})
    limitations = list(result.get("limitations", [])) + [
        "Re-analysis of saved per-trial outputs; no model was run. Aggregate statistics only, no patient, study or image identifiers are written.",
        "Post hoc analysis requested in review, not part of the frozen pre-specification (CONTRIBUTING section 13).",
    ]
    record = clean({
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "git_commit": commit,
        "command": ["python", "scripts/run_rv5_cpu_reanalyses.py", *args.argv],
        "model": model,
        "method": {"readout": READOUT if cmd not in ("vqa", "l41") else ("closed accuracy and open token F1/recall of saved generations" if cmd == "vqa" else "layer-41 last-position residual, cosine distance"),
                   "lens_checkpoint": None, "lens_checkpoint_sha256": None, "prompt_version": PROMPT, "answer_labels": ["yes", "no"]},
        "dataset": dataset,
        "environment": {"hardware": "MIT ORCD CPU node, no GPU", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(rec / "environment.txt")},
        "artifacts": arts,
        "metrics": {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in clean(result["top"]).items()},
        "limitations": limitations,
    })
    errs = schema_errors(record)
    if errs:
        raise SystemExit(f"schema errors: {errs}")
    rtext = json.dumps(record, indent=2, allow_nan=False) + "\n"
    assert_no_raw_mimic_ids(rtext, context=f"{run_id}:run.json")
    (rec / "run.json").write_text(rtext, encoding="utf-8")
    chk = [f"{sha256_file(rec / rel)}  {rel}" for rel in ("run.json", "environment.txt", "inputs.sha256", "metrics/summary.json")]
    (rec / "checksums.sha256").write_text("\n".join(chk) + "\n", encoding="utf-8")
    print(f"[rv5] wrote record {rec.relative_to(ROOT)}", flush=True)
    return rec


LIMITS = {
    "anchoring": ["The correct-and-confident subset is selected on the report-absent answer to the original image, against report-derived CheXpert labels; no clinician ground truth.", "Margin thresholds are the pooled cohort median and upper quartile and are not re-estimated inside the bootstrap."],
    "chance": ["Labels are report-derived CheXpert labels; accuracy against them is not accuracy against clinician ground truth."],
    "overreaction": ["A label-unchanged trial can still differ in severity or location between the two images; a flip there is an error only with respect to the binary report-derived label."],
    "dca": ["Net benefit mixes the empirical original-image and label-changed strata at an assumed prevalence of change; it is not a prospective deployment estimate.", "The six-finding cohort covers far fewer patients than the 13-question cohort (count in the summary), so its interval is wide."],
    "gate": ["No validation-split outputs exist, so the threshold is chosen by 2-fold cross-fit on test patients; this removes the selection optimism but each threshold is tuned on half the patients."],
    "confidence": ["Margins of the LoRA arms come from a different stored quantity (log-probability margin) than the base arms (token-family mass) and are compared within arm only."],
    "l41": ["Stored vectors exist only for the base model under the NLA extraction prompt; no LoRA vectors and no instructed-prompt vectors are stored.", "The between-patient reference pairs differ in question as well as image, and in report when the report is present."],
    "iuxray": ["Labels are still report-derived (rule-based labeler on the IU reports), not clinician or image-level ground truth.", "The swap is a random different-report image, so label-changed trials are few and most trials are label-unchanged negatives."],
    "vqa": ["The replay adapter was trained on 250 training items of each VQA dataset, so same-dataset gains are not pure retention."],
}


TWO_LABELS = "Two labels for the swapped image are scored. The asked-finding label is primary. The pairs-record flag is the one the Wave 5 to Wave 7 drivers read and is kept only to reconcile with numbers already in the manuscript."
for _k in ("anchoring", "chance", "overreaction", "dca", "gate", "confidence"):
    LIMITS[_k] = LIMITS[_k] + [TWO_LABELS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(SPECS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-splits", type=int, default=200, help="gate: repeated random patient splits")
    ap.add_argument("--n-ref", type=int, default=20, help="l41: between-patient partners per case")
    ap.add_argument("--dataset", choices=("vqa-rad", "slake"), default="vqa-rad", help="vqa only")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    args.argv = sys.argv[1:]
    started = datetime.now(timezone.utc)
    inputs: list[Path] = []
    result = SPECS[args.command][3](args, inputs)
    result["limitations"] = LIMITS[args.command]
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tag = args.command if args.command != "vqa" else f"vqa_{args.dataset}"
    text = json.dumps(clean({"summary": result["summary"], "top": result["top"]}), indent=2, allow_nan=False) + "\n"
    assert_no_raw_mimic_ids(text, context=f"scratch:{tag}")
    (SCRATCH / f"{tag}_summary.json").write_text(text, encoding="utf-8")
    print(json.dumps(clean(result["top"]), indent=2), flush=True)
    if args.write_record:
        write_record(args, args.command, result, inputs, started)


if __name__ == "__main__":
    main()
