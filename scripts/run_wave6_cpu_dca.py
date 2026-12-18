#!/usr/bin/env python3
"""Wave 6 G4: Clinical Prevalence-Weighted Net Benefit, Vickers-Elkin DCA, and Hybrid Gate.

Pure-CPU clinical decision utility analysis on already-saved MODALENS predictions:
  1. Primary 13-question cohort (41,587 trials = 3,199 pairs x 13 findings, 293 patients):
     +R (full), -R (image_only), MIT-2 (indication_only + fallback), MIT-3b (describe_first),
     and confidence-calibrated visual-margin hybrid gates (+R -> MIT-3b, +R -> -R).
  2. Held-out 6-finding MIT-6 cohort (3,618 trials = 603 pairs x 6 findings, 62 patients):
     +R, -R, MIT-2, MIT-3b, MIT-6 (MedGemma-4B), MIT-6 (MedGemma-27B), and confidence-calibrated
     visual-margin hybrid gates (+R -> MIT-6 27B, +R -> MIT-3b).

Computes with 2,000-draw patient-clustered 95% percentile bootstrap CIs (seed 0):
  - Prevalence-weighted Net Accuracy across p_change in {0.05, 0.10, 0.15, 0.20, 0.30, 0.50}
  - Asymmetric miss-cost expected loss & cost reduction vs +R across miss ratios {1, 2, 3, 5, 10}
  - Vickers-Elkin Decision Curve Analysis (DCA) Net Benefit vs Treat All / Treat None
  - Visual-margin disagreement hybrid gate sweep across tau (Pareto frontier)
  - Publication-quality figure: work/figures/wave6_dca_pareto.{pdf,png} + record figures/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK_RUNS = Path("/orcd/pool/005/sebasmos/modalens-runs")
WORK_FIGS = Path("/orcd/pool/005/sebasmos/code/MODALENS/work/figures")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from asked_label import asked_labels  # noqa: E402
from runrecord import schema_errors  # noqa: E402

FINDINGS_13 = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "enlarged_cardiomediastinum",
    "fracture",
    "lung_lesion",
    "lung_opacity",
    "pleural_effusion",
    "pleural_other",
    "pneumonia",
    "pneumothorax",
    "support_devices",
]
FINDINGS_6 = [
    "atelectasis",
    "cardiomegaly",
    "edema",
    "lung_opacity",
    "pleural_effusion",
    "support_devices",
]
P_CHANGES = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
MISS_COST_RATIOS = [1, 2, 3, 5, 10]
# Include exact DCA threshold probabilities corresponding to 10:1, 5:1, 3:1, 2:1, 1:1 miss ratios
DCA_THRESHOLDS = [
    (0.05, "0.05"),
    (1.0 / 11.0, "0.0909 (10:1)"),
    (0.10, "0.10"),
    (0.15, "0.15"),
    (1.0 / 6.0, "0.1667 (5:1)"),
    (0.20, "0.20"),
    (0.25, "0.25 (3:1)"),
    (1.0 / 3.0, "0.3333 (2:1)"),
    (0.50, "0.50 (1:1)"),
]
TAU_GRID = [
    (-math.inf, "always_fallback"),
    (-2.0, "-2.0"),
    (-1.0, "-1.0"),
    (0.0, "0.0"),
    (0.5, "0.5"),
    (1.0, "1.0"),
    (1.5, "1.5"),
    (2.0, "2.0"),
    (2.5, "2.5"),
    (3.0, "3.0"),
    (4.0, "4.0"),
    (5.0, "5.0"),
    (6.0, "6.0"),
    (8.0, "8.0"),
    (math.inf, "always_full"),
]
REF_RUN_JSON = (
    ROOT
    / "results"
    / "mimic-cxr"
    / "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0"
    / "run.json"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_json(obj):
    """Convert non-finite floats to None for strict RFC-8259 JSON compliance."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def visual_contradiction_score(pred_full: np.ndarray, margin_vis: np.ndarray) -> np.ndarray:
    """Signed visual-margin score contradicting +R (positive iff -R disagrees with +R)."""
    sign = np.where(pred_full == 0, 1.0, -1.0)
    return sign * margin_vis


def apply_hybrid_gate(
    pred_full: np.ndarray,
    pred_fallback: np.ndarray,
    contra_score: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Defer from +R to fallback when visual-margin contradiction score > tau."""
    if math.isinf(tau) and tau < 0:
        defer = np.ones_like(pred_full, dtype=bool)
    elif math.isinf(tau) and tau > 0:
        defer = np.zeros_like(pred_full, dtype=bool)
    else:
        defer = contra_score > tau
    pred = np.where(defer, pred_fallback, pred_full)
    return pred, defer


def prevalence_weighted_net_accuracy(
    acc_conc: float | np.ndarray,
    acc_chg: float | np.ndarray,
    p_change: float,
) -> float | np.ndarray:
    return (1.0 - p_change) * acc_conc + p_change * acc_chg


def break_even_prevalence(
    acc_conc_arm: float,
    acc_chg_arm: float,
    acc_conc_ref: float,
    acc_chg_ref: float,
) -> float | None:
    """Exact p_change in [0, 1] where arm overtakes ref in prevalence-weighted Net Accuracy."""
    d_conc = acc_conc_ref - acc_conc_arm
    d_chg = acc_chg_arm - acc_chg_ref
    denom = d_conc + d_chg
    if d_conc <= 0.0 and d_chg >= 0.0:
        return 0.0
    if d_conc >= 0.0 and d_chg <= 0.0:
        return None
    if denom == 0.0:
        return None
    p_star = d_conc / denom
    if 0.0 <= p_star <= 1.0:
        return float(p_star)
    return None


def asymmetric_expected_cost(
    err_conc: float | np.ndarray,
    fn_neg_to_pos: float | np.ndarray,
    fp_pos_to_neg: float | np.ndarray,
    q_neg_to_pos: float | np.ndarray,
    p_change: float,
    miss_cost_ratio: float,
) -> float | np.ndarray:
    """Expected clinical loss weighting missed newly positive findings by miss_cost_ratio."""
    chg_loss = q_neg_to_pos * miss_cost_ratio * fn_neg_to_pos + (1.0 - q_neg_to_pos) * fp_pos_to_neg
    return (1.0 - p_change) * err_conc + p_change * chg_loss


def vickers_elkin_net_benefit(
    tp_conc: float | np.ndarray,
    fp_conc: float | np.ndarray,
    tp_chg: float | np.ndarray,
    fp_chg: float | np.ndarray,
    p_change: float,
    p_t: float,
) -> float | np.ndarray:
    """Vickers & Elkin (2006) Net Benefit = TP_mix - FP_mix * (p_t / (1 - p_t))."""
    tp_mix = (1.0 - p_change) * tp_conc + p_change * tp_chg
    fp_mix = (1.0 - p_change) * fp_conc + p_change * fp_chg
    odds = p_t / (1.0 - p_t)
    return tp_mix - fp_mix * odds


def pareto_frontier_indices(xs: list[float], ys: list[float]) -> list[int]:
    """Indices of non-dominated points maximizing both x and y."""
    n = len(xs)
    keep = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if xs[j] >= xs[i] and ys[j] >= ys[i] and (xs[j] > xs[i] or ys[j] > ys[i]):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def make_boot_weights(patients: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    uniq, inv = np.unique(patients, return_inverse=True)
    n_pat = len(uniq)
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n_pat), dtype=np.float64)
    for b in range(n_boot):
        w[b] = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat)
    return w, inv, n_pat


def boot_ratio(
    w: np.ndarray,
    inv: np.ndarray,
    n_pat: int,
    num_mask: np.ndarray,
    den_mask: np.ndarray,
) -> tuple[float, np.ndarray, int, int]:
    num_m = num_mask & den_mask
    den_sum = int(den_mask.sum())
    num_sum = int(num_m.sum())
    pt = float(num_sum / den_sum) if den_sum > 0 else float("nan")
    num_pat = np.bincount(inv, weights=num_m.astype(np.float64), minlength=n_pat)
    den_pat = np.bincount(inv, weights=den_mask.astype(np.float64), minlength=n_pat)
    b_num = w @ num_pat
    b_den = w @ den_pat
    with np.errstate(divide="ignore", invalid="ignore"):
        b_arr = b_num / b_den
    return pt, b_arr, num_sum, den_sum


def summarize_boot(pt: float, b_arr: np.ndarray, n: int | None = None, num: int | None = None) -> dict:
    valid = b_arr[np.isfinite(b_arr)]
    lo = float(np.percentile(valid, 2.5)) if valid.size > 0 else float("nan")
    hi = float(np.percentile(valid, 97.5)) if valid.size > 0 else float("nan")
    out = {"point": pt, "low": lo, "high": hi}
    if n is not None:
        out["n"] = int(n)
    if num is not None:
        out["num"] = int(num)
    return out


def compute_arm_components(
    pc: np.ndarray,
    pd: np.ndarray,
    yc: np.ndarray,
    yd: np.ndarray,
    w: np.ndarray,
    inv: np.ndarray,
    n_pat: int,
) -> dict:
    """Precompute point estimates & bootstrap vectors for all clinical utility metrics."""
    all_m = np.ones(len(yc), dtype=bool)
    pos_c = yc == 1
    neg_c = yc == 0
    chg = yc != yd
    np_m = (yc == 0) & (yd == 1)
    pn_m = (yc == 1) & (yd == 0)

    acc_c_pt, acc_c_b, acc_c_num, acc_c_n = boot_ratio(w, inv, n_pat, pc == yc, all_m)
    sens_c_pt, sens_c_b, _, _ = boot_ratio(w, inv, n_pat, pc == 1, pos_c)
    spec_c_pt, spec_c_b, _, _ = boot_ratio(w, inv, n_pat, pc == 0, neg_c)
    bal_c_pt = 0.5 * (sens_c_pt + spec_c_pt)
    bal_c_b = 0.5 * (sens_c_b + spec_c_b)

    acc_chg_pt, acc_chg_b, acc_chg_num, acc_chg_n = boot_ratio(w, inv, n_pat, pd == yd, chg)
    sens_np_pt, sens_np_b, sens_np_num, sens_np_n = boot_ratio(w, inv, n_pat, pd == 1, np_m)
    sens_pn_pt, sens_pn_b, sens_pn_num, sens_pn_n = boot_ratio(w, inv, n_pat, pd == 0, pn_m)
    flip_pt, flip_b, flip_num, flip_n = boot_ratio(w, inv, n_pat, pc != pd, all_m)
    dec_flip_pt, dec_flip_b, dec_flip_num, dec_flip_n = boot_ratio(w, inv, n_pat, pc != pd, chg)

    # TP / FP fractions for Vickers-Elkin DCA
    tp_c_pt, tp_c_b, _, _ = boot_ratio(w, inv, n_pat, (pc == 1) & (yc == 1), all_m)
    fp_c_pt, fp_c_b, _, _ = boot_ratio(w, inv, n_pat, (pc == 1) & (yc == 0), all_m)
    tp_chg_pt, tp_chg_b, _, _ = boot_ratio(w, inv, n_pat, (pd == 1) & (yd == 1), chg)
    fp_chg_pt, fp_chg_b, _, _ = boot_ratio(w, inv, n_pat, (pd == 1) & (yd == 0), chg)

    q_np_pt, q_np_b, _, _ = boot_ratio(w, inv, n_pat, np_m, chg)
    pi_c_pt, pi_c_b, _, _ = boot_ratio(w, inv, n_pat, pos_c, all_m)
    pi_chg_pt, pi_chg_b, _, _ = boot_ratio(w, inv, n_pat, yd == 1, chg)

    return {
        "summary": {
            "conc_acc": summarize_boot(acc_c_pt, acc_c_b, acc_c_n, acc_c_num),
            "conc_bal_acc": summarize_boot(bal_c_pt, bal_c_b, acc_c_n),
            "conc_sens": summarize_boot(sens_c_pt, sens_c_b, int(pos_c.sum())),
            "conc_spec": summarize_boot(spec_c_pt, spec_c_b, int(neg_c.sum())),
            "chg_disc_acc": summarize_boot(acc_chg_pt, acc_chg_b, acc_chg_n, acc_chg_num),
            "neg_to_pos_sens": summarize_boot(sens_np_pt, sens_np_b, sens_np_n, sens_np_num),
            "pos_to_neg_sens": summarize_boot(sens_pn_pt, sens_pn_b, sens_pn_n, sens_pn_num),
            "flip_rate": summarize_boot(flip_pt, flip_b, flip_n, flip_num),
            "decisive_flip_rate": summarize_boot(dec_flip_pt, dec_flip_b, dec_flip_n, dec_flip_num),
        },
        "raw": {
            "acc_c_pt": acc_c_pt,
            "acc_c_b": acc_c_b,
            "bal_c_pt": bal_c_pt,
            "bal_c_b": bal_c_b,
            "acc_chg_pt": acc_chg_pt,
            "acc_chg_b": acc_chg_b,
            "sens_np_pt": sens_np_pt,
            "sens_np_b": sens_np_b,
            "sens_pn_pt": sens_pn_pt,
            "sens_pn_b": sens_pn_b,
            "tp_c_pt": tp_c_pt,
            "tp_c_b": tp_c_b,
            "fp_c_pt": fp_c_pt,
            "fp_c_b": fp_c_b,
            "tp_chg_pt": tp_chg_pt,
            "tp_chg_b": tp_chg_b,
            "fp_chg_pt": fp_chg_pt,
            "fp_chg_b": fp_chg_b,
            "q_np_pt": q_np_pt,
            "q_np_b": q_np_b,
            "pi_c_pt": pi_c_pt,
            "pi_c_b": pi_c_b,
            "pi_chg_pt": pi_chg_pt,
            "pi_chg_b": pi_chg_b,
        },
    }


def _bin(ans: str | None) -> int:
    return 1 if (ans or "").strip().lower() == "yes" else 0


def load_cohort_primary_13q() -> tuple[dict, list[Path]]:
    """Load 41,587 primary 13q trials for +R, -R, MIT-2 (+R fallback), MIT-3b.

    ``yd``, the label of the swapped image, is the swapped study's own label for the asked
    finding (``modalens.datasets.mimic_cxr.substitute_asked_label``), read from the pairs
    file and the manifest. The ``discordant_answer`` field stored with the per-trial outputs
    is not read: it is one value per pair, the same for all 13 questions.
    """
    inputs: list[Path] = []
    manifest = WORK_RUNS / "manifests" / "mimic_test.csv"
    inputs.append(manifest)
    patients, findings, pair_idx, yc, yd = [], [], [], [], []
    arms_c: dict[str, list[int]] = {"full": [], "no_report": [], "mit2_fallback": [], "mit3b": []}
    arms_d: dict[str, list[int]] = {"full": [], "no_report": [], "mit2_fallback": [], "mit3b": []}
    margin_vis_c, margin_vis_d = [], []
    mit2_has_ind = []

    for slug in FINDINGS_13:
        p_fc = WORK_RUNS / "all14-instructed" / f"{slug}_full_concordant.json"
        p_fd = WORK_RUNS / "all14-instructed" / f"{slug}_full_discordant.json"
        p_ic = WORK_RUNS / "all14-instructed" / f"{slug}_image_only_concordant.json"
        p_id = WORK_RUNS / "all14-instructed" / f"{slug}_image_only_discordant.json"
        p_m2 = WORK_RUNS / "mitigation-gpu" / "mit2" / f"{slug}.json"
        p_m3 = WORK_RUNS / "mitigation-gpu" / "mit3" / "describe_first" / f"{slug}.json"
        p_pairs = WORK_RUNS / "pairs" / f"mimic_test_{slug}.json"
        inputs.extend([p_fc, p_fd, p_ic, p_id, p_m2, p_m3, p_pairs])

        d_fc = json.loads(p_fc.read_text())["per_case"]
        d_fd = json.loads(p_fd.read_text())["per_case"]
        d_ic = json.loads(p_ic.read_text())["per_case"]
        d_id = json.loads(p_id.read_text())["per_case"]
        d_m2 = {r["pair_index"]: r for r in json.loads(p_m2.read_text())["per_case"]}
        d_m3 = {r["pair_index"]: r for r in json.loads(p_m3.read_text())["per_case"]}

        assert len(d_fc) == len(d_fd) == len(d_ic) == len(d_id) == 3199
        # all-14 rows are stored in pairs-file order, so the position is the pair index
        yd_asked = asked_labels(d_fc, slug, p_pairs, manifest)
        for i in range(3199):
            r_fc, r_fd, r_ic, r_id = d_fc[i], d_fd[i], d_ic[i], d_id[i]
            r_m3 = d_m3[i]
            assert r_fc["answer"] == r_m3["answer"]

            patients.append(r_fc["patient"])
            findings.append(slug)
            pair_idx.append(i)
            yc.append(_bin(r_fc["answer"]))
            yd.append(_bin(yd_asked[i]))

            fc_a = _bin(r_fc["full_gen"]["gen_answer"])
            fd_a = _bin(r_fd["full_gen"]["gen_answer"])
            ic_a = _bin(r_ic["image_only_gen"]["gen_answer"])
            id_a = _bin(r_id["image_only_gen"]["gen_answer"])

            arms_c["full"].append(fc_a)
            arms_d["full"].append(fd_a)
            arms_c["no_report"].append(ic_a)
            arms_d["no_report"].append(id_a)

            if i in d_m2:
                mit2_has_ind.append(True)
                arms_c["mit2_fallback"].append(_bin(d_m2[i]["concordant"]["generated"]))
                arms_d["mit2_fallback"].append(_bin(d_m2[i]["discordant"]["generated"]))
            else:
                mit2_has_ind.append(False)
                arms_c["mit2_fallback"].append(fc_a)
                arms_d["mit2_fallback"].append(fd_a)

            arms_c["mit3b"].append(_bin(r_m3["concordant"]["generated"]))
            arms_d["mit3b"].append(_bin(r_m3["discordant"]["generated"]))

            margin_vis_c.append(
                float(r_ic["image_only_logits"]["yes"]) - float(r_ic["image_only_logits"]["no"])
            )
            margin_vis_d.append(
                float(r_id["image_only_logits"]["yes"]) - float(r_id["image_only_logits"]["no"])
            )

    return {
        "patient": np.array(patients),
        "finding": np.array(findings),
        "pair_index": np.array(pair_idx, dtype=np.int32),
        "yc": np.array(yc, dtype=np.int8),
        "yd": np.array(yd, dtype=np.int8),
        "arms_c": {k: np.array(v, dtype=np.int8) for k, v in arms_c.items()},
        "arms_d": {k: np.array(v, dtype=np.int8) for k, v in arms_d.items()},
        "margin_vis_c": np.array(margin_vis_c, dtype=np.float64),
        "margin_vis_d": np.array(margin_vis_d, dtype=np.float64),
        "mit2_has_ind": np.array(mit2_has_ind, dtype=bool),
    }, inputs


def load_cohort_heldout_6q(primary: dict) -> tuple[dict, list[Path]]:
    """Align 3,618 held-out 6q MIT-6 (4B & 27B) trials against +R, -R, MIT-2, MIT-3b."""
    inputs: list[Path] = []
    # Index primary_13q by (finding, pair_index)
    idx_map = {
        (str(f), int(pi)): pos
        for pos, (f, pi) in enumerate(zip(primary["finding"], primary["pair_index"]))
    }

    patients, findings, pair_idx, yc, yd = [], [], [], [], []
    arm_names = ["full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b"]
    arms_c: dict[str, list[int]] = {k: [] for k in arm_names}
    arms_d: dict[str, list[int]] = {k: [] for k in arm_names}
    margin_vis_c, margin_vis_d = [], []

    for slug in FINDINGS_6:
        p_27 = WORK_RUNS / "wave5" / "mit6_lora_27b" / "eval_mimic" / slug / "full.json"
        p_4 = WORK_RUNS / "wave5" / "mit6_lora_4b" / "eval_mimic" / slug / "full.json"
        inputs.extend([p_27, p_4])
        d_27 = {r["pair_index"]: r for r in json.loads(p_27.read_text())["per_case"]}
        d_4 = {r["pair_index"]: r for r in json.loads(p_4.read_text())["per_case"]}
        assert set(d_27.keys()) == set(d_4.keys()) and len(d_27) == 603

        for pi in sorted(d_27.keys()):
            r27, r4 = d_27[pi], d_4[pi]
            pos = idx_map[(slug, pi)]
            assert _bin(r27["answer"]) == int(primary["yc"][pos])

            patients.append(str(primary["patient"][pos]))
            findings.append(slug)
            pair_idx.append(pi)
            yc.append(int(primary["yc"][pos]))
            yd.append(int(primary["yd"][pos]))

            for base_arm in ("full", "no_report", "mit2_fallback", "mit3b"):
                arms_c[base_arm].append(int(primary["arms_c"][base_arm][pos]))
                arms_d[base_arm].append(int(primary["arms_d"][base_arm][pos]))
            arms_c["mit6_4b"].append(_bin(r4["concordant"]["generated"]))
            arms_d["mit6_4b"].append(_bin(r4["discordant"]["generated"]))
            arms_c["mit6_27b"].append(_bin(r27["concordant"]["generated"]))
            arms_d["mit6_27b"].append(_bin(r27["discordant"]["generated"]))

            margin_vis_c.append(float(primary["margin_vis_c"][pos]))
            margin_vis_d.append(float(primary["margin_vis_d"][pos]))

    return {
        "patient": np.array(patients),
        "finding": np.array(findings),
        "pair_index": np.array(pair_idx, dtype=np.int32),
        "yc": np.array(yc, dtype=np.int8),
        "yd": np.array(yd, dtype=np.int8),
        "arms_c": {k: np.array(v, dtype=np.int8) for k, v in arms_c.items()},
        "arms_d": {k: np.array(v, dtype=np.int8) for k, v in arms_d.items()},
        "margin_vis_c": np.array(margin_vis_c, dtype=np.float64),
        "margin_vis_d": np.array(margin_vis_d, dtype=np.float64),
    }, inputs


def analyze_cohort(
    data: dict,
    arm_order: list[str],
    hybrid_targets: list[str],
    n_boot: int,
    seed: int,
) -> dict:
    w, inv, n_pat = make_boot_weights(data["patient"], n_boot, seed)
    yc, yd = data["yc"], data["yd"]
    chg = yc != yd

    # 1. Compute base arm components
    comp = {}
    for arm in arm_order:
        comp[arm] = compute_arm_components(
            data["arms_c"][arm], data["arms_d"][arm], yc, yd, w, inv, n_pat
        )

    # 2. Hybrid gate sweep (visual-margin disagreement score against +R)
    contra_c = visual_contradiction_score(data["arms_c"]["full"], data["margin_vis_c"])
    contra_d = visual_contradiction_score(data["arms_d"]["full"], data["margin_vis_d"])
    hybrid_sweeps = {}
    best_hybrid_arm_key = {}

    for tgt in hybrid_targets:
        rows = []
        xs_bal, ys_chg = [], []
        for tau, tau_label in TAU_GRID:
            hc, def_c = apply_hybrid_gate(data["arms_c"]["full"], data["arms_c"][tgt], contra_c, tau)
            hd, def_d = apply_hybrid_gate(data["arms_d"]["full"], data["arms_d"][tgt], contra_d, tau)
            c_obj = compute_arm_components(hc, hd, yc, yd, w, inv, n_pat)
            raw = c_obj["raw"]

            dc_pt, dc_b, dc_num, dc_n = boot_ratio(w, inv, n_pat, def_c, np.ones(len(yc), dtype=bool))
            dd_pt, dd_b, dd_num, dd_n = boot_ratio(w, inv, n_pat, def_d, chg)

            net15_pt = float(prevalence_weighted_net_accuracy(raw["acc_c_pt"], raw["acc_chg_pt"], 0.15))
            net15_b = prevalence_weighted_net_accuracy(raw["acc_c_b"], raw["acc_chg_b"], 0.15)
            dca15_5_pt = float(
                vickers_elkin_net_benefit(
                    raw["tp_c_pt"], raw["fp_c_pt"], raw["tp_chg_pt"], raw["fp_chg_pt"], 0.15, 1.0 / 6.0
                )
            )
            dca15_5_b = vickers_elkin_net_benefit(
                raw["tp_c_b"], raw["fp_c_b"], raw["tp_chg_b"], raw["fp_chg_b"], 0.15, 1.0 / 6.0
            )
            rows.append(
                {
                    "tau": None if math.isinf(tau) else float(tau),
                    "tau_label": tau_label,
                    "defer_rate_conc": summarize_boot(dc_pt, dc_b, dc_n, dc_num),
                    "defer_rate_chg": summarize_boot(dd_pt, dd_b, dd_n, dd_num),
                    "metrics": c_obj["summary"],
                    "net_acc_p15": summarize_boot(net15_pt, net15_b),
                    "dca_nb_p15_5to1": summarize_boot(dca15_5_pt, dca15_5_b),
                    "_raw": raw,
                    "_c_obj": c_obj,
                }
            )
            xs_bal.append(raw["bal_c_pt"])
            ys_chg.append(raw["acc_chg_pt"])

        pf_idx = set(pareto_frontier_indices(xs_bal, ys_chg))
        for idx, r in enumerate(rows):
            r["pareto_optimal"] = idx in pf_idx

        # Pick operating point maximizing Net Benefit at p_change=0.15, 5:1 miss ratio (p_t=1/6)
        # among finite tau thresholds (true hybrid points)
        finite_rows = [r for r in rows if r["tau"] is not None]
        best_r = max(finite_rows, key=lambda r: r["dca_nb_p15_5to1"]["point"])
        h_name = f"hybrid_full_to_{tgt}_tau{best_r['tau_label']}"
        best_hybrid_arm_key[tgt] = h_name
        comp[h_name] = best_r["_c_obj"]

        # Strip internal bootstrap arrays before JSON output
        clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
        hybrid_sweeps[f"full_to_{tgt}"] = {
            "fallback_arm": tgt,
            "selected_operating_point": {
                "arm_key": h_name,
                "selection_criterion": "max Vickers-Elkin NB at p_change=0.15, 5:1 miss ratio (p_t=1/6)",
                "tau": best_r["tau"],
                "tau_label": best_r["tau_label"],
                "defer_rate_conc": best_r["defer_rate_conc"],
                "defer_rate_chg": best_r["defer_rate_chg"],
                "conc_bal_acc": best_r["metrics"]["conc_bal_acc"],
                "chg_disc_acc": best_r["metrics"]["chg_disc_acc"],
                "neg_to_pos_sens": best_r["metrics"]["neg_to_pos_sens"],
                "dca_nb_p15_5to1": best_r["dca_nb_p15_5to1"],
            },
            "sweep": clean_rows,
        }

    all_arms = list(arm_order) + [best_hybrid_arm_key[t] for t in hybrid_targets]
    ref_raw = comp["full"]["raw"]

    # 3. Prevalence-weighted Net Accuracy + Break-even prevalence
    net_acc_table = {}
    break_even = {}
    for arm in all_arms:
        raw = comp[arm]["raw"]
        break_even[arm] = break_even_prevalence(
            raw["acc_c_pt"], raw["acc_chg_pt"], ref_raw["acc_c_pt"], ref_raw["acc_chg_pt"]
        )
        per_p = {}
        for pc in P_CHANGES:
            pt = float(prevalence_weighted_net_accuracy(raw["acc_c_pt"], raw["acc_chg_pt"], pc))
            b_arr = prevalence_weighted_net_accuracy(raw["acc_c_b"], raw["acc_chg_b"], pc)
            ref_pt = float(
                prevalence_weighted_net_accuracy(ref_raw["acc_c_pt"], ref_raw["acc_chg_pt"], pc)
            )
            ref_b = prevalence_weighted_net_accuracy(ref_raw["acc_c_b"], ref_raw["acc_chg_b"], pc)
            per_p[f"{pc:.2f}"] = {
                "net_acc": summarize_boot(pt, b_arr),
                "delta_vs_full": summarize_boot(pt - ref_pt, b_arr - ref_b),
            }
        net_acc_table[arm] = per_p

    # 4. Asymmetric miss-cost expected loss & cost reduction vs +R
    asym_table = {}
    for pc in P_CHANGES:
        pc_key = f"{pc:.2f}"
        asym_table[pc_key] = {}
        for ratio in MISS_COST_RATIOS:
            r_key = f"{ratio}:1"
            ref_cost_pt = float(
                asymmetric_expected_cost(
                    1.0 - ref_raw["acc_c_pt"],
                    1.0 - ref_raw["sens_np_pt"],
                    1.0 - ref_raw["sens_pn_pt"],
                    ref_raw["q_np_pt"],
                    pc,
                    float(ratio),
                )
            )
            ref_cost_b = asymmetric_expected_cost(
                1.0 - ref_raw["acc_c_b"],
                1.0 - ref_raw["sens_np_b"],
                1.0 - ref_raw["sens_pn_b"],
                ref_raw["q_np_b"],
                pc,
                float(ratio),
            )
            row = {}
            for arm in all_arms:
                raw = comp[arm]["raw"]
                c_pt = float(
                    asymmetric_expected_cost(
                        1.0 - raw["acc_c_pt"],
                        1.0 - raw["sens_np_pt"],
                        1.0 - raw["sens_pn_pt"],
                        raw["q_np_pt"],
                        pc,
                        float(ratio),
                    )
                )
                c_b = asymmetric_expected_cost(
                    1.0 - raw["acc_c_b"],
                    1.0 - raw["sens_np_b"],
                    1.0 - raw["sens_pn_b"],
                    raw["q_np_b"],
                    pc,
                    float(ratio),
                )
                row[arm] = {
                    "expected_cost": summarize_boot(c_pt, c_b),
                    "cost_reduction_vs_full": summarize_boot(ref_cost_pt - c_pt, ref_cost_b - c_b),
                }
            asym_table[pc_key][r_key] = row

    # 5. Vickers-Elkin DCA Net Benefit
    dca_table = {}
    for pc in P_CHANGES:
        pc_key = f"{pc:.2f}"
        dca_table[pc_key] = {}
        pi_mix_pt = (1.0 - pc) * ref_raw["pi_c_pt"] + pc * ref_raw["pi_chg_pt"]
        pi_mix_b = (1.0 - pc) * ref_raw["pi_c_b"] + pc * ref_raw["pi_chg_b"]
        for p_t, t_label in DCA_THRESHOLDS:
            odds = p_t / (1.0 - p_t)
            nb_all_pt = float(pi_mix_pt - (1.0 - pi_mix_pt) * odds)
            nb_all_b = pi_mix_b - (1.0 - pi_mix_b) * odds
            ref_nb_pt = float(
                vickers_elkin_net_benefit(
                    ref_raw["tp_c_pt"],
                    ref_raw["fp_c_pt"],
                    ref_raw["tp_chg_pt"],
                    ref_raw["fp_chg_pt"],
                    pc,
                    p_t,
                )
            )
            ref_nb_b = vickers_elkin_net_benefit(
                ref_raw["tp_c_b"],
                ref_raw["fp_c_b"],
                ref_raw["tp_chg_b"],
                ref_raw["fp_chg_b"],
                pc,
                p_t,
            )
            arms_dca = {
                "treat_all": summarize_boot(nb_all_pt, nb_all_b),
                "treat_none": {"point": 0.0, "low": 0.0, "high": 0.0},
            }
            for arm in all_arms:
                raw = comp[arm]["raw"]
                nb_pt = float(
                    vickers_elkin_net_benefit(
                        raw["tp_c_pt"], raw["fp_c_pt"], raw["tp_chg_pt"], raw["fp_chg_pt"], pc, p_t
                    )
                )
                nb_b = vickers_elkin_net_benefit(
                    raw["tp_c_b"], raw["fp_c_b"], raw["tp_chg_b"], raw["fp_chg_b"], pc, p_t
                )
                arms_dca[arm] = {
                    "net_benefit": summarize_boot(nb_pt, nb_b),
                    "delta_vs_full": summarize_boot(nb_pt - ref_nb_pt, nb_b - ref_nb_b),
                }
            dca_table[pc_key][t_label] = {"p_t": p_t, "strategies": arms_dca}

    return {
        "n_trials": int(len(yc)),
        "n_patients": int(n_pat),
        "n_changed": int(chg.sum()),
        "n_neg_to_pos": int(((yc == 0) & (yd == 1)).sum()),
        "n_pos_to_neg": int(((yc == 1) & (yd == 0)).sum()),
        "arm_metrics": {a: comp[a]["summary"] for a in all_arms},
        "break_even_prevalence_vs_full": break_even,
        "prevalence_weighted_net_accuracy": net_acc_table,
        "asymmetric_miss_cost": asym_table,
        "vickers_elkin_dca": dca_table,
        "hybrid_gate": hybrid_sweeps,
    }


def make_figure(summary: dict, out_stem: Path) -> list[Path]:
    """Plot publication-quality 2-panel DCA + Hybrid Gate Pareto figure."""
    import matplotlib.pyplot as plt
    from modalens_style import DOUBLE_COL, PALETTE, apply_publication_style, finalize_figure

    apply_publication_style(font_size=8, axes_linewidth=0.8)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.2))

    # Panel (a): Vickers-Elkin DCA on heldout 6q cohort at p_change = 0.20 (shows +R, MIT-2, MIT-3b, MIT-6 27B, Hybrid)
    c6 = summary["cohorts"]["heldout_6q_mit6"]
    dca_p20 = c6["vickers_elkin_dca"]["0.20"]
    pts = [p_t for p_t, _ in DCA_THRESHOLDS]
    t_labels = [lbl for _, lbl in DCA_THRESHOLDS]

    def _nb_series(arm_key: str) -> list[float]:
        out = []
        for lbl in t_labels:
            s = dca_p20[lbl]["strategies"][arm_key]
            out.append(s["net_benefit"]["point"] if "net_benefit" in s else s["point"])
        return out

    h6_key = c6["hybrid_gate"]["full_to_mit6_27b"]["selected_operating_point"]["arm_key"]
    h6_tau = c6["hybrid_gate"]["full_to_mit6_27b"]["selected_operating_point"]["tau_label"]

    ax1.plot(pts, _nb_series("treat_all"), ls=":", color="#999999", lw=1.0, label="Treat all")
    ax1.axhline(0.0, ls="-", color="#CCCCCC", lw=0.8, label="Treat none")
    ax1.plot(pts, _nb_series("full"), color=PALETTE["warm"], lw=1.4, ls="--", marker="s", ms=3.2, label="+R (baseline)")
    ax1.plot(pts, _nb_series("mit2_fallback"), color=PALETTE["mute"], lw=1.2, ls="-.", marker="^", ms=3.0, label="MIT-2 (indication)")
    ax1.plot(pts, _nb_series("mit3b"), color=PALETTE["lite"], lw=1.4, marker="v", ms=3.2, label="MIT-3b (describe-first)")
    ax1.plot(pts, _nb_series("mit6_27b"), color=PALETTE["mid"], lw=1.6, marker="o", ms=3.4, label="MIT-6 (27B LoRA)")
    ax1.plot(
        pts,
        _nb_series(h6_key),
        color=PALETTE["deep"],
        lw=2.0,
        marker="D",
        ms=3.6,
        label=f"Hybrid (+R->MIT-6, tau={h6_tau})",
    )
    ax1.set_title(r"(a) Decision Curve Analysis ($p_{\mathrm{change}} = 0.20$, 6q held-out)", pad=6)
    ax1.set_xlabel(r"Threshold probability $p_t$ (harm-to-benefit odds)")
    ax1.set_ylabel("Vickers-Elkin Net Benefit")
    ax1.set_xlim(0.04, 0.51)
    ax1.set_ylim(-0.02, 0.30)
    ax1.grid(True, color=PALETTE["grid"], lw=0.5)
    ax1.legend(loc="upper right", fontsize=6.5, handlelength=2.0)

    # Panel (b): Confidence-Calibrated Hybrid Gate Pareto Frontier (Concordant Bal. Acc vs Discordant Acc)
    # Plot BOTH primary 13q (+R -> MIT-3b) and held-out 6q (+R -> MIT-6 27B)
    sw13 = summary["cohorts"]["primary_13q"]["hybrid_gate"]["full_to_mit3b"]["sweep"]
    sw6 = c6["hybrid_gate"]["full_to_mit6_27b"]["sweep"]

    x13 = [100.0 * r["metrics"]["conc_bal_acc"]["point"] for r in sw13]
    y13 = [100.0 * r["metrics"]["chg_disc_acc"]["point"] for r in sw13]
    x6 = [100.0 * r["metrics"]["conc_bal_acc"]["point"] for r in sw6]
    y6 = [100.0 * r["metrics"]["chg_disc_acc"]["point"] for r in sw6]

    ax2.plot(x13, y13, color=PALETTE["mid"], lw=1.4, ls="-", marker="o", ms=3.0, label="Hybrid +R->MIT-3b (13q, 41.6k)")
    ax2.plot(x6, y6, color=PALETTE["deep"], lw=1.8, ls="-", marker="D", ms=3.4, label="Hybrid +R->MIT-6 27B (6q, 3.6k)")

    # Mark static reference points on 6q
    offsets = {
        "full": (-3.8, -2.0),
        "no_report": (0.5, 1.1),
        "mit2_fallback": (0.6, -1.5),
        "mit3b": (0.6, -1.8),
        "mit6_27b": (-4.2, 1.6),
    }
    for arm_key, lbl, col, mk in [
        ("full", "+R (6q)", PALETTE["warm"], "s"),
        ("no_report", "-R", "#555555", "x"),
        ("mit2_fallback", "MIT-2", PALETTE["mute"], "^"),
        ("mit3b", "MIT-3b", PALETTE["lite"], "v"),
        ("mit6_27b", "MIT-6 27B", "#1B7837", "*"),
    ]:
        m = c6["arm_metrics"][arm_key]
        bx, by = 100.0 * m["conc_bal_acc"]["point"], 100.0 * m["chg_disc_acc"]["point"]
        ax2.scatter([bx], [by], color=col, marker=mk, s=52 if mk == "*" else 42, zorder=5)
        dx, dy = offsets[arm_key]
        ax2.annotate(lbl, (bx, by), xytext=(bx + dx, by + dy), fontsize=6.4, color=col, fontweight="bold")

    # Annotate tau=0 and selected tau on 6q curve
    for r in sw6:
        if r["tau_label"] in ("0.0", h6_tau):
            bx = 100.0 * r["metrics"]["conc_bal_acc"]["point"]
            by = 100.0 * r["metrics"]["chg_disc_acc"]["point"]
            dx, dy = (-4.2, 2.0) if r["tau_label"] == "0.0" else (-4.8, -2.5)
            ax2.annotate(
                f"tau={r['tau_label']}",
                (bx, by),
                xytext=(bx + dx, by + dy),
                fontsize=6.2,
                color=PALETTE["deep"],
                arrowprops={"arrowstyle": "->", "lw": 0.6, "color": PALETTE["deep"]},
            )

    ax2.set_title(r"(b) Hybrid Gate Pareto Frontier (visual-margin $\tau$)", pad=6)
    ax2.set_xlabel("Concordant balanced accuracy (%)")
    ax2.set_ylabel("Label-changed discordant accuracy (%)")
    ax2.set_xlim(60, 82)
    ax2.set_ylim(22, 56)
    ax2.grid(True, color=PALETTE["grid"], lw=0.5)
    ax2.legend(loc="lower left", fontsize=6.5)

    return finalize_figure(fig, out_stem, dpi=300, pad=0.6)


def render_latex_table(summary: dict) -> str:
    c6 = summary["cohorts"]["heldout_6q_mit6"]
    h6 = c6["hybrid_gate"]["full_to_mit6_27b"]["selected_operating_point"]["arm_key"]
    rows_spec = [
        ("full", "+R (baseline)"),
        ("no_report", "-R (image-only)"),
        ("mit2_fallback", "MIT-2 (indication)"),
        ("mit3b", "MIT-3b (describe-first)"),
        ("mit6_4b", "MIT-6 (MedGemma-4B)"),
        ("mit6_27b", "MIT-6 (MedGemma-27B)"),
        (h6, f"Hybrid (+R -> MIT-6 27B, tau={c6['hybrid_gate']['full_to_mit6_27b']['selected_operating_point']['tau_label']})"),
    ]
    lines = [
        "% Auto-generated by scripts/run_wave6_cpu_dca.py",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Conc. Bal. Acc & Chg. Disc. Acc & Net Acc ($p=0.15$) & DCA NB ($p=0.15$, 5:1) & Break-even $p^*$ \\\\",
        "\\midrule",
    ]
    for key, label in rows_spec:
        m = c6["arm_metrics"][key]
        na = c6["prevalence_weighted_net_accuracy"][key]["0.15"]["net_acc"]["point"]
        nb = c6["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"][key]["net_benefit"]["point"]
        be = c6["break_even_prevalence_vs_full"][key]
        be_s = "ref" if key == "full" else (f"{100*be:.1f}\\%" if be is not None else "n/a")
        lines.append(
            f"{label} & {100*m['conc_bal_acc']['point']:.2f}\\% & {100*m['chg_disc_acc']['point']:.2f}\\% "
            f"& {100*na:.2f}\\% & {nb:.4f} & {be_s} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=WORK_RUNS / "wave6" / "g4_dca_hybrid",
                    help="where summary.json is written")
    ap.add_argument("--figures-dir", type=Path, default=WORK_FIGS,
                    help="where the figure files are written")
    ap.add_argument("--no-figure", action="store_true", help="skip the figure (no matplotlib needed)")
    args = ap.parse_args()
    if args.write_record and args.no_figure:
        ap.error("--write-record needs the figure; drop --no-figure")
    started = datetime.now(timezone.utc)

    primary, inputs_13 = load_cohort_primary_13q()
    heldout, inputs_6 = load_cohort_heldout_6q(primary)

    res_13 = analyze_cohort(
        primary,
        arm_order=["full", "no_report", "mit2_fallback", "mit3b"],
        hybrid_targets=["mit3b", "no_report"],
        n_boot=args.n_boot,
        seed=args.seed,
    )
    res_6 = analyze_cohort(
        heldout,
        arm_order=["full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b"],
        hybrid_targets=["mit6_27b", "mit3b"],
        n_boot=args.n_boot,
        seed=args.seed,
    )

    summary = sanitize_json(
        {
            "experiment": "Wave 6 G4: Clinical Prevalence-Weighted Net Benefit, Vickers-Elkin DCA, and Hybrid Gate",
            "n_boot": args.n_boot,
            "seed": args.seed,
            "p_change_grid": P_CHANGES,
            "miss_cost_ratios": MISS_COST_RATIOS,
            "dca_thresholds": [{"p_t": p_t, "label": lbl} for p_t, lbl in DCA_THRESHOLDS],
            "cohorts": {
                "primary_13q": res_13,
                "heldout_6q_mit6": res_6,
            },
            "swapped_image_label": "asked finding's label of the swapped study (modalens.datasets.mimic_cxr.substitute_asked_label), from the pairs file and the manifest label column",
            "limitations": [
                "Prevalence-weighted mixtures reweight empirical concordant and label-changed discordant strata rather than sampling a prospective longitudinal deployment cohort.",
                "MIT-2 falls back to +R on the 1,989/41,587 trials whose MIMIC-CXR report lacks a parseable Indication/History section so all arms cover identical trials.",
            ],
        }
    )

    # Verify strict RFC-8259 serialization
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"

    work_out = args.out_dir
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(summary_text, encoding="utf-8")

    fig_paths = [] if args.no_figure else make_figure(summary, args.figures_dir / "wave6_dca_pareto")
    print("Wrote figures:", [str(p) for p in fig_paths])

    # Print concise headline metrics
    for cname in ("primary_13q", "heldout_6q_mit6"):
        c = summary["cohorts"][cname]
        print(f"=== {cname} (n={c['n_trials']}, pat={c['n_patients']}, chg={c['n_changed']}) ===")
        for arm, m in c["arm_metrics"].items():
            na15 = c["prevalence_weighted_net_accuracy"][arm]["0.15"]["net_acc"]["point"]
            nb15 = c["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"][arm]["net_benefit"]["point"]
            be = c["break_even_prevalence_vs_full"][arm]
            print(
                f"  {arm:32s}: conc_bal={100*m['conc_bal_acc']['point']:5.2f}%, "
                f"chg_disc={100*m['chg_disc_acc']['point']:5.2f}%, "
                f"n2p={100*m['neg_to_pos_sens']['point']:5.2f}%, "
                f"NetAcc(0.15)={100*na15:5.2f}%, DCA_NB(0.15,5:1)={nb15:.4f}, break_even={be}"
            )

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-w6-g4-dca-hybrid-{git_commit[:8]}-seed{args.seed}"
        rec_dir = ROOT / "results" / "mimic-cxr" / run_id
        (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)
        (rec_dir / "figures").mkdir(parents=True, exist_ok=True)

        art_summary = rec_dir / "metrics" / "summary.json"
        art_summary.write_text(summary_text, encoding="utf-8")
        art_tex = rec_dir / "metrics" / "tables.tex"
        art_tex.write_text(render_latex_table(summary), encoding="utf-8")

        rec_figs = []
        for fp in fig_paths:
            dst = rec_dir / "figures" / fp.name
            shutil.copy2(fp, dst)
            rec_figs.append(dst)

        env_lines = [
            f"python={sys.version.split()[0]}",
            f"numpy={np.__version__}",
            f"git_commit={git_commit}",
        ]
        (rec_dir / "environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

        # Hash input manifests (never emit raw paths containing sensitive IDs)
        in_lines = [f"{sha256_file(p)}  {p.relative_to(WORK_RUNS)}" for p in sorted(set(inputs_13 + inputs_6))]
        (rec_dir / "inputs.sha256").write_text("\n".join(in_lines) + "\n", encoding="utf-8")

        src_run = json.loads(REF_RUN_JSON.read_text())
        artifacts = [
            {
                "name": "metrics/summary.json",
                "path": str(art_summary.relative_to(ROOT)),
                "sha256": sha256_file(art_summary),
                "size_bytes": art_summary.stat().st_size,
                "committed": True,
            },
            {
                "name": "metrics/tables.tex",
                "path": str(art_tex.relative_to(ROOT)),
                "sha256": sha256_file(art_tex),
                "size_bytes": art_tex.stat().st_size,
                "committed": True,
            },
            {
                "name": "inputs.sha256",
                "path": str((rec_dir / "inputs.sha256").relative_to(ROOT)),
                "sha256": sha256_file(rec_dir / "inputs.sha256"),
                "size_bytes": (rec_dir / "inputs.sha256").stat().st_size,
                "committed": True,
            },
        ]
        for rf in rec_figs:
            artifacts.append(
                {
                    "name": f"figures/{rf.name}",
                    "path": str(rf.relative_to(ROOT)),
                    "sha256": sha256_file(rf),
                    "size_bytes": rf.stat().st_size,
                    "committed": True,
                }
            )

        c13 = summary["cohorts"]["primary_13q"]
        c6 = summary["cohorts"]["heldout_6q_mit6"]
        h13_k = c13["hybrid_gate"]["full_to_mit3b"]["selected_operating_point"]["arm_key"]
        h6_k = c6["hybrid_gate"]["full_to_mit6_27b"]["selected_operating_point"]["arm_key"]

        record = sanitize_json(
            {
                "schema_version": 1,
                "run_id": run_id,
                "status": "completed",
                "task": "Wave 6 G4: Clinical prevalence-weighted Net Accuracy, Vickers-Elkin DCA, and visual-margin hybrid gate Pareto frontier",
                "started_at": started.isoformat(),
                "finished_at": finished.isoformat(),
                "git_commit": git_commit,
                "command": ["python3", "scripts/run_wave6_cpu_dca.py", "--write-record"],
                "model": src_run["model"],
                "method": {
                    "readout": "generated_and_visual_margin_gate",
                    "lens_checkpoint": None,
                    "lens_checkpoint_sha256": None,
                    "prompt_version": "wave6-g4-dca-hybrid-v1",
                    "answer_labels": ["yes", "no"],
                },
                "dataset": src_run["dataset"],
                "environment": {
                    "hardware": "ORCD CPU",
                    "gpu_ids": [],
                    "capture_file": "environment.txt",
                    "capture_sha256": sha256_file(rec_dir / "environment.txt"),
                },
                "artifacts": artifacts,
                "metrics": {
                    "p13_full_dca_nb_p15_5to1": c13["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"]["full"]["net_benefit"]["point"],
                    "p13_mit3b_dca_nb_p15_5to1": c13["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"]["mit3b"]["net_benefit"]["point"],
                    "p13_hybrid_dca_nb_p15_5to1": c13["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"][h13_k]["net_benefit"]["point"],
                    "h6_full_dca_nb_p15_5to1": c6["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"]["full"]["net_benefit"]["point"],
                    "h6_mit6_27b_dca_nb_p15_5to1": c6["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"]["mit6_27b"]["net_benefit"]["point"],
                    "h6_hybrid_dca_nb_p15_5to1": c6["vickers_elkin_dca"]["0.15"]["0.1667 (5:1)"]["strategies"][h6_k]["net_benefit"]["point"],
                    "h6_hybrid_conc_bal_acc": c6["arm_metrics"][h6_k]["conc_bal_acc"]["point"],
                    "h6_hybrid_chg_disc_acc": c6["arm_metrics"][h6_k]["chg_disc_acc"]["point"],
                },
                "limitations": summary["limitations"],
            }
        )
        errs = schema_errors(record)
        assert not errs, f"Schema errors: {errs}"
        (rec_dir / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        chk_targets = ["run.json", "environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex"] + [
            f"figures/{rf.name}" for rf in rec_figs
        ]
        chk_lines = [f"{sha256_file(rec_dir / rel)}  {rel}" for rel in chk_targets]
        (rec_dir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
        print(f"Wrote schema-valid record: {rec_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
