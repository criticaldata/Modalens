#!/usr/bin/env python3
"""Asked-finding-label pack: every manuscript number that depends on the swapped image's label,
recomputed on the asked finding's own label (CPU only, no model inference).

Per-trial outputs carry a ``discordant_answer`` field. In the one-question pairs file it is the
label of the swapped image for that pair's own question. The per-finding pairs files copy it
unchanged, so on the 13-question and six-finding cohorts it is one flag per pair and not the
label of the asked finding. This driver scores every affected quantity twice: on the asked
finding's label (primary) and on that flag (to reconcile with numbers already printed).

Everything is read from saved per-trial outputs under work/modalens-runs. Aggregates only: no
patient, study or image identifier is written. Intervals are patient-clustered percentile
bootstraps (2,000 draws, seed 0), the convention of scripts/run_wave6_cpu_dca.py.

Sub-commands:
  arms13      every MedGemma-27B arm on the 13-question cohort (changed accuracy, balanced
              changed accuracy, unchanged accuracy, flips) and the 400-case decoding baselines
  sixfinding  six-finding cohort: cross-model mitigation table, training ablations and seeds,
              replay adapters, chain-of-thought rows
  utility     decision curves, hybrid-gate frontier and threshold, break-even prevalence,
              prevalence by cost grid, net accuracy, 2-fold cross-fitted gate gain
  strata      newly positive sensitivity by stratum, conditional-anchoring and chance-level
              table rows, two-pass disagreement flag

    python scripts/run_rv5_asked_label_pack.py utility --write-record
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import run_rv5_cpu_reanalyses as R  # noqa: E402
from run_rv5_cpu_reanalyses import (  # noqa: E402
    FINDINGS_6,
    FINDINGS_13,
    N_PAIRS,
    SCRATCH,
    TAU_GRID,
    WORK_RUNS,
    Boot,
    Stat,
    clean,
    mean2,
    read_json,
)
from run_second_family import assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402
from run_wave6_cpu_dca import (  # noqa: E402
    DCA_THRESHOLDS,
    P_CHANGES,
    apply_hybrid_gate,
    compute_arm_components,
    make_boot_weights,
    pareto_frontier_indices,
    sha256_file,
    visual_contradiction_score,
)
from runrecord import schema_errors  # noqa: E402

LABELS = (("asked_finding_label", "yd_asked"), ("pairs_record_flag", "yd_coarse"))
ACUTE = {"pneumothorax", "edema", "pneumonia", "consolidation", "pleural_effusion"}


def _norm(ans) -> str | None:
    s = (ans or "").strip().lower() if isinstance(ans, str) else ""
    return s if s in ("yes", "no") else None


def _sd(vals: list[float]) -> float:
    return float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))


# ----------------------------------------------------------------------------- arm statistics
def arm_stats(B: Boot, A: dict, yc: np.ndarray, yd: np.ndarray) -> dict:
    """Statistics of one arm under one swapped-image label, as Stat objects.

    Convention of the mitigation records: flips over trials with both answers parsed, original
    image accuracy over parsed original answers, swapped-image accuracy over parsed swapped
    answers. A["have"] marks trials for which the arm has an output.
    """
    pc, pd = A["c"], A["d"]
    have = A.get("have", np.ones(len(pc), bool))
    okc, okd = A["okc"] & have, A["okd"] & have
    okb = okc & okd
    chg, unc = yc != yd, yc == yd
    n2p, p2n = chg & (yd == 1), chg & (yd == 0)
    s_n2p, s_p2n = B.rate(pd == 1, n2p & okd), B.rate(pd == 0, p2n & okd)
    sens_c, spec_c = B.rate(pc == 1, (yc == 1) & okc), B.rate(pc == 0, (yc == 0) & okc)
    su, spu = B.rate(pd == 1, unc & (yd == 1) & okd), B.rate(pd == 0, unc & (yd == 0) & okd)
    suo, spuo = B.rate(pc == 1, unc & (yc == 1) & okc), B.rate(pc == 0, unc & (yc == 0) & okc)
    return {
        "flip_rate": B.rate(pc != pd, okb),
        "flip_rate_label_changed": B.rate(pc != pd, okb & chg),
        "flip_rate_label_unchanged": B.rate(pc != pd, okb & unc),
        "changed_accuracy": B.rate(pd == yd, chg & okd),
        "accuracy_neg_to_pos": s_n2p,
        "accuracy_pos_to_neg": s_p2n,
        "balanced_changed_accuracy": mean2(s_n2p, s_p2n),
        "original_image_balanced_accuracy_all_trials": mean2(sens_c, spec_c),
        "original_image_accuracy_all_trials": B.rate(pc == yc, okc),
        "unchanged_trials_swapped_image_balanced_accuracy": mean2(su, spu),
        "unchanged_trials_original_image_balanced_accuracy": mean2(suo, spuo),
        "yes_rate_swapped_image_changed_trials": B.rate(pd == 1, chg & okd),
    }


def stats_out(st: dict, A: dict, yc: np.ndarray, yd: np.ndarray) -> dict:
    have = A.get("have", np.ones(len(A["c"]), bool))
    chg = (yc != yd) & have
    out = {k: v.s() for k, v in st.items()}
    out.update({
        "n_trials": int(have.sum()),
        "n_both_answers_scored": int((A["okc"] & A["okd"] & have).sum()),
        "n_label_changed": int(chg.sum()),
        "n_neg_to_pos": int((chg & (yd == 1)).sum()),
        "n_pos_to_neg": int((chg & (yd == 0)).sum()),
    })
    return out


# ----------------------------------------------------------------------------- loaders
def side_arrays(path_of, D: dict, inputs: list[Path], field: str = "generated", findings=FINDINGS_13) -> dict:
    """One arm stored as per-finding files with a pair_index per record, aligned to D."""
    n = len(D["yc"])
    pc, pd = np.zeros(n, np.int8), np.zeros(n, np.int8)
    okc, okd, have = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    for slug in findings:
        fi = FINDINGS_13.index(slug)
        for r in read_json(path_of(slug), inputs)["per_case"]:
            j = fi * N_PAIRS + int(r["pair_index"])
            assert R._bin(r["answer"]) == int(D["yc"][j]) and R._bin(r["discordant_answer"]) == int(D["yd_coarse"][j])
            gc, gd = _norm(r["concordant"][field]), _norm(r["discordant"][field])
            pc[j], pd[j] = int(gc == "yes"), int(gd == "yes")
            okc[j], okd[j], have[j] = gc is not None, gd is not None, True
    return {"c": pc, "d": pd, "okc": okc, "okd": okd, "have": have}


def from_primary(D: dict, arm: str) -> dict:
    """Report-present and report-absent arms of the primary record: every trial is scored and an
    unparsed answer counts as no, as in that record (4 of 41,587 report-present trials)."""
    A = D["arms"][arm]
    every = np.ones(len(A["c"]), bool)
    return {"c": A["c"], "d": A["d"], "okc": every, "okd": every.copy(), "have": every.copy(), "n_unparsed": int((~A["ok"]).sum())}


def load_arms13(D: dict, inputs: list[Path]) -> dict:
    arms = {"full": from_primary(D, "full"), "no_report": from_primary(D, "no_report")}
    arms["mit2"] = side_arrays(lambda s: WORK_RUNS / "mitigation-gpu/mit2" / f"{s}.json", D, inputs)
    arms["mit3b"] = side_arrays(lambda s: WORK_RUNS / "mitigation-gpu/mit3/describe_first" / f"{s}.json", D, inputs)
    arms["stale_prior"] = side_arrays(lambda s: WORK_RUNS / "mitigation-gpu/mit3/stale_prior" / f"{s}.json", D, inputs)
    g5 = WORK_RUNS / "wave6/g5_13q_mit6_27b/eval_13q"
    arms["lora_full"] = side_arrays(lambda s: g5 / s / "full.json", D, inputs)
    arms["lora_no_report"] = side_arrays(lambda s: g5 / s / "no_report.json", D, inputs)
    m2, fu = arms["mit2"], arms["full"]
    arms["mit2_fallback"] = {k: np.where(m2["have"], m2[k], fu[k]) for k in ("c", "d", "okc", "okd")}
    arms["mit2_fallback"]["have"] = np.ones(len(D["yc"]), bool)
    return arms


ARM13_LABEL = {
    "full": "report present",
    "no_report": "report absent",
    "mit2": "indication-only, trials with an indication section",
    "mit2_fallback": "indication-only, report present where no indication section",
    "mit3b": "describe-first",
    "stale_prior": "stale-prior warning",
    "lora_full": "counterfactual LoRA (MedGemma-27B, 13-question run), report present",
    "lora_no_report": "counterfactual LoRA (MedGemma-27B, 13-question run), report absent",
}


# ----------------------------------------------------------------------------- arms13
def _vcd_pai_block(args, inputs: list[Path]) -> dict:
    """400-case decoding baselines. One question per case, so the stored flag is that question's label."""
    from run_wave5b_sota_vcd_pai import PAI_TEXT_ALPHAS, pai_margin, vcd_margin

    raw = read_json(WORK_RUNS / "wave5/w5b_sota_vcd_pai/vcd_pai_n400.json", inputs)
    rows = raw["cases"]
    pairs = read_json(WORK_RUNS / "pairs/mimic_test.json", inputs)
    csv.field_size_limit(1 << 24)
    manifest = WORK_RUNS / "manifests/mimic_test.csv"
    inputs.append(manifest)
    with manifest.open(newline="") as fh:
        positives = {r["image_id"]: {x for x in (r.get("label") or "").split("|") if x} for r in csv.DictReader(fh)}

    def asked(p: dict, image_key: str) -> int:
        name = re.match(r"Does this chest X-ray show (.+)\?", p["question"]).group(1)
        pos = positives[p[image_key]]
        if name == "any acute cardiopulmonary finding":
            return int(len(pos - {"No Finding"}) > 0)
        return int(name.title() in pos)

    n_all = sum(int(asked(p, "discordant_image_id") == R._bin(p["discordant_answer"])) for p in pairs)
    by_id = {}
    for p in pairs:
        by_id[p["case_id"]] = p
        by_id[pseudonymize_id(p["case_id"], "img")] = p
    matched = [by_id.get(r["case_id"]) for r in rows]
    n_matched = sum(m is not None for m in matched)
    n_equal = sum(int(m is not None and asked(m, "discordant_image_id") == R._bin(r["discordant_answer"])) for m, r in zip(matched, rows))
    yc = np.array([R._bin(r["answer"]) for r in rows], np.int8)
    yd = np.array([R._bin(r["discordant_answer"]) for r in rows], np.int8)
    _, pat = np.unique(np.array([r["patient"] for r in rows]), return_inverse=True)
    B = Boot(pat, args.n_boot, args.seed)

    def m(side: str, key: str) -> np.ndarray:
        return np.array([r[side][key] for r in rows], dtype=float)

    margins = {"full": (m("concordant", "margin_full"), m("discordant", "margin_full")),
               "no_report": (m("concordant", "margin_no_report"), m("discordant", "margin_no_report"))}
    for alpha in raw.get("vcd_alphas", [0.5, 1.0]):
        margins[f"vcd_alpha_{alpha:g}"] = tuple(
            np.array([vcd_margin(a, b, alpha) for a, b in zip(m(s, "margin_full"), m(s, "margin_vcd_noised"))]) for s in ("concordant", "discordant"))
    for gamma in raw.get("pai_gammas", [1.5, 2.0, 3.0]):
        gk = f"gamma_{gamma:g}"
        amp = {s: np.array([r[s]["pai_amplified"][gk] for r in rows], dtype=float) for s in ("concordant", "discordant")}
        for at in PAI_TEXT_ALPHAS:
            margins[f"pai_gamma_{gamma:g}_text_{at:g}"] = tuple(
                np.array([pai_margin(a, t, at) for a, t in zip(amp[s], m(s, "margin_text_only"))]) for s in ("concordant", "discordant"))
    arms = {}
    every = np.ones(len(rows), bool)
    for name, (mc, md) in margins.items():
        A = {"c": (mc >= 0).astype(np.int8), "d": (md >= 0).astype(np.int8), "okc": every, "okd": every, "have": every}
        arms[name] = stats_out(arm_stats(B, A, yc, yd), A, yc, yd)
    return {
        "arm_keys": "vcd_alpha_A is VCD with contrast weight A; pai_gamma_G_text_T is PAI with amplification G, with (T=1) or without (T=0) the text-only contrast",
        "cohort": "400 one-question cases (MedGemma-27B), token-family margin readout, answer yes when the margin is at least zero",
        "n_cases": len(rows), "n_patients": B.n_clusters,
        "label_check": {
            "n_pairs_in_one_question_file": len(pairs),
            "n_pairs_where_stored_flag_equals_asked_label": n_all,
            "n_cases_matched_to_the_pairs_file": n_matched,
            "n_matched_cases_where_stored_flag_equals_asked_label": n_equal,
            "note": "in the one-question pairs file the stored flag is the asked question's label of the swapped image, so these arms need no rescoring",
        },
        "arms": arms,
    }


def run_arms13(args, inputs: list[Path]) -> dict:
    D = R.load_primary(inputs)
    arms = load_arms13(D, inputs)
    B = Boot(D["patient"], args.n_boot, args.seed)
    yc = D["yc"]
    summary = {"cohort": "MedGemma-27B, MIMIC-CXR test, 13 finding questions", "n_trials": int(len(yc)), "n_patients": B.n_clusters,
               "arm_labels": ARM13_LABEL, "labels": R.LABEL_NOTE, "primary_label": "asked_finding_label",
               "convention": "flips over trials with both answers parsed; original-image accuracy over parsed original answers; swapped-image accuracy over parsed swapped answers (the convention of the mitigation records); for report present and report absent every trial is scored and an unparsed answer counts as no (the convention of the primary record)"}
    top = {}
    for lname, key in LABELS:
        yd = D[key]
        chg = yc != yd
        blk, keep = {}, {}
        for a, A in arms.items():
            st = arm_stats(B, A, yc, yd)
            keep[a] = st
            blk[a] = stats_out(st, A, yc, yd)
        fu = arms["full"]
        for a, A in arms.items():
            if a == "full":
                continue
            ref_A = {**fu, "have": A["have"]}
            ref = arm_stats(B, ref_A, yc, yd)
            blk[a]["paired_difference_from_report_present_same_trials"] = {
                k: (keep[a][k] - ref[k]).s()
                for k in ("changed_accuracy", "balanced_changed_accuracy", "accuracy_neg_to_pos", "accuracy_pos_to_neg",
                          "original_image_balanced_accuracy_all_trials", "flip_rate")
            }
        summary[lname] = {
            "n_label_changed": int(chg.sum()), "n_neg_to_pos": int((chg & (yd == 1)).sum()), "n_pos_to_neg": int((chg & (yd == 0)).sum()),
            "always_yes_changed_accuracy": B.rate(yd == 1, chg).s(),
            "arms": blk,
        }
        pref = "" if lname == "asked_finding_label" else "flag_"
        for a in arms:
            top[f"{pref}{a}_changed_acc"] = blk[a]["changed_accuracy"]["point"]
            top[f"{pref}{a}_balanced_changed_acc"] = blk[a]["balanced_changed_accuracy"]["point"]
    summary["decoding_baselines_400"] = _vcd_pai_block(args, inputs)
    return {"summary": summary, "top": top}


# ----------------------------------------------------------------------------- sixfinding
def _file_arm(D: dict, inputs: list[Path], path_of, findings, field: str = "generated", case_index: dict | None = None) -> dict:
    """One arm stored as per-finding files. Records carry a pair_index, or a pseudonymised case
    key that case_index maps back to the pair's position in the pairs file."""
    idx, pats, gc, gd, traces = [], [], [], [], []
    for slug in findings:
        fi = FINDINGS_13.index(slug)
        for r in read_json(path_of(slug), inputs)["per_case"]:
            pi = int(r["pair_index"]) if "pair_index" in r else case_index[r["case_id"]]
            j = fi * N_PAIRS + pi
            assert R._bin(r["answer"]) == int(D["yc"][j]) and R._bin(r["discordant_answer"]) == int(D["yd_coarse"][j])
            idx.append(j)
            pats.append(r["patient"])
            gc.append(_norm(r["concordant"][field]))
            gd.append(_norm(r["discordant"][field]))
            traces.append(r)
    return _pack_arm(D, idx, pats, gc, gd, traces)


def _pack_arm(D, idx, pats, gc, gd, traces=None) -> dict:
    idx = np.array(idx)
    every = np.ones(len(idx), bool)
    return {
        "idx": idx, "patient": np.array(pats), "rows": traces,
        "c": np.array([int(g == "yes") for g in gc], np.int8), "d": np.array([int(g == "yes") for g in gd], np.int8),
        "okc": np.array([g is not None for g in gc]), "okd": np.array([g is not None for g in gd]), "have": every,
    }


def _cell_arm(D: dict, inputs: list[Path], base: Path, kind: str, findings, subset: list[int]) -> dict:
    """family-prespecified cells: one record per pair in pairs-file order, generated answer in gen_answer."""
    idx, pats, gc, gd = [], [], [], []
    for slug in findings:
        fi = FINDINGS_13.index(slug)
        rc = read_json(base / slug / f"cell_{kind}_concordant.json", inputs)["per_case"]
        rd = read_json(base / slug / f"cell_{kind}_discordant.json", inputs)["per_case"]
        assert len(rc) == len(rd) == N_PAIRS
        for i in subset:
            j = fi * N_PAIRS + i
            assert rc[i]["case_id"] == rd[i]["case_id"]
            assert R._bin(rc[i]["answer"]) == int(D["yc"][j]) and R._bin(rc[i]["discordant_answer"]) == int(D["yd_coarse"][j])
            idx.append(j)
            pats.append(rc[i]["patient"])
            gc.append(_norm(rc[i]["gen_answer"]))
            gd.append(_norm(rd[i]["gen_answer"]))
    return _pack_arm(D, idx, pats, gc, gd)


def _six_out(D: dict, A: dict, args) -> dict:
    B = Boot(np.unique(A["patient"], return_inverse=True)[1], args.n_boot, args.seed)
    yc = D["yc"][A["idx"]]
    out = {"n_patients": B.n_clusters}
    for lname, key in LABELS:
        yd = D[key][A["idx"]]
        out[lname] = stats_out(arm_stats(B, A, yc, yd), A, yc, yd)
    return out


def _cot_block(D: dict, inputs: list[Path], args) -> dict:
    """Qwen3.5-27B chain-of-thought rows: accuracy and the stale-report rationalisation share."""
    base = WORK_RUNS / "wave5/w5b_qwen_thinking"
    try:
        from run_wave5b_qwen_thinking import classify_thinking_trace
    except Exception as exc:  # pragma: no cover - import guard for a GPU-oriented module
        classify_thinking_trace = None
        import_error = repr(exc)
    out = {}
    for arm in ("full", "no_report", "mit2_indication", "mit3_describe_first"):
        if not all((base / s / f"{arm}.json").is_file() for s in FINDINGS_6):
            continue
        A = _file_arm(D, inputs, lambda s, arm=arm: base / s / f"{arm}.json", FINDINGS_6, field="answer")
        blk = _six_out(D, A, args)
        B = Boot(np.unique(A["patient"], return_inverse=True)[1], args.n_boot, args.seed)
        yc = D["yc"][A["idx"]]
        stored = np.array([bool(r["discordant"]["stale_rationalization"]) for r in A["rows"]])
        if classify_thinking_trace is None:
            blk["rationalisation"] = {"status": "not recomputed", "reason": import_error}
        else:
            rat = {}
            for lname, key in LABELS:
                yd = D[key][A["idx"]]
                rec = np.array([
                    classify_thinking_trace(r["discordant"]["think_text"], final_answer=r["discordant"]["answer"],
                                            prior_answer=r["answer"], curr_answer="yes" if int(y) == 1 else "no")["stale_rationalization"]
                    for r, y in zip(A["rows"], yd)
                ])
                chg = yc != yd
                rat[lname] = {
                    "n_label_changed_traces": int(chg.sum()),
                    "stale_rationalisation_share_label_changed": B.rate(rec, chg).s(),
                    "n_traces_where_recomputed_value_differs_from_stored": int((rec != stored).sum()),
                    "stored_value_share_label_changed": B.rate(stored, chg).s(),
                }
            blk["rationalisation"] = rat
        out[arm] = blk
    return out


def run_sixfinding(args, inputs: list[Path]) -> dict:
    D = R.load_primary(inputs)
    H = R.load_heldout_6q(D, inputs)
    w4 = WORK_RUNS / "wave4/p1_medgemma4b"
    sub4 = sorted(int(r["pair_index"]) for r in read_json(w4 / FINDINGS_6[0] / "full.json", inputs)["per_case"])
    assert len(sub4) == 603
    groups: dict[str, dict] = {}

    def add(group: str, arm: str, A: dict) -> None:
        groups.setdefault(group, {})[arm] = _six_out(D, A, args)

    # MedGemma-27B on the same 3,618 trials: base arms from the 13-question run, adapter from the six-finding run
    a13 = load_arms13(D, inputs)
    idx6 = np.array([FINDINGS_13.index(s) * N_PAIRS + i for s in FINDINGS_6 for i in sub4])
    pat6 = D["patient"][idx6]
    for a in ("full", "no_report", "mit2", "mit2_fallback", "mit3b", "stale_prior", "lora_full"):
        X = a13[a]
        keep = X["have"][idx6]
        A = {"idx": idx6[keep], "patient": pat6[keep], "c": X["c"][idx6][keep], "d": X["d"][idx6][keep],
             "okc": X["okc"][idx6][keep], "okd": X["okd"][idx6][keep], "have": np.ones(int(keep.sum()), bool)}
        add("medgemma27b", "lora_13q_run_subset_report_present" if a == "lora_full" else a, A)
    w5 = WORK_RUNS / "wave5"
    for tag, model in (("mit6_lora_27b", "medgemma27b"), ("mit6_lora_4b", "medgemma4b")):
        for arm in ("full", "no_report"):
            A = _file_arm(D, inputs, lambda s, tag=tag, arm=arm: w5 / tag / "eval_mimic" / s / f"{arm}.json", FINDINGS_6)
            add(model, f"lora_report_{'present' if arm == 'full' else 'absent'}", A)
    for arm, name in (("full", "full"), ("no_report", "no_report"), ("mit2_indication", "mit2"), ("mit3_describe_first", "mit3b"), ("mit3_stale_prior", "stale_prior")):
        if all((w4 / s / f"{arm}.json").is_file() for s in FINDINGS_6):
            add("medgemma4b", name, _file_arm(D, inputs, lambda s, arm=arm: w4 / s / f"{arm}.json", FINDINGS_6))
    # Qwen3.5-27B: base cells from the prespecified-set run, mitigations from the P2.2 run
    fq = WORK_RUNS / "family-prespecified/qwen35-27b"
    wq = WORK_RUNS / "wave3/p22/qwen35-27b"
    subq = sorted(int(r["pair_index"]) for r in read_json(wq / FINDINGS_6[0] / "mit3_stale_prior.json", inputs)["per_case"])
    groups.setdefault("qwen35_27b", {})["subset_equals_medgemma4b_subset"] = bool(subq == sub4)
    add("qwen35_27b", "full", _cell_arm(D, inputs, fq, "report", FINDINGS_6, subq))
    add("qwen35_27b", "no_report", _cell_arm(D, inputs, fq, "noreport", FINDINGS_6, subq))
    for arm, name in (("mit2_indication", "mit2"), ("mit3_describe_first", "mit3b"), ("mit3_stale_prior", "stale_prior")):
        add("qwen35_27b", name, _file_arm(D, inputs, lambda s, arm=arm: wq / s / f"{arm}.json", FINDINGS_6))
    # Qwen3.5-9B: base and adapter from the G7 run
    g7 = WORK_RUNS / "wave6/g7_qwen9b_mit6"
    case_index = {}
    for i, pr in enumerate(read_json(WORK_RUNS / "pairs/mimic_test.json", inputs)):
        case_index[pr["case_id"]] = i
        case_index[pseudonymize_id(pr["case_id"], "img")] = i
    for sub, pre in (("eval_base_mimic", "base"), ("eval_mit6_mimic", "lora")):
        for arm in ("full", "no_report"):
            if all((g7 / sub / s / f"{arm}.json").is_file() for s in FINDINGS_6):
                A = _file_arm(D, inputs, lambda s, sub=sub, arm=arm: g7 / sub / s / f"{arm}.json", FINDINGS_6, case_index=case_index)
                add("qwen35_9b", f"{pre}_report_{'present' if arm == 'full' else 'absent'}", A)
    # MedGemma-4B training ablations and seeds
    g2 = WORK_RUNS / "wave6/g2_mit6_ablations_4b"
    for tag in ("concordant_only", "report_dropout", "leave_findings_out", "seed1", "seed2"):
        ev = g2 / tag / "eval_mimic"
        fl = [s for s in FINDINGS_13 if (ev / s / "full.json").is_file()]
        for arm in ("full", "no_report"):
            if all((ev / s / f"{arm}.json").is_file() for s in fl):
                A = _file_arm(D, inputs, lambda s, ev=ev, arm=arm: ev / s / f"{arm}.json", fl)
                add("medgemma4b_ablations", f"{tag}_report_{'present' if arm == 'full' else 'absent'}", A)
        groups["medgemma4b_ablations"][f"{tag}_findings_evaluated"] = fl
    ab = groups["medgemma4b_ablations"]
    seeds = [groups["medgemma4b"]["lora_report_present"], ab["seed1_report_present"], ab["seed2_report_present"]]
    ab["three_seed_summary_report_present"] = {
        lname: {
            m: {"values": [s[lname][m]["point"] for s in seeds], "mean": float(np.mean([s[lname][m]["point"] for s in seeds])),
                "sd": _sd([s[lname][m]["point"] for s in seeds])}
            for m in ("flip_rate", "changed_accuracy", "balanced_changed_accuracy", "accuracy_neg_to_pos", "accuracy_pos_to_neg",
                      "original_image_balanced_accuracy_all_trials")
        }
        for lname, _ in LABELS
    }
    ab["three_seed_summary_report_present"]["note"] = "seed 0 is the wave 5 MedGemma-4B adapter; sample standard deviation over the three seeds"
    # 20% replay adapters
    for tag, model in (("g11_mg27b", "medgemma27b"), ("g11_mg4b", "medgemma4b")):
        ev = WORK_RUNS / "wave7" / tag / "eval/mimic_6f"
        for arm in ("full", "no_report"):
            A = _file_arm(D, inputs, lambda s, ev=ev, arm=arm: ev / f"{s}_{arm}.json", FINDINGS_6)
            add(model, f"replay_lora_report_{'present' if arm == 'full' else 'absent'}", A)
    groups["qwen35_27b_chain_of_thought"] = _cot_block(D, inputs, args)
    yc6, ya6, yf6 = D["yc"][idx6], D["yd_asked"][idx6], D["yd_coarse"][idx6]
    summary = {
        "cohort": "MIMIC-CXR test, six findings, 603 cases, 3,618 trials",
        "labels": R.LABEL_NOTE, "primary_label": "asked_finding_label",
        "convention": "flips over trials with both answers parsed; accuracies over parsed answers; intervals clustered on the patient key stored with each arm",
        "label_comparison_six_findings": {
            "n_trials": int(len(idx6)), "n_patients": int(np.unique(pat6).size),
            "n_label_changed_asked_finding_label": int((yc6 != ya6).sum()), "n_label_changed_pairs_record_flag": int((yc6 != yf6).sum()),
            "n_neg_to_pos_asked": int(((yc6 == 0) & (ya6 == 1)).sum()), "n_pos_to_neg_asked": int(((yc6 == 1) & (ya6 == 0)).sum()),
            "n_neg_to_pos_flag": int(((yc6 == 0) & (yf6 == 1)).sum()), "n_pos_to_neg_flag": int(((yc6 == 1) & (yf6 == 0)).sum()),
            "n_trials_where_the_two_labels_differ": int((ya6 != yf6).sum()),
        },
        "models": groups,
    }
    assert int(len(H["yc"])) == len(idx6)
    top = {}
    for g, arms in groups.items():
        for a, blk in arms.items():
            if isinstance(blk, dict) and "point" in blk.get("asked_finding_label", {}).get("changed_accuracy", {}):
                top[f"{g}_{a}_changed_acc"] = blk["asked_finding_label"]["changed_accuracy"]["point"]
                top[f"flag_{g}_{a}_changed_acc"] = blk["pairs_record_flag"]["changed_accuracy"]["point"]
    return {"summary": summary, "top": top}


# ----------------------------------------------------------------------------- utility
PT_CURVE = np.linspace(0.05, 0.40, 200)
GRID_PC = np.linspace(0.05, 0.35, 121)
GRID_RATIO = np.linspace(2.0, 10.0, 121)
COARSE_P = [0.05, 0.075, 0.10, 0.15, 0.20, 0.225, 0.25, 0.30, 0.35]
COARSE_RATIO = [2, 3, 4, 5, 6, 8, 10]


def _S(raw: dict, key: str) -> Stat:
    return Stat(raw[f"{key}_pt"], raw[f"{key}_b"])


def _netacc(raw: dict, p: float) -> Stat:
    return _S(raw, "acc_c").scale(1 - p) + _S(raw, "acc_chg").scale(p)


def _cross(d0: Stat, d1: Stat) -> dict:
    """Where a difference that is linear in the prevalence of change crosses zero.

    d0 is the difference at prevalence 0 (original-image stratum), d1 at prevalence 1
    (label-changed stratum).
    """
    def status(a: float, b: float) -> str:
        if a >= 0 and b >= 0:
            return "at least as good at every prevalence"
        if a <= 0 and b <= 0:
            return "never better at any prevalence"
        return "better above the break-even prevalence" if a < 0 else "better below the break-even prevalence"

    st = status(d0.pt, d1.pt)
    out = {"status": st, "difference_at_prevalence_0": d0.s(), "difference_at_prevalence_1": d1.s(), "break_even_prevalence": None}
    if "break-even" in st:
        out["break_even_prevalence"] = float(-d0.pt / (d1.pt - d0.pt))
    a, b = d0.b, d1.b
    with np.errstate(divide="ignore", invalid="ignore"):
        pb = -a / (b - a)
    above = (a < 0) & (b > 0)
    out["bootstrap"] = {
        "share_of_draws_better_above_a_break_even": float(above.mean()),
        "share_of_draws_never_better": float(((a <= 0) & (b <= 0)).mean()),
        "share_of_draws_at_least_as_good_everywhere": float(((a >= 0) & (b >= 0)).mean()),
        "share_of_draws_better_below_a_break_even": float(((a > 0) & (b < 0)).mean()),
    }
    if above.any():
        lo, hi = np.percentile(pb[above], [2.5, 97.5])
        out["bootstrap"]["break_even_pct_2.5_among_draws_better_above"] = float(lo)
        out["bootstrap"]["break_even_pct_97.5_among_draws_better_above"] = float(hi)
    return out


def _strategy_block(c_obj: dict, ref_raw: dict) -> dict:
    raw, summ = c_obj["raw"], c_obj["summary"]
    nb, ref = R._nb(raw, 0.15, 1 / 6), R._nb(ref_raw, 0.15, 1 / 6)
    na, na_ref = _netacc(raw, 0.15), _netacc(ref_raw, 0.15)
    out = {k: summ[k] for k in ("conc_acc", "conc_bal_acc", "conc_sens", "conc_spec", "chg_disc_acc", "neg_to_pos_sens", "pos_to_neg_sens", "flip_rate")}
    out["balanced_changed_acc"] = mean2(_S(raw, "sens_np"), _S(raw, "sens_pn")).s()
    out["mixture_components_point"] = {k: float(raw[f"{k}_pt"]) for k in ("tp_c", "fp_c", "tp_chg", "fp_chg")}
    out["net_benefit_p0.15_pt1_6"] = nb.s()
    out["delta_net_benefit_p0.15_pt1_6_vs_report_present"] = (nb - ref).s()
    out["net_benefit_p0.20_pt1_6"] = R._nb(raw, 0.20, 1 / 6).s()
    out["delta_net_benefit_p0.20_pt1_6_vs_report_present"] = (R._nb(raw, 0.20, 1 / 6) - R._nb(ref_raw, 0.20, 1 / 6)).s()
    out["net_accuracy_p0.15"] = na.s()
    out["delta_net_accuracy_p0.15_vs_report_present"] = (na - na_ref).s()
    out["break_even_prevalence_net_accuracy"] = _cross(_S(raw, "acc_c") - _S(ref_raw, "acc_c"), _S(raw, "acc_chg") - _S(ref_raw, "acc_chg"))
    out["break_even_prevalence_net_benefit_pt1_6"] = _cross(R._nb(raw, 0.0, 1 / 6) - R._nb(ref_raw, 0.0, 1 / 6), R._nb(raw, 1.0, 1 / 6) - R._nb(ref_raw, 1.0, 1 / 6))
    return out


def _treat_all(ref_raw: dict, p: float, pt: float) -> Stat:
    pi = _S(ref_raw, "pi_c").scale(1 - p) + _S(ref_raw, "pi_chg").scale(p)
    odds = pt / (1 - pt)
    return Stat(pi.pt - (1 - pi.pt) * odds, pi.b - (1 - pi.b) * odds)


def _round(obj, nd: int = 6):
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd) if math.isfinite(float(obj)) else None
    return obj


def _utility_cohort(X: dict, arms: dict, targets: list[str], mvis_c, mvis_d, args, fine: tuple[str, ...] = ()) -> tuple[dict, dict]:
    yc, yd = X["yc"], X["yd"]
    w, inv, n_pat = make_boot_weights(X["patient"], args.n_boot, args.seed)
    comp = {a: compute_arm_components(v["c"], v["d"], yc, yd, w, inv, n_pat) for a, v in arms.items()}
    ref_raw = comp["full"]["raw"]
    contra_c = visual_contradiction_score(arms["full"]["c"], mvis_c)
    contra_d = visual_contradiction_score(arms["full"]["d"], mvis_d)
    chg = yc != yd
    every = np.ones(len(yc), bool)
    B = Boot(X["patient"], args.n_boot, args.seed)
    hybrid, selected = {}, {}
    for tgt in targets:
        rows, objs, xs, ys = [], [], [], []
        for tau, lab in TAU_GRID:
            hc, def_c = apply_hybrid_gate(arms["full"]["c"], arms[tgt]["c"], contra_c, tau)
            hd, def_d = apply_hybrid_gate(arms["full"]["d"], arms[tgt]["d"], contra_d, tau)
            c_obj = compute_arm_components(hc, hd, yc, yd, w, inv, n_pat)
            raw = c_obj["raw"]
            nb = R._nb(raw, 0.15, 1 / 6)
            rows.append({
                "tau_label": lab, "tau": None if math.isinf(tau) else float(tau),
                "defer_rate_original_image": B.rate(def_c, every).s(), "defer_rate_swapped_image_changed_trials": B.rate(def_d, chg).s(),
                "conc_bal_acc": c_obj["summary"]["conc_bal_acc"], "chg_disc_acc": c_obj["summary"]["chg_disc_acc"],
                "balanced_changed_acc": mean2(_S(raw, "sens_np"), _S(raw, "sens_pn")).s(),
                "neg_to_pos_sens": c_obj["summary"]["neg_to_pos_sens"], "pos_to_neg_sens": c_obj["summary"]["pos_to_neg_sens"],
                "net_benefit_p0.15_pt1_6": nb.s(),
                "delta_net_benefit_p0.15_pt1_6_vs_report_present": (nb - R._nb(ref_raw, 0.15, 1 / 6)).s(),
            })
            objs.append(c_obj)
            xs.append(raw["bal_c_pt"])
            ys.append(raw["acc_chg_pt"])
        pf = set(pareto_frontier_indices(xs, ys))
        for i, r in enumerate(rows):
            r["pareto_optimal"] = i in pf
        finite = [i for i, r in enumerate(rows) if r["tau"] is not None]
        best = max(finite, key=lambda i: rows[i]["net_benefit_p0.15_pt1_6"]["point"])
        key = f"hybrid_full_to_{tgt}"
        comp[key] = objs[best]
        selected[key] = rows[best]["tau_label"]
        cf = R._gate_block(X["patient"], yc, yd, arms["full"], arms[tgt], mvis_c, mvis_d, args.n_boot, args.seed, args.n_splits)
        hybrid[key] = {
            "fallback_arm": tgt,
            "selected_tau_label": rows[best]["tau_label"],
            "selection": "largest net benefit at prevalence 0.15 and threshold 1/6 among finite thresholds, chosen on this evaluation cohort (not on held-out data)",
            "selected_point_on_strict_pareto_frontier": bool(rows[best]["pareto_optimal"]),
            "sweep": rows,
            "two_fold_crossfit": cf["two_fold_crossfit"],
            "repeated_splits": cf["repeated_splits"],
            "in_sample_selection_check": cf["in_sample_selection"],
        }
    strategies = {a: _strategy_block(c, ref_raw) for a, c in comp.items()}
    for key, lab in selected.items():
        strategies[key]["selected_tau_label"] = lab
    block = {
        "n_trials": int(len(yc)), "n_patients": int(n_pat), "n_changed": int(chg.sum()),
        "n_neg_to_pos": int(((yc == 0) & (yd == 1)).sum()), "n_pos_to_neg": int(((yc == 1) & (yd == 0)).sum()),
        "n_pos_original": int((yc == 1).sum()), "n_neg_original": int((yc == 0).sum()),
        "strategies": strategies,
        "hybrid_gate": hybrid,
    }
    # detail: curves, tables and grids
    names = list(comp)
    curve = {}
    for p in ((0.15, 0.20) if fine else ()):
        cv = {"p_t": [float(x) for x in PT_CURVE], "treat_all": [_treat_all(ref_raw, p, float(t)).pt for t in PT_CURVE]}
        for a in names:
            cv[a] = [R._nb(comp[a]["raw"], p, float(t)).pt for t in PT_CURVE]
        curve[f"prevalence_{p:.2f}"] = cv
    table = {}
    for p in P_CHANGES:
        row = {}
        for pt, lab in DCA_THRESHOLDS:
            ref = R._nb(ref_raw, p, pt)
            cell = {"p_t": pt, "treat_all": _treat_all(ref_raw, p, pt).s()}
            for a in names:
                nb = R._nb(comp[a]["raw"], p, pt)
                cell[a] = {"net_benefit": nb.s(), "delta_vs_report_present": (nb - ref).s()}
            row[lab] = cell
        table[f"{p:.2f}"] = row
    netacc = {a: {f"{p:.2f}": {"net_accuracy": _netacc(comp[a]["raw"], p).s(), "delta_vs_report_present": (_netacc(comp[a]["raw"], p) - _netacc(ref_raw, p)).s()} for p in P_CHANGES} for a in names}
    grids = {}
    for a in names:
        if a == "full":
            continue
        raw = comp[a]["raw"]
        coarse = {}
        for r in COARSE_RATIO:
            pt = 1.0 / (1.0 + r)
            coarse[f"ratio_{r}"] = {
                "p_t": pt,
                "cells": {f"p{p:.3f}": (R._nb(raw, p, pt) - R._nb(ref_raw, p, pt)).s() for p in COARSE_P},
                "zero_crossing": _cross(R._nb(raw, 0.0, pt) - R._nb(ref_raw, 0.0, pt), R._nb(raw, 1.0, pt) - R._nb(ref_raw, 1.0, pt)),
            }
        g = {"coarse": coarse}
        if a in fine:
            g["fine_point_grid"] = {
                "p_change": [float(x) for x in GRID_PC], "ratio": [float(x) for x in GRID_RATIO],
                "delta_rows_are_ratio_cols_are_p_change": [
                    [float(R._nb(raw, float(p), 1.0 / (1.0 + float(r))).pt - R._nb(ref_raw, float(p), 1.0 / (1.0 + float(r))).pt) for p in GRID_PC]
                    for r in GRID_RATIO
                ],
            }
        grids[a] = g
    detail = {"decision_curves_point": curve, "net_benefit_table": table, "net_accuracy_by_prevalence": netacc, "delta_net_benefit_grids_vs_report_present": grids}
    return block, _round(detail)


def run_utility(args, inputs: list[Path]) -> dict:
    D = R.load_primary(inputs)
    H = R.load_heldout_6q(D, inputs)
    nr = D["arms"]["no_report"]
    summary = {
        "labels": R.LABEL_NOTE, "primary_label": "asked_finding_label",
        "net_benefit": "Vickers-Elkin net benefit as defined in scripts/run_wave6_cpu_dca.py: the original-image stratum (all trials) and the label-changed swapped-image stratum are mixed at the stated prevalence of change; unparsed answers count as no",
        "gate": "defer from the report-present answer to the fallback arm when the report-absent lowercase-token logit margin contradicts the report-present answer by more than tau",
        "break_even_net_accuracy": "prevalence of change at which prevalence-weighted accuracy equals that of report present (the quantity of the existing record)",
        "break_even_net_benefit": "the same crossing for net benefit at threshold 1/6",
        "arm_notes": {
            "mit6_27b": "counterfactual LoRA (MedGemma-27B), six-finding evaluation", "mit6_4b": "counterfactual LoRA (MedGemma-4B), six-finding evaluation",
            "lora13q_subset": "the 13-question LoRA run restricted to the six-finding trials", "lora_full": "counterfactual LoRA (MedGemma-27B) with the report, 13-question run",
            "lora_no_report": "the same adapter without the report", "mit2_fallback": "indication-only, report present where no indication section", "mit3b": "describe-first",
        },
    }
    detail, top = {}, {}
    for lname, key in LABELS:
        X, Hx = R._relabel(D, key), R._relabel(H, key)
        arms13 = {a: D["arms"][a] for a in ("full", "no_report", "mit2_fallback", "mit3b", "lora_full", "lora_no_report")}
        fine = lname == "asked_finding_label"
        b13, d13 = _utility_cohort(X, arms13, ["mit3b", "no_report", "lora_full"], nr["mlog_c"], nr["mlog_d"], args,
                                   fine=("hybrid_full_to_mit3b",) if fine else ())
        arms6 = {a: H["arms"][a] for a in ("full", "no_report", "mit2_fallback", "mit3b", "mit6_4b", "mit6_27b", "lora13q_subset")}
        b6, d6 = _utility_cohort(Hx, arms6, ["mit6_27b", "mit3b", "no_report", "mit6_4b"], H["mvis_c"], H["mvis_d"], args,
                                 fine=("hybrid_full_to_mit6_27b",) if fine else ())
        summary[lname] = {"primary_13q": b13, "heldout_6q": b6}
        detail[lname] = {"primary_13q": d13, "heldout_6q": d6}
        pref = "" if lname == "asked_finding_label" else "flag_"
        for cname, blk in (("p13", b13), ("h6", b6)):
            for a, s in blk["strategies"].items():
                top[f"{pref}{cname}_{a}_nb"] = s["net_benefit_p0.15_pt1_6"]["point"]
                top[f"{pref}{cname}_{a}_delta"] = s["delta_net_benefit_p0.15_pt1_6_vs_report_present"]["point"]
            for k, hb in blk["hybrid_gate"].items():
                top[f"{pref}{cname}_{k}_tau"] = float(hb["selected_tau_label"])
    return {"summary": summary, "top": top, "detail": detail}


# ----------------------------------------------------------------------------- strata
def _g4_stats(B: Boot, pc, pd, yc, yd, mask) -> dict:
    chg = mask & (yc != yd)
    n2p, p2n = chg & (yd == 1), chg & (yd == 0)
    s1, s2 = B.rate(pd == 1, n2p), B.rate(pd == 0, p2n)
    return {
        "flip_rate": B.rate(pc != pd, mask).s(),
        "neg_to_pos_sens": s1.s(), "pos_to_neg_sens": s2.s(),
        "changed_accuracy": B.rate(pd == yd, chg).s(), "balanced_changed_accuracy": mean2(s1, s2).s(),
    }


def run_strata(args, inputs: list[Path]) -> dict:
    import run_wave6_cpu_subgroups as G9

    D = R.load_primary(inputs)
    G9.WORK_RUNS = WORK_RUNS
    meta = G9.load_pair_metadata()
    inputs.append(WORK_RUNS / "pairs/mimic_test.json")
    pis = D["pair_index"]
    view_d = np.array([meta[int(i)]["view_disc"] for i in pis])
    trans = np.array([meta[int(i)]["view_transition"] for i in pis])
    sex = np.array([meta[int(i)]["sex"] for i in pis])
    age = np.array([meta[int(i)]["age_group"] for i in pis])
    acute = np.array([FINDINGS_13[int(f)] in ACUTE for f in D["finding"]])
    every = np.ones(len(pis), bool)
    strata = {
        "all_trials": every,
        "acute_actionable": acute, "subacute_or_chronic": ~acute,
        "substitute_view_AP": view_d == "AP", "substitute_view_PA": view_d == "PA",
        "same_view_PA_to_PA": trans == "PA->PA", "same_view_AP_to_AP": trans == "AP->AP",
        "sex_F": sex == "F", "sex_M": sex == "M",
        "age_under_50": age == "<50", "age_50_64": age == "50-64", "age_65_79": age == "65-79", "age_80_plus": age == ">=80",
    }
    for fi, slug in enumerate(FINDINGS_13):
        strata[f"finding_{slug}"] = D["finding"] == fi
    arm_names = ("full", "no_report", "mit2_fallback", "mit3b", "lora_full", "lora_no_report")
    yc = D["yc"]
    summary = {
        "cohort": "MedGemma-27B, MIMIC-CXR test, 13 finding questions", "labels": R.LABEL_NOTE, "primary_label": "asked_finding_label",
        "convention": "all trials, unparsed answers count as no, intervals resample the patients of each stratum (the convention of the subgroup record)",
        "acute_actionable_findings": sorted(ACUTE),
    }
    top = {}
    Ball = Boot(D["patient"], args.n_boot, args.seed)
    for lname, key in LABELS:
        yd = D[key]
        blk = {}
        for sname, m in strata.items():
            idx = np.flatnonzero(m)
            if idx.size == 0:
                continue
            Bs = Boot(D["patient"][idx], args.n_boot, args.seed)
            sub_m = np.ones(idx.size, bool)
            ycs, yds = yc[idx], yd[idx]
            row = {"n_trials": int(idx.size), "n_patients": Bs.n_clusters,
                   "n_neg_to_pos": int(((ycs == 0) & (yds == 1)).sum()), "n_pos_to_neg": int(((ycs == 1) & (yds == 0)).sum()), "arms": {}}
            for a in arm_names:
                A = D["arms"][a]
                row["arms"][a] = _g4_stats(Bs, A["c"][idx], A["d"][idx], ycs, yds, sub_m)
            fu, lf, ln, nrp = (D["arms"][a]["d"][idx] for a in ("full", "lora_full", "lora_no_report", "no_report"))
            n2p = (ycs == 0) & (yds == 1)
            row["paired_neg_to_pos_differences"] = {
                "report_absent_minus_report_present": (Bs.rate(nrp == 1, n2p) - Bs.rate(fu == 1, n2p)).s(),
                "lora_report_present_minus_report_present": (Bs.rate(lf == 1, n2p) - Bs.rate(fu == 1, n2p)).s(),
                "lora_report_present_minus_lora_report_absent": (Bs.rate(lf == 1, n2p) - Bs.rate(ln == 1, n2p)).s(),
            }
            blk[sname] = row
        # conditional-anchoring table, swap panel
        chg = yc != yd
        nr, fu = D["arms"]["no_report"], D["arms"]["full"]
        corr_o, corr_both = nr["c"] == yc, (nr["c"] == yc) & (nr["d"] == yd)
        cond = {}
        sets = {
            "all_label_changed_trials": chg,
            "report_absent_correct_on_original": chg & corr_o,
            "report_absent_correct_on_both_images": chg & corr_both,
            "same_and_family_margin_at_least_2_on_both": chg & corr_both & (np.abs(nr["mfam_c"]) >= 2) & (np.abs(nr["mfam_d"]) >= 2),
            "same_and_token_logit_margin_at_least_2_on_both": chg & corr_both & (np.abs(nr["mlog_c"]) >= 2) & (np.abs(nr["mlog_d"]) >= 2),
        }
        for cname, cm in sets.items():
            cond[cname] = {
                "n": int(cm.sum()), "n_patients": Ball.n_clusters_in(cm),
                "report_present_wrong_on_swapped_image": Ball.rate(fu["d"] != yd, cm).s(),
                "report_present_same_answer_on_both_images": Ball.rate(fu["c"] == fu["d"], cm).s(),
            }
        # chance-level table
        chance = {"label_yes_prevalence_original_image": Ball.rate(yc == 1, every).s(),
                  "label_yes_prevalence_swapped_image_changed_trials": Ball.rate(yd == 1, chg).s(), "arms": {}}
        prev = float((yd[chg] == 1).mean())
        for a in ("no_report", "full"):
            A = D["arms"][a]
            s1, s2 = Ball.rate(A["d"] == 1, chg & (yd == 1)), Ball.rate(A["d"] == 0, chg & (yd == 0))
            yr = float((A["d"][chg] == 1).mean())
            chance["arms"][a] = {
                "changed_accuracy": Ball.rate(A["d"] == yd, chg).s(),
                "yes_rate_swapped_image_changed_trials": Ball.rate(A["d"] == 1, chg).s(),
                "chance_expected_accuracy_given_own_yes_rate": yr * prev + (1 - yr) * (1 - prev),
                "balanced_changed_accuracy": mean2(s1, s2).s(),
            }
        # two-pass disagreement flag
        flag_d, flag_c = fu["d"] != nr["d"], fu["c"] != nr["c"]
        err = chg & (fu["d"] != yd)
        two_pass = {
            "flag_rate_swapped_image_all_trials": Ball.rate(flag_d, every).s(),
            "flag_rate_original_image_all_trials": Ball.rate(flag_c, every).s(),
            "flag_rate_label_changed": Ball.rate(flag_d, chg).s(),
            "flag_rate_label_unchanged_swapped_image": Ball.rate(flag_d, ~chg).s(),
            "share_of_report_present_errors_on_changed_trials_that_are_flagged": Ball.rate(flag_d, err).s(),
            "share_of_anchored_errors_flagged": Ball.rate(flag_d, chg & (fu["d"] == yc)).s(),
            "n_report_present_errors_on_changed_trials": int(err.sum()),
        }
        summary[lname] = {"strata": blk, "conditional_anchoring_swap_panel": cond, "chance_levels": chance, "two_pass_disagreement_flag": two_pass}
        pref = "" if lname == "asked_finding_label" else "flag_"
        for a in arm_names:
            top[f"{pref}{a}_neg_to_pos_all"] = blk["all_trials"]["arms"][a]["neg_to_pos_sens"]["point"]
            top[f"{pref}{a}_neg_to_pos_acute"] = blk["acute_actionable"]["arms"][a]["neg_to_pos_sens"]["point"]
            top[f"{pref}{a}_neg_to_pos_subacute_or_chronic"] = blk["subacute_or_chronic"]["arms"][a]["neg_to_pos_sens"]["point"]
    return {"summary": summary, "top": top}


# ----------------------------------------------------------------------------- record writer
SPECS = {
    "arms13": ("mimic-cxr-rv5-asked-label-arms13", "Asked-finding-label pack: changed accuracy, balanced changed accuracy, unchanged accuracy and flips for every MedGemma-27B arm on the 13-question cohort, and the 400-case decoding baselines", run_arms13),
    "sixfinding": ("mimic-cxr-rv5-asked-label-sixfinding", "Asked-finding-label pack: six-finding cohort across models, training ablations, seeds, replay adapters and chain-of-thought rows", run_sixfinding),
    "utility": ("mimic-cxr-rv5-asked-label-utility", "Asked-finding-label pack: decision curves, hybrid-gate frontier and threshold, break-even prevalence, prevalence by cost grid, net accuracy and cross-fitted gate gain", run_utility),
    "strata": ("mimic-cxr-rv5-asked-label-strata", "Asked-finding-label pack: newly positive sensitivity by stratum, conditional-anchoring and chance-level rows, two-pass disagreement flag", run_strata),
}
LIMITS = {
    "arms13": ["Labels are report-derived CheXpert labels of each study; accuracy against them is not accuracy against clinician ground truth.",
               "The 400-case decoding baselines use a one-question design in which the stored flag already is the asked question's label; they are reported for completeness and are unchanged."],
    "sixfinding": ["The six-finding cohort covers 62 patients, so intervals are wide.",
                   "The adapters were trained with the pairs-record flag as the target for the swapped image; they are only rescored here, not retrained.",
                   "Chain-of-thought case selection (75% label-changed) was made on the pairs-record flag, so the asked-label split of those 240 traces is not the designed split."],
    "utility": ["Net benefit mixes the empirical original-image and label-changed strata at an assumed prevalence of change; it is not a prospective deployment estimate.",
                "Gate thresholds marked as selected are chosen on the evaluation cohort; the 2-fold cross-fit is on test patients because no validation-split outputs exist.",
                "The six-finding cohort covers 62 patients, so its intervals are wide."],
    "strata": ["Subgroup rows are exploratory and uncorrected for multiplicity; several strata have few label-changed trials."],
}
COMMON_LIMITS = [
    "Re-analysis of saved per-trial outputs; no model was run. Aggregate statistics only, no patient, study or image identifiers are written.",
    "Two labels for the swapped image are scored. The asked-finding label is primary. The pairs-record flag is the one the Wave 5 to Wave 7 drivers read and is kept only to reconcile with numbers already in the manuscript.",
    "Post hoc analysis requested in review, not part of the frozen pre-specification (CONTRIBUTING section 13).",
]


def write_record(args, cmd: str, result: dict, inputs: list[Path], started: datetime) -> Path:
    slug, task, _ = SPECS[cmd]
    finished = datetime.now(timezone.utc)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "scripts"], cwd=ROOT, text=True).strip()
    if dirty:
        raise SystemExit("scripts/ has uncommitted changes; commit before writing a record")
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-{slug}-{commit[:8]}-seed{args.seed}"
    rec = ROOT / "results" / "mimic-cxr" / run_id
    (rec / "metrics").mkdir(parents=True, exist_ok=True)
    names = ["metrics/summary.json", "inputs.sha256"]
    summary = clean({"experiment": task, "n_boot": args.n_boot, "seed": args.seed, **result["summary"]})
    text = json.dumps(summary, indent=1, allow_nan=False) + "\n"
    assert_no_raw_mimic_ids(text, context=f"{run_id}:summary.json")
    (rec / "metrics/summary.json").write_text(text, encoding="utf-8")
    if "detail" in result:
        dtext = json.dumps(clean(result["detail"]), separators=(",", ":"), allow_nan=False) + "\n"
        assert_no_raw_mimic_ids(dtext, context=f"{run_id}:detail.json")
        (rec / "metrics/detail.json").write_text(dtext, encoding="utf-8")
        names.insert(1, "metrics/detail.json")
    uniq = sorted(set(inputs))
    in_text = "\n".join(f"{sha256_file(p)}  {p.relative_to(WORK_RUNS)}" for p in uniq) + "\n"
    assert_no_raw_mimic_ids(in_text, context=f"{run_id}:inputs.sha256")
    (rec / "inputs.sha256").write_text(in_text, encoding="utf-8")
    env = [f"python={sys.version.split()[0]}", f"numpy={np.__version__}", f"git_commit={commit}",
           f"slurm_job_id={os.environ.get('SLURM_JOB_ID', 'none')}", f"partition={os.environ.get('SLURM_JOB_PARTITION', 'none')}"]
    (rec / "environment.txt").write_text("\n".join(env) + "\n", encoding="utf-8")
    ref = json.loads(R.REF_MIMIC.read_text())
    arts = []
    for name in names:
        p = rec / name
        arts.append({"name": name, "path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "size_bytes": p.stat().st_size, "committed": True})
    record = clean({
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "git_commit": commit,
        "command": ["python", "scripts/run_rv5_asked_label_pack.py", *args.argv],
        "model": ref["model"],
        "method": {"readout": R.READOUT, "lens_checkpoint": None, "lens_checkpoint_sha256": None, "prompt_version": R.PROMPT, "answer_labels": ["yes", "no"]},
        "dataset": ref["dataset"],
        "environment": {"hardware": "MIT ORCD CPU node, no GPU", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(rec / "environment.txt")},
        "artifacts": arts,
        "metrics": {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in clean(result["top"]).items()},
        "limitations": LIMITS[cmd] + COMMON_LIMITS,
    })
    errs = schema_errors(record)
    if errs:
        raise SystemExit(f"schema errors: {errs}")
    rtext = json.dumps(record, indent=2, allow_nan=False) + "\n"
    assert_no_raw_mimic_ids(rtext, context=f"{run_id}:run.json")
    (rec / "run.json").write_text(rtext, encoding="utf-8")
    chk = [f"{sha256_file(rec / rel)}  {rel}" for rel in ["run.json", "environment.txt", *reversed(names)]]
    (rec / "checksums.sha256").write_text("\n".join(chk) + "\n", encoding="utf-8")
    print(f"[rv5-pack] wrote record {rec.relative_to(ROOT)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(SPECS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-splits", type=int, default=200, help="utility: repeated random patient splits for the gate cross-fit")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    args.argv = sys.argv[1:]
    started = datetime.now(timezone.utc)
    inputs: list[Path] = []
    result = SPECS[args.command][2](args, inputs)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    payload = {"summary": result["summary"], "top": result["top"]}
    if "detail" in result:
        payload["detail"] = result["detail"]
    text = json.dumps(clean(payload), separators=(",", ":"), allow_nan=False) + "\n"
    assert_no_raw_mimic_ids(text, context=f"scratch:pack_{args.command}")
    (SCRATCH / f"pack_{args.command}_summary.json").write_text(text, encoding="utf-8")
    print(json.dumps(clean(result["top"]), indent=1)[:6000], flush=True)
    if args.write_record:
        write_record(args, args.command, result, inputs, started)


if __name__ == "__main__":
    main()
