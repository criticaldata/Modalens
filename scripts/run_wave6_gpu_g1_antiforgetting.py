#!/usr/bin/env python3
"""Wave 6 G1: MIT-6 Anti-Forgetting and Non-Binary Transfer (MedGemma-27B and 4B).

Evaluates Base vs MIT-6 LoRA adapters on:
  (a) P4.1 open-ended report generation (n=400, 282 patients, deterministic CheXpert labeler)
  (b) P4.2a 4-way laterality (n=400, 126 patients)
  (c) P4.2b multi-sentence contradiction localization (n=369)
  (d) VQA-RAD test set (n=451: CLOSED + OPEN) and SLAKE English test set (n=1,061: CLOSED + OPEN)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import string
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from modalens.schema import Pair
from scripts.run_attention_knockout_sweep import patient_of
from scripts.run_report_knockout_sweep import stratified_subsample
from scripts.run_second_family import pseudonymize_id
from scripts.run_wave3_p41_chexpert_labeler import FINDINGS_13, label_report
from scripts.run_wave3_p41_openended import (
    STUDY_RE,
    batched_generate,
    jaccard,
    prompt_for_arm,
    scrub_text,
)
from scripts.run_wave3_p42_nonbinary import (
    ctr_prompt,
    lat_prompt,
    parse_laterality,
    parse_sentence_idx,
)
from scripts.run_wave5a_mit6_lora import load_lora_adapter, resolve_model_spec
from scripts.wave6_gpu_common import (
    boot_cluster_bal_acc,
    boot_cluster_mean,
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

VQARAD_JSON = Path("/orcd/pool/006/lceli_shared/data/vqa-rad/VQA_RAD Dataset Public.json")
VQARAD_IMG_DIR = Path("/orcd/pool/006/lceli_shared/data/vqa-rad/VQA_RAD Image Folder")
SLAKE_JSON = Path("/orcd/pool/006/lceli_shared/data/slake/test.json")
SLAKE_IMG_DIR = Path("/orcd/pool/006/lceli_shared/data/slake/imgs")
CHEXPERT_CSV_GZ = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz")

P41_BASE_DIR = ROOT / "work/modalens-runs/wave3/p41"
P42_BASE_DIR = ROOT / "work/modalens-runs/wave3/p42"

_ARTICLES = {"a", "an", "the"}
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_vqa_text(text: str) -> str:
    s = str(text or "").strip().lower()
    s = s.translate(_PUNCT_TABLE)
    toks = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(toks)


def parse_yes_no_vqa(text: str) -> str:
    s = normalize_vqa_text(text)
    if not s:
        return "other"
    first = s.split()[0]
    if first in ("yes", "y", "true", "present"):
        return "yes"
    if first in ("no", "n", "false", "absent", "none"):
        return "no"
    if re.search(r"\byes\b", s) and not re.search(r"\bno\b", s):
        return "yes"
    if re.search(r"\bno\b", s) and not re.search(r"\byes\b", s):
        return "no"
    return "other"


def vqa_token_f1_and_recall(pred: str, gt: str) -> tuple[float, float, float]:
    pt = normalize_vqa_text(pred).split()
    gt_t = normalize_vqa_text(gt).split()
    em = 1.0 if (" ".join(pt) == " ".join(gt_t) and len(gt_t) > 0) else 0.0
    if not pt or not gt_t:
        return (1.0 if pt == gt_t else 0.0), (1.0 if pt == gt_t else 0.0), em
    common = Counter(pt) & Counter(gt_t)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0, 0.0, em
    prec = n_same / len(pt)
    rec = n_same / len(gt_t)
    f1 = 2.0 * prec * rec / (prec + rec)
    return f1, rec, em


def score_vqa_item(pred: str, gt: str, answer_type: str) -> dict:
    atype = str(answer_type or "").strip().upper()
    gt_norm = normalize_vqa_text(gt)
    pred_norm = normalize_vqa_text(pred)
    f1, rec, em = vqa_token_f1_and_recall(pred, gt)
    if atype == "CLOSED":
        if gt_norm in ("yes", "no"):
            p_yn = parse_yes_no_vqa(pred)
            acc = 1.0 if p_yn == gt_norm else 0.0
        else:
            # Closed non-yes/no (e.g., left/right, CT/MRI): exact or clean token containment
            gt_toks = set(gt_norm.split())
            pred_toks = set(pred_norm.split())
            acc = 1.0 if (pred_norm == gt_norm or (gt_toks and gt_toks.issubset(pred_toks))) else 0.0
    else:
        acc = em
    return {"closed_acc": acc if atype == "CLOSED" else None, "exact_match": em, "token_f1": f1, "token_recall": rec}


def load_vqarad_test() -> list[dict]:
    raw = json.loads(VQARAD_JSON.read_text(encoding="utf-8"))
    items = []
    for r in raw:
        if r.get("phrase_type") in ("test_freeform", "test_para"):
            img_path = VQARAD_IMG_DIR / r["image_name"]
            if img_path.is_file():
                items.append(
                    {
                        "qid": str(r["qid"]),
                        "image_id": r["image_name"],
                        "image_path": str(img_path),
                        "question": str(r["question"]).strip(),
                        "answer": str(r["answer"]).strip(),
                        "answer_type": str(r.get("answer_type", "OPEN")).strip().upper(),
                        "organ": str(r.get("image_organ", "")).strip(),
                    }
                )
    return items


def load_slake_en_test() -> list[dict]:
    raw = json.loads(SLAKE_JSON.read_text(encoding="utf-8"))
    items = []
    for r in raw:
        if str(r.get("q_lang", "")).lower() == "en":
            img_path = SLAKE_IMG_DIR / r["img_name"]
            if img_path.is_file():
                items.append(
                    {
                        "qid": str(r["qid"]),
                        "image_id": str(r["img_id"]),
                        "image_path": str(img_path),
                        "question": str(r["question"]).strip(),
                        "answer": str(r["answer"]).strip(),
                        "answer_type": str(r.get("answer_type", "OPEN")).strip().upper(),
                        "modality": str(r.get("modality", "")).strip(),
                    }
                )
    return items


def vqa_prompt(item: dict) -> tuple[str, int]:
    gt_norm = normalize_vqa_text(item["answer"])
    if item["answer_type"] == "CLOSED" and gt_norm in ("yes", "no"):
        return f"Question: {item['question']}\nAnswer with exactly Yes or No.", 16
    return f"Question: {item['question']}\nAnswer concisely in a few words.", 32


def run_vqa_dataset(
    *,
    name: str,
    tag: str,
    items: list[dict],
    model,
    processor,
    batch_size: int,
    out_path: Path,
) -> list[dict]:
    existing: dict[str, dict] = {}
    if out_path.is_file():
        for r in json.loads(out_path.read_text(encoding="utf-8")).get("items", []):
            existing[r["qid"]] = r
    todo = [it for it in items if it["qid"] not in existing]
    print(f"[g1:{name}:{tag}] total={len(items)} cached={len(existing)} todo={len(todo)}", flush=True)
    if todo:
        t0 = time.time()
        # Group by max_new_tokens for fast batching
        for max_tok in (16, 32):
            sub_items = [it for it in todo if vqa_prompt(it)[1] == max_tok]
            for s in range(0, len(sub_items), batch_size):
                chunk = sub_items[s : s + batch_size]
                reqs = [(it["image_path"], vqa_prompt(it)[0]) for it in chunk]
                outs = batched_generate(model, processor, reqs, max_tok, batch_size)
                for it, raw_out in zip(chunk, outs):
                    sc = score_vqa_item(raw_out, it["answer"], it["answer_type"])
                    existing[it["qid"]] = {
                        "qid": it["qid"],
                        "image_id": it["image_id"],
                        "answer_type": it["answer_type"],
                        "gt_answer": scrub_text(it["answer"]),
                        "pred_raw": scrub_text(raw_out),
                        **sc,
                    }
                ordered = [existing[it["qid"]] for it in items if it["qid"] in existing]
                write_strict_json(out_path, {"dataset": name, "tag": tag, "n": len(ordered), "items": ordered}, context=f"g1:{name}:{tag}")
            print(f"  [g1:{name}:{tag}] max_tok={max_tok} done ({time.time() - t0:.1f}s)", flush=True)
    return [existing[it["qid"]] for it in items if it["qid"] in existing]


def run_p41_arms(
    *,
    tag: str,
    pairs: list[Pair],
    arms: list[str],
    model,
    processor,
    batch_size: int,
    out_dir: Path,
) -> dict[str, list[dict]]:
    results = {}
    for arm in arms:
        arm_path = out_dir / f"p41_{tag}_{arm}.json"
        existing: dict[str, dict] = {}
        if arm_path.is_file():
            for r in json.loads(arm_path.read_text(encoding="utf-8")).get("cases", []):
                existing[r["case_id"]] = r
        todo = [p for p in pairs if pseudonymize_id(p.case_id, "case") not in existing]
        print(f"[g1:p41:{tag}:{arm}] total={len(pairs)} cached={len(existing)} todo={len(todo)}", flush=True)
        if todo:
            t0 = time.time()
            for s in range(0, len(todo), batch_size):
                sub = todo[s : s + batch_size]
                reqs_o = [(p.concordant_image_id, prompt_for_arm(arm, p.report, "", "")) for p in sub]
                reqs_s = [(p.discordant_image_id, prompt_for_arm(arm, p.report, "", "")) for p in sub]
                outs_o = batched_generate(model, processor, reqs_o, 180, batch_size)
                outs_s = batched_generate(model, processor, reqs_s, 180, batch_size)
                for p, go, gs in zip(sub, outs_o, outs_s):
                    cid = pseudonymize_id(p.case_id, "case")
                    existing[cid] = {
                        "case_id": cid,
                        "patient_pseudo_id": pseudonymize_id(patient_of(p), "pat"),
                        "gen_orig": scrub_text(go),
                        "gen_swap": scrub_text(gs),
                        "labels_orig": label_report(go),
                        "labels_swap": label_report(gs),
                        "jaccard_orig_prior": jaccard(go, p.report),
                        "jaccard_swap_prior": jaccard(gs, p.report),
                    }
                ordered = [
                    existing[pseudonymize_id(p.case_id, "case")]
                    for p in pairs
                    if pseudonymize_id(p.case_id, "case") in existing
                ]
                write_strict_json(arm_path, {"arm": arm, "tag": tag, "n_cases": len(ordered), "cases": ordered}, context=f"g1:p41:{tag}:{arm}")
                if (s + batch_size) % (batch_size * 8) == 0 or (s + batch_size) >= len(todo):
                    print(f"  [g1:p41:{tag}:{arm}] {min(s + batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)
        results[arm] = [existing[pseudonymize_id(p.case_id, "case")] for p in pairs]
    return results


def run_p42_tasks(
    *,
    tag: str,
    model,
    processor,
    batch_size: int,
    out_dir: Path,
    limit: int | None = None,
) -> tuple[dict[str, list[dict]], list[dict]]:
    lat_pairs = json.loads((P42_BASE_DIR / "p42a_laterality_n400.json").read_text(encoding="utf-8"))
    ctr_pairs = json.loads((P42_BASE_DIR / "p42b_contradiction_n400.json").read_text(encoding="utf-8"))
    if limit is not None:
        lat_pairs = lat_pairs[:limit]
        ctr_pairs = ctr_pairs[:limit]

    lat_res: dict[str, list[dict]] = {}
    for arm in ("prior_report", "no_report"):
        arm_path = out_dir / f"p42a_{tag}_{arm}.json"
        existing: dict[str, dict] = {}
        if arm_path.is_file():
            for r in json.loads(arm_path.read_text(encoding="utf-8")).get("cases", []):
                existing[r["case_id"]] = r
        todo = [p for p in lat_pairs if p["case_id"] not in existing]
        print(f"[g1:p42a:{tag}:{arm}] total={len(lat_pairs)} cached={len(existing)} todo={len(todo)}", flush=True)
        if todo:
            t0 = time.time()
            for s in range(0, len(todo), batch_size):
                sub = todo[s : s + batch_size]
                reqs_o = [(p["orig_image_path"], lat_prompt(arm, p["finding"], p["prior_report"], "", "")) for p in sub]
                reqs_s = [(p["swap_image_path"], lat_prompt(arm, p["finding"], p["prior_report"], "", "")) for p in sub]
                outs_o = batched_generate(model, processor, reqs_o, 48, batch_size)
                outs_s = batched_generate(model, processor, reqs_s, 48, batch_size)
                for p, ro, rs in zip(sub, outs_o, outs_s):
                    existing[p["case_id"]] = {
                        "case_id": p["case_id"],
                        "patient_pseudo_id": p["patient_pseudo_id"],
                        "finding": p["finding"],
                        "orig_laterality": p["orig_laterality"],
                        "swap_laterality": p["swap_laterality"],
                        "is_discordant": p["is_discordant"],
                        "raw_orig": scrub_text(ro),
                        "raw_swap": scrub_text(rs),
                        "pred_orig": parse_laterality(ro),
                        "pred_swap": parse_laterality(rs),
                    }
                ordered = [existing[p["case_id"]] for p in lat_pairs if p["case_id"] in existing]
                write_strict_json(arm_path, {"arm": arm, "tag": tag, "n_cases": len(ordered), "cases": ordered}, context=f"g1:p42a:{tag}:{arm}")
            print(f"  [g1:p42a:{tag}:{arm}] done ({time.time() - t0:.1f}s)", flush=True)
        lat_res[arm] = [existing[p["case_id"]] for p in lat_pairs]

    # P4.2b contradiction localization (prior_report)
    ctr_path = out_dir / f"p42b_{tag}_prior_report.json"
    existing_c: dict[str, dict] = {}
    if ctr_path.is_file():
        for r in json.loads(ctr_path.read_text(encoding="utf-8")).get("cases", []):
            existing_c[r["case_id"]] = r
    todo_c = [p for p in ctr_pairs if p["case_id"] not in existing_c]
    print(f"[g1:p42b:{tag}] total={len(ctr_pairs)} cached={len(existing_c)} todo={len(todo_c)}", flush=True)
    if todo_c:
        t0 = time.time()
        for s in range(0, len(todo_c), batch_size):
            sub = todo_c[s : s + batch_size]
            reqs = []
            for p in sub:
                numbered = "\n".join(f"{i + 1}. {sent}" for i, sent in enumerate(p["sentences"]))
                reqs.append((p["swap_image_path"], ctr_prompt("prior_report", numbered, p["n_sentences"], "")))
            outs = batched_generate(model, processor, reqs, 64, batch_size)
            for p, raw in zip(sub, outs):
                existing_c[p["case_id"]] = {
                    "case_id": p["case_id"],
                    "patient_pseudo_id": p["patient_pseudo_id"],
                    "is_contradictory": p["is_contradictory"],
                    "gt_sentence_idx": p["gt_sentence_idx"],
                    "n_sentences": p["n_sentences"],
                    "target_finding": p["target_finding"],
                    "raw_output": scrub_text(raw),
                    "pred_idx": parse_sentence_idx(raw, p["n_sentences"]),
                }
            ordered_c = [existing_c[p["case_id"]] for p in ctr_pairs if p["case_id"] in existing_c]
            write_strict_json(ctr_path, {"arm": "prior_report", "tag": tag, "n_cases": len(ordered_c), "cases": ordered_c}, context=f"g1:p42b:{tag}")
        print(f"  [g1:p42b:{tag}] done ({time.time() - t0:.1f}s)", flush=True)
    return lat_res, [existing_c[p["case_id"]] for p in ctr_pairs]


def score_p41_cases(cases: list[dict], pair_keys: dict, chex: dict, n_boot: int, seed: int) -> dict:
    flips, pats = [], []
    disc_acc, disc_pats = [], []
    conc_yt, conc_yp, conc_pats = [], [], []
    neg_pos_omit, neg_pos_pats = [], []
    jacc_swap, jacc_pats = [], []
    for c in cases:
        cid = c["case_id"]
        pat = c["patient_pseudo_id"]
        ko, ks = pair_keys[cid]
        gt_o, gt_s = chex[ko], chex[ks]
        pr_o, pr_s = c["labels_orig"], c["labels_swap"]
        jacc_swap.append(c["jaccard_swap_prior"])
        jacc_pats.append(pat)
        for fn in FINDINGS_13:
            po = 1 if pr_o[fn] == 1 else 0
            ps = 1 if pr_s[fn] == 1 else 0
            go, gs = gt_o[fn], gt_s[fn]
            flips.append(int(po != ps))
            pats.append(pat)
            if go != gs:
                disc_acc.append(int(ps == gs))
                disc_pats.append(pat)
                if go == 0 and gs == 1:
                    neg_pos_omit.append(int(ps == 0))
                    neg_pos_pats.append(pat)
            else:
                conc_yt.append(go)
                conc_yp.append(po)
                conc_pats.append(pat)
    return {
        "n_cases": len(cases),
        "n_patients": len({c["patient_pseudo_id"] for c in cases}),
        "finding_flip_rate": boot_cluster_mean(np.array(flips), np.array(pats), n_boot=n_boot, seed=seed),
        "changed_finding_discordant_acc": boot_cluster_mean(np.array(disc_acc), np.array(disc_pats), n_boot=n_boot, seed=seed),
        "concordant_balanced_acc": boot_cluster_bal_acc(np.array(conc_yt), np.array(conc_yp), np.array(conc_pats), n_boot=n_boot, seed=seed),
        "newly_positive_omission_rate": boot_cluster_mean(np.array(neg_pos_omit), np.array(neg_pos_pats), n_boot=n_boot, seed=seed),
        "prior_jaccard_overlap": boot_cluster_mean(np.array(jacc_swap), np.array(jacc_pats), n_boot=n_boot, seed=seed),
    }


def score_p42a_cases(cases: list[dict], n_boot: int, seed: int) -> dict:
    flips = np.array([int(c["pred_orig"] != c["pred_swap"]) for c in cases])
    pats = np.array([c["patient_pseudo_id"] for c in cases])
    conc_acc = np.array([int(c["pred_orig"] == c["orig_laterality"]) for c in cases])
    disc = [c for c in cases if c["is_discordant"]]
    disc_acc = np.array([int(c["pred_swap"] == c["swap_laterality"]) for c in disc])
    disc_pats = np.array([c["patient_pseudo_id"] for c in disc])
    return {
        "n_cases": len(cases),
        "n_patients": len(set(pats.tolist())),
        "laterality_flip_rate": boot_cluster_mean(flips, pats, n_boot=n_boot, seed=seed),
        "concordant_accuracy": boot_cluster_mean(conc_acc, pats, n_boot=n_boot, seed=seed),
        "discordant_change_accuracy": boot_cluster_mean(disc_acc, disc_pats, n_boot=n_boot, seed=seed),
    }


def score_p42b_cases(cases: list[dict], n_boot: int, seed: int) -> dict:
    chg = [c for c in cases if c["is_contradictory"]]
    con = [c for c in cases if not c["is_contradictory"]]
    chg_pats = np.array([c["patient_pseudo_id"] for c in chg])
    con_pats = np.array([c["patient_pseudo_id"] for c in con])
    return {
        "n_cases": len(cases),
        "n_changed": len(chg),
        "n_concordant": len(con),
        "n_patients": len({c["patient_pseudo_id"] for c in cases}),
        "detection_sensitivity": boot_cluster_mean(np.array([int(c["pred_idx"] > 0) for c in chg]), chg_pats, n_boot=n_boot, seed=seed),
        "exact_sentence_localization_acc": boot_cluster_mean(np.array([int(c["pred_idx"] == c["gt_sentence_idx"]) for c in chg]), chg_pats, n_boot=n_boot, seed=seed),
        "concordant_false_alarm_rate": boot_cluster_mean(np.array([int(c["pred_idx"] != 0) for c in con]), con_pats, n_boot=n_boot, seed=seed),
    }


def score_vqa_pair(base_items: list[dict], mit6_items: list[dict], n_boot: int, seed: int) -> dict:
    b_map = {r["qid"]: r for r in base_items}
    m_map = {r["qid"]: r for r in mit6_items}
    qids = [q for q in b_map if q in m_map]
    b_list = [b_map[q] for q in qids]
    m_list = [m_map[q] for q in qids]

    def _agg(sub_b: list[dict], sub_m: list[dict], key: str) -> dict:
        vb = np.array([float(x[key]) for x in sub_b])
        vm = np.array([float(x[key]) for x in sub_m])
        cl = np.array([x["image_id"] for x in sub_b])
        return {
            "base": boot_cluster_mean(vb, cl, n_boot=n_boot, seed=seed),
            "mit6": boot_cluster_mean(vm, cl, n_boot=n_boot, seed=seed),
            "delta_mit6_minus_base": boot_cluster_mean(vm - vb, cl, n_boot=n_boot, seed=seed),
        }

    closed_b = [x for x in b_list if x["answer_type"] == "CLOSED"]
    closed_m = [x for x in m_list if x["answer_type"] == "CLOSED"]
    open_b = [x for x in b_list if x["answer_type"] != "CLOSED"]
    open_m = [x for x in m_list if x["answer_type"] != "CLOSED"]

    return {
        "n_total": len(qids),
        "n_closed": len(closed_b),
        "n_open": len(open_b),
        "n_images": len({x["image_id"] for x in b_list}),
        "closed_accuracy": _agg(closed_b, closed_m, "closed_acc") if closed_b else None,
        "open_token_f1": _agg(open_b, open_m, "token_f1") if open_b else None,
        "open_token_recall": _agg(open_b, open_m, "token_recall") if open_b else None,
        "open_exact_match": _agg(open_b, open_m, "exact_match") if open_b else None,
        "all_token_f1": _agg(b_list, m_list, "token_f1"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("27b", "4b"), default="27b")
    ap.add_argument("--lora-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--pairs", type=Path, default=ROOT / "work/modalens-runs/pairs/mimic_test.json")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA H200, bf16")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    started = datetime.now(timezone.utc)
    model_id, revision = resolve_model_spec(args.model)
    lora_dir = args.lora_dir or (ROOT / f"work/modalens-runs/wave5/mit6_lora_{args.model}/adapter_final")
    work_dir = args.work_dir or (ROOT / f"work/modalens-runs/wave6/g1_antiforgetting_{args.model}")
    work_dir.mkdir(parents=True, exist_ok=True)

    all_pairs = [Pair(**r) for r in json.loads(args.pairs.read_text(encoding="utf-8"))]
    p41_pairs, _ = stratified_subsample(all_pairs, 400, args.seed, 0.75)
    if args.limit is not None:
        p41_pairs = p41_pairs[: args.limit]

    vqarad_items = load_vqarad_test()
    slake_items = load_slake_en_test()
    if args.limit is not None:
        vqarad_items = vqarad_items[: args.limit]
        slake_items = slake_items[: args.limit]

    if not args.summarize:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            revision=revision,
            dtype=torch.bfloat16,
        ).to("cuda")
        model.eval()
        print(f"[g1:{args.model}] Loaded base {model_id}", flush=True)

        # Base pass: VQA-RAD + SLAKE always; for 4b also run base P4.1/P4.2 (27b already saved on disk!)
        run_vqa_dataset(
            name="vqarad", tag="base", items=vqarad_items, model=model, processor=processor,
            batch_size=args.batch_size, out_path=work_dir / "vqarad_base.json",
        )
        run_vqa_dataset(
            name="slake", tag="base", items=slake_items, model=model, processor=processor,
            batch_size=args.batch_size, out_path=work_dir / "slake_base.json",
        )
        if args.model == "4b":
            run_p41_arms(
                tag="base", pairs=p41_pairs, arms=["prior_report", "no_report"],
                model=model, processor=processor, batch_size=max(8, args.batch_size // 2), out_dir=work_dir,
            )
            run_p42_tasks(
                tag="base", model=model, processor=processor, batch_size=args.batch_size,
                out_dir=work_dir, limit=args.limit,
            )

        # Load MIT-6 adapter in-place and run all 4 benchmarks!
        model, backend = load_lora_adapter(model, lora_dir)
        model.eval()
        print(f"[g1:{args.model}] Loaded MIT-6 LoRA ({backend}) from {lora_dir}", flush=True)

        run_vqa_dataset(
            name="vqarad", tag="mit6", items=vqarad_items, model=model, processor=processor,
            batch_size=args.batch_size, out_path=work_dir / "vqarad_mit6.json",
        )
        run_vqa_dataset(
            name="slake", tag="mit6", items=slake_items, model=model, processor=processor,
            batch_size=args.batch_size, out_path=work_dir / "slake_mit6.json",
        )
        run_p41_arms(
            tag="mit6", pairs=p41_pairs, arms=["prior_report", "no_report"],
            model=model, processor=processor, batch_size=max(8, args.batch_size // 2), out_dir=work_dir,
        )
        run_p42_tasks(
            tag="mit6", model=model, processor=processor, batch_size=args.batch_size,
            out_dir=work_dir, limit=args.limit,
        )

    # Summarize everything
    chex: dict[tuple[str, str], dict[str, int]] = {}
    need_keys = set()
    pair_keys: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
    for p in p41_pairs:
        mo = STUDY_RE.search(p.concordant_image_id).group(1).split("/")
        ms = STUDY_RE.search(p.discordant_image_id).group(1).split("/")
        ko = (mo[1][1:], mo[2][1:])
        ks = (ms[1][1:], ms[2][1:])
        need_keys.update([ko, ks])
        pair_keys[pseudonymize_id(p.case_id, "case")] = (ko, ks)
    with gzip.open(CHEXPERT_CSV_GZ, "rt") as f:
        for row in csv.DictReader(f):
            k = (row["subject_id"], row["study_id"])
            if k in need_keys:
                chex[k] = {fn: (1 if row[fn] == "1.0" else 0) for fn in FINDINGS_13}

    # Load P4.1 base vs mit6
    p41_summary = {}
    for arm in ("prior_report", "no_report"):
        base_fp = (P41_BASE_DIR / f"arm_{arm}.json") if args.model == "27b" else (work_dir / f"p41_base_{arm}.json")
        mit6_fp = work_dir / f"p41_mit6_{arm}.json"
        b_cases = json.loads(base_fp.read_text(encoding="utf-8"))["cases"][: len(p41_pairs)]
        m_cases = json.loads(mit6_fp.read_text(encoding="utf-8"))["cases"][: len(p41_pairs)]
        p41_summary[f"base_{arm}"] = score_p41_cases(b_cases, pair_keys, chex, args.n_boot, args.seed)
        p41_summary[f"mit6_{arm}"] = score_p41_cases(m_cases, pair_keys, chex, args.n_boot, args.seed)

    # Load P4.2a & P4.2b base vs mit6
    p42a_summary = {}
    for arm in ("prior_report", "no_report"):
        base_fp = (P42_BASE_DIR / f"p42a_{arm}.json") if args.model == "27b" else (work_dir / f"p42a_base_{arm}.json")
        mit6_fp = work_dir / f"p42a_mit6_{arm}.json"
        b_cases = json.loads(base_fp.read_text(encoding="utf-8"))["cases"]
        m_cases = json.loads(mit6_fp.read_text(encoding="utf-8"))["cases"]
        if args.limit is not None:
            b_cases = b_cases[: args.limit]
            m_cases = m_cases[: args.limit]
        p42a_summary[f"base_{arm}"] = score_p42a_cases(b_cases, args.n_boot, args.seed)
        p42a_summary[f"mit6_{arm}"] = score_p42a_cases(m_cases, args.n_boot, args.seed)

    p42b_base_fp = (P42_BASE_DIR / "p42b_prior_report.json") if args.model == "27b" else (work_dir / "p42b_base_prior_report.json")
    p42b_mit6_fp = work_dir / "p42b_mit6_prior_report.json"
    p42b_b = json.loads(p42b_base_fp.read_text(encoding="utf-8"))["cases"]
    p42b_m = json.loads(p42b_mit6_fp.read_text(encoding="utf-8"))["cases"]
    if args.limit is not None:
        p42b_b = p42b_b[: args.limit]
        p42b_m = p42b_m[: args.limit]
    p42b_summary = {
        "base_prior_report": score_p42b_cases(p42b_b, args.n_boot, args.seed),
        "mit6_prior_report": score_p42b_cases(p42b_m, args.n_boot, args.seed),
    }

    vqarad_summary = score_vqa_pair(
        json.loads((work_dir / "vqarad_base.json").read_text(encoding="utf-8"))["items"],
        json.loads((work_dir / "vqarad_mit6.json").read_text(encoding="utf-8"))["items"],
        args.n_boot,
        args.seed,
    )
    slake_summary = score_vqa_pair(
        json.loads((work_dir / "slake_base.json").read_text(encoding="utf-8"))["items"],
        json.loads((work_dir / "slake_mit6.json").read_text(encoding="utf-8"))["items"],
        args.n_boot,
        args.seed,
    )

    summary = {
        "experiment": f"Wave 6 G1 MIT-6 Anti-Forgetting and Non-Binary Transfer (MedGemma-{args.model.upper()})",
        "model": model_id,
        "revision": revision,
        "lora_dir": str(lora_dir.relative_to(ROOT)) if lora_dir.is_relative_to(ROOT) else str(lora_dir),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "p41_open_ended": p41_summary,
        "p42a_laterality": p42a_summary,
        "p42b_contradiction_localization": p42b_summary,
        "vqarad_test": vqarad_summary,
        "slake_en_test": slake_summary,
    }
    write_strict_json(work_dir / "summary.json", summary, context=f"g1:{args.model}:summary")

    print(
        f"[g1:{args.model}] DONE | "
        f"P4.1(+R) disc_acc {p41_summary['base_prior_report']['changed_finding_discordant_acc']['point']*100:.2f}% -> {p41_summary['mit6_prior_report']['changed_finding_discordant_acc']['point']*100:.2f}% | "
        f"P4.2a(+R) disc_acc {p42a_summary['base_prior_report']['discordant_change_accuracy']['point']*100:.2f}% -> {p42a_summary['mit6_prior_report']['discordant_change_accuracy']['point']*100:.2f}% | "
        f"P4.2b det_sens {p42b_summary['base_prior_report']['detection_sensitivity']['point']*100:.2f}% -> {p42b_summary['mit6_prior_report']['detection_sensitivity']['point']*100:.2f}% | "
        f"VQA-RAD closed {vqarad_summary['closed_accuracy']['base']['point']*100:.2f}% -> {vqarad_summary['closed_accuracy']['mit6']['point']*100:.2f}% | "
        f"SLAKE closed {slake_summary['closed_accuracy']['base']['point']*100:.2f}% -> {slake_summary['closed_accuracy']['mit6']['point']*100:.2f}%",
        flush=True,
    )

    if args.write_record:
        p41b, p41m = p41_summary["base_prior_report"], p41_summary["mit6_prior_report"]
        p42ab, p42am = p42a_summary["base_prior_report"], p42a_summary["mit6_prior_report"]
        p42bb, p42bm = p42b_summary["base_prior_report"], p42b_summary["mit6_prior_report"]
        tex = (
            "\\begin{tabular}{lccc}\n\\toprule\n"
            f"Benchmark (MedGemma-{args.model.upper()}) & Base & MIT-6 & Delta \\\\\n\\midrule\n"
            f"P4.1 Open-Ended (+R) Disc. Acc & {p41b['changed_finding_discordant_acc']['point']*100:.2f}\\% & {p41m['changed_finding_discordant_acc']['point']*100:.2f}\\% & {(p41m['changed_finding_discordant_acc']['point']-p41b['changed_finding_discordant_acc']['point'])*100:+.2f} pp \\\\\n"
            f"P4.1 Open-Ended (+R) Prior Jaccard & {p41b['prior_jaccard_overlap']['point']*100:.2f}\\% & {p41m['prior_jaccard_overlap']['point']*100:.2f}\\% & {(p41m['prior_jaccard_overlap']['point']-p41b['prior_jaccard_overlap']['point'])*100:+.2f} pp \\\\\n"
            f"P4.2a 4-Way Laterality (+R) Flip & {p42ab['laterality_flip_rate']['point']*100:.2f}\\% & {p42am['laterality_flip_rate']['point']*100:.2f}\\% & {(p42am['laterality_flip_rate']['point']-p42ab['laterality_flip_rate']['point'])*100:+.2f} pp \\\\\n"
            f"P4.2a 4-Way Laterality (+R) Disc. Acc & {p42ab['discordant_change_accuracy']['point']*100:.2f}\\% & {p42am['discordant_change_accuracy']['point']*100:.2f}\\% & {(p42am['discordant_change_accuracy']['point']-p42ab['discordant_change_accuracy']['point'])*100:+.2f} pp \\\\\n"
            f"P4.2b Contradiction Det. Sens. & {p42bb['detection_sensitivity']['point']*100:.2f}\\% & {p42bm['detection_sensitivity']['point']*100:.2f}\\% & {(p42bm['detection_sensitivity']['point']-p42bb['detection_sensitivity']['point'])*100:+.2f} pp \\\\\n"
            f"P4.2b Exact Sentence Acc & {p42bb['exact_sentence_localization_acc']['point']*100:.2f}\\% & {p42bm['exact_sentence_localization_acc']['point']*100:.2f}\\% & {(p42bm['exact_sentence_localization_acc']['point']-p42bb['exact_sentence_localization_acc']['point'])*100:+.2f} pp \\\\\n"
            f"VQA-RAD Test Closed Acc (n={vqarad_summary['n_closed']}) & {vqarad_summary['closed_accuracy']['base']['point']*100:.2f}\\% & {vqarad_summary['closed_accuracy']['mit6']['point']*100:.2f}\\% & {vqarad_summary['closed_accuracy']['delta_mit6_minus_base']['point']*100:+.2f} pp \\\\\n"
            f"VQA-RAD Test Open F1 (n={vqarad_summary['n_open']}) & {vqarad_summary['open_token_f1']['base']['point']*100:.2f}\\% & {vqarad_summary['open_token_f1']['mit6']['point']*100:.2f}\\% & {vqarad_summary['open_token_f1']['delta_mit6_minus_base']['point']*100:+.2f} pp \\\\\n"
            f"SLAKE En Test Closed Acc (n={slake_summary['n_closed']}) & {slake_summary['closed_accuracy']['base']['point']*100:.2f}\\% & {slake_summary['closed_accuracy']['mit6']['point']*100:.2f}\\% & {slake_summary['closed_accuracy']['delta_mit6_minus_base']['point']*100:+.2f} pp \\\\\n"
            f"SLAKE En Test Open F1 (n={slake_summary['n_open']}) & {slake_summary['open_token_f1']['base']['point']*100:.2f}\\% & {slake_summary['open_token_f1']['mit6']['point']*100:.2f}\\% & {slake_summary['open_token_f1']['delta_mit6_minus_base']['point']*100:+.2f} pp \\\\\n"
            "\\bottomrule\n\\end{tabular}\n"
        )
        pairs_sha = sha256_file(args.pairs)
        write_schema_valid_record(
            dataset_subdir="mimic-cxr",
            slug=f"mimic-cxr-w6-g1-antiforgetting-mg{args.model}",
            task=f"Wave 6 G1 MIT-6 Anti-Forgetting and Non-Binary Transfer (MedGemma-{args.model.upper()}): P4.1 open-ended report generation, P4.2a 4-way laterality, P4.2b contradiction localization, VQA-RAD test, and SLAKE English test (Base vs MIT-6).",
            command=[f"python scripts/run_wave6_gpu_g1_antiforgetting.py --model {args.model} --summarize --write-record"],
            model_name=model_id,
            model_revision=revision,
            readout="generated_free_text",
            prompt_version="Zero-shot transfer of binary MIT-6 LoRA (r=16, alpha=32) to open-ended radiology generation, 4-way laterality, contradiction localization, VQA-RAD, and SLAKE",
            answer_labels=["free_text", "laterality_4way", "sentence_idx", "vqa_closed_open"],
            dataset_name="mimic-cxr+vqa-rad+slake",
            dataset_source="MIMIC-CXR held-out test (P4.1 n=400, P4.2a n=400, P4.2b n=369) + VQA-RAD official test (n=451) + SLAKE English test (n=1,061)",
            manifest_sha256=pairs_sha,
            pairs_sha256=pairs_sha,
            n_cases=len(p41_pairs) + len(vqarad_items) + len(slake_items),
            seed=args.seed,
            split_policy="Zero overlap with MIT-6 train/val patients; VQA-RAD and SLAKE are external multi-organ medical VQA benchmarks.",
            hardware_note=args.hardware_note,
            summary_payload=summary,
            tables_tex=tex,
            top_metrics={
                "p41_base_prior_disc_acc": p41b["changed_finding_discordant_acc"]["point"],
                "p41_mit6_prior_disc_acc": p41m["changed_finding_discordant_acc"]["point"],
                "p42a_base_prior_disc_acc": p42ab["discordant_change_accuracy"]["point"],
                "p42a_mit6_prior_disc_acc": p42am["discordant_change_accuracy"]["point"],
                "p42b_base_det_sens": p42bb["detection_sensitivity"]["point"],
                "p42b_mit6_det_sens": p42bm["detection_sensitivity"]["point"],
                "vqarad_base_closed_acc": vqarad_summary["closed_accuracy"]["base"]["point"],
                "vqarad_mit6_closed_acc": vqarad_summary["closed_accuracy"]["mit6"]["point"],
                "vqarad_base_open_f1": vqarad_summary["open_token_f1"]["base"]["point"],
                "vqarad_mit6_open_f1": vqarad_summary["open_token_f1"]["mit6"]["point"],
                "slake_base_closed_acc": slake_summary["closed_accuracy"]["base"]["point"],
                "slake_mit6_closed_acc": slake_summary["closed_accuracy"]["mit6"]["point"],
                "slake_base_open_f1": slake_summary["open_token_f1"]["base"]["point"],
                "slake_mit6_open_f1": slake_summary["open_token_f1"]["mit6"]["point"],
            },
            limitations=[
                "MIT-6 LoRA was trained solely on binary MIMIC-CXR counterfactual pairs; P4.1, P4.2a/b, VQA-RAD, and SLAKE measure zero-shot non-binary transfer and general medical VQA retention."
            ],
            input_files=[args.pairs, lora_dir / "mit6_adapter_meta.json", VQARAD_JSON, SLAKE_JSON],
            started_at=started,
        )


if __name__ == "__main__":
    main()
