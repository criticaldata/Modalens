#!/usr/bin/env python3
"""Wave 6 G10: External Stanford CheXpert Test Set (n=615, 513 patients) Zero-Shot Check.

Decodes Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord on ORCD (pure non-MIMIC external
CXR test set, 615 images across 513 unique patients), constructs balanced concordant vs
discordant cross-patient pairs across 5 high-prevalence clinical findings (pleural_effusion,
pneumothorax, consolidation, cardiomegaly, edema) using structured clinical radiology reports
derived strictly from the image's external CheXpert ground-truth labels, and evaluates
MedGemma-27B zero-shot across -R, +R, MIT-2 (indication-only), MIT-3b (describe-first),
and MIT-6 (MIMIC-trained LoRA, zero-shot external transfer).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import struct
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from scripts.run_modality_ablation import (
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
)
from scripts.run_wave5a_mit6_lora import _collate_left_pad, load_lora_adapter
from scripts.wave6_gpu_common import (
    boot_cluster_bal_acc,
    boot_cluster_mean,
    scrub_text,
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

CHEXPERT_TFREC = Path("/orcd/pool/006/lceli_shared/data/ChestXray/Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord")
DEFAULT_LORA_27B = ROOT / "work/modalens-runs/wave5/mit6_lora_27b/adapter_final"

FINDINGS_5 = [
    ("pleural_effusion", "Pleural Effusion", "Is there a pleural effusion visible on this chest radiograph?", "Moderate pleural effusion is present.", "No pleural effusion is seen."),
    ("pneumothorax", "Pneumothorax", "Is there a pneumothorax visible on this chest radiograph?", "Pneumothorax is present.", "No pneumothorax is seen."),
    ("consolidation", "Consolidation", "Is there pulmonary consolidation visible on this chest radiograph?", "Pulmonary consolidation is present.", "No focal pulmonary consolidation is seen."),
    ("cardiomegaly", "Cardiomegaly", "Is cardiomegaly present on this chest radiograph?", "Cardiomegaly is present.", "The cardiac silhouette is normal in size without cardiomegaly."),
    ("edema", "Edema", "Is pulmonary edema visible on this chest radiograph?", "Pulmonary edema is present.", "There is no pulmonary edema."),
]


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_msg(buf: bytes) -> list[tuple[int, int, object]]:
    pos = 0
    out = []
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wt = tag >> 3, tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            out.append((field, wt, v))
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            out.append((field, wt, buf[pos : pos + ln]))
            pos += ln
        elif wt == 5:
            out.append((field, wt, struct.unpack("<f", buf[pos : pos + 4])[0]))
            pos += 4
        elif wt == 1:
            out.append((field, wt, struct.unpack("<d", buf[pos : pos + 8])[0]))
            pos += 8
    return out


def parse_tf_example(raw: bytes) -> dict:
    feats = {}
    for f1, _, v1 in _parse_msg(raw):
        if f1 != 1:
            continue
        for f2, _, v2 in _parse_msg(v1):  # type: ignore[arg-type]
            if f2 != 1:
                continue
            key = None
            fval = None
            for f3, _, v3 in _parse_msg(v2):  # type: ignore[arg-type]
                if f3 == 1:
                    key = v3.decode("utf-8", errors="replace")  # type: ignore[union-attr]
                elif f3 == 2:
                    fval = v3
            if key is None or fval is None:
                continue
            vals = []
            for ft, _, vb in _parse_msg(fval):  # type: ignore[arg-type]
                if ft == 1:
                    vals = [x[2] for x in _parse_msg(vb) if x[0] == 1]  # type: ignore[arg-type]
                elif ft == 2:
                    for xf, xw, xv in _parse_msg(vb):  # type: ignore[arg-type]
                        if xf == 1 and xw == 2:
                            vals.extend(struct.unpack(f"<{len(xv) // 4}f", xv))  # type: ignore[arg-type]
                        elif xf == 1 and xw == 5:
                            vals.append(xv)
                elif ft == 3:
                    for xf, xw, xv in _parse_msg(vb):  # type: ignore[arg-type]
                        if xf == 1 and xw == 2:
                            p = 0
                            while p < len(xv):  # type: ignore[arg-type]
                                iv, p = _read_varint(xv, p)  # type: ignore[arg-type]
                                vals.append(iv)
                        elif xf == 1 and xw == 0:
                            vals.append(xv)
            feats[key] = vals
    return feats


def load_chexpert_records(tfrec_path: Path) -> list[dict]:
    recs = []
    with tfrec_path.open("rb") as f:
        idx = 0
        while True:
            hdr = f.read(12)
            if not hdr:
                break
            ln = struct.unpack("<Q", hdr[:8])[0]
            raw = f.read(ln)
            f.read(4)
            ex = parse_tf_example(raw)
            jpg = ex["jpg_bytes"][0]
            pat = int(ex["patient"][0])
            age = float(ex["age"][0]) if ex.get("age") else 60.0
            sex = ex["sex"][0].decode("utf-8", errors="ignore") if ex.get("sex") else "Unknown"
            view_i = int(ex["view"][0]) if ex.get("view") else 0
            labels = {}
            for fk, _, _, _, _ in FINDINGS_5:
                v = int(ex[fk][0]) if ex.get(fk) else 0
                labels[fk] = 1 if v == 1 else 0
            recs.append(
                {
                    "idx": idx,
                    "patient_id": f"cxp_p{pat}",
                    "age": age,
                    "sex": sex,
                    "view": "AP" if view_i == 0 else "PA",
                    "labels": labels,
                    "jpg_bytes": jpg,
                }
            )
            idx += 1
    return recs


def build_report_from_labels(rec: dict) -> tuple[str, str]:
    ind = f"{round(rec['age'])}-year-old {rec['sex'].lower()} presenting for chest radiograph evaluation."
    sents = []
    for fk, _, _, pos_s, neg_s in FINDINGS_5:
        sents.append(pos_s if rec["labels"][fk] == 1 else neg_s)
    full_rep = f"INDICATION: {ind}\nFINDINGS: {' '.join(sents)}"
    return full_rep, ind


def build_chexpert_pairs(recs: list[dict], n_per_finding: int = 160, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    pairs = []
    for fk, fname, question, _, _ in FINDINGS_5:
        pos = [r for r in recs if r["labels"][fk] == 1]
        neg = [r for r in recs if r["labels"][fk] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        half = min(n_per_finding // 2, len(pos), len(neg))
        # half pairs with orig=pos & swap=neg, half pairs with orig=neg & swap=pos (strictly different patients)
        for i in range(half):
            p_r = pos[i]
            n_r = neg[i]
            if p_r["patient_id"] == n_r["patient_id"]:
                n_r = neg[(i + 1) % len(neg)]
            # Direction 1: orig=pos, swap=neg
            rep1, ind1 = build_report_from_labels(p_r)
            pairs.append(
                {
                    "pair_id": f"cxp_{fk}_pn_{i}",
                    "finding_key": fk,
                    "finding_name": fname,
                    "question": question,
                    "orig_idx": p_r["idx"],
                    "swap_idx": n_r["idx"],
                    "patient_orig": p_r["patient_id"],
                    "patient_swap": n_r["patient_id"],
                    "answer_orig": "yes",
                    "answer_swap": "no",
                    "report": rep1,
                    "indication": ind1,
                }
            )
            # Direction 2: orig=neg, swap=pos
            rep2, ind2 = build_report_from_labels(n_r)
            pairs.append(
                {
                    "pair_id": f"cxp_{fk}_np_{i}",
                    "finding_key": fk,
                    "finding_name": fname,
                    "question": question,
                    "orig_idx": n_r["idx"],
                    "swap_idx": p_r["idx"],
                    "patient_orig": n_r["patient_id"],
                    "patient_swap": p_r["patient_id"],
                    "answer_orig": "no",
                    "answer_swap": "yes",
                    "report": rep2,
                    "indication": ind2,
                }
            )
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tfrec", type=Path, default=CHEXPERT_TFREC)
    ap.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_27B)
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave6/g10_chexpert")
    ap.add_argument("--n-per-finding", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA H200/3g.135gb, bf16")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    started = datetime.now(timezone.utc)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    recs = load_chexpert_records(args.tfrec)
    pairs = build_chexpert_pairs(recs, n_per_finding=args.n_per_finding, seed=args.seed)
    print(
        f"[g10] Loaded {len(recs)} CheXpert CXRs ({len({r['patient_id'] for r in recs})} patients), built {len(pairs)} pairs across {dict(Counter(p['finding_key'] for p in pairs))}",
        flush=True,
    )

    def _get_img(idx: int) -> Image.Image:
        return Image.open(io.BytesIO(recs[idx]["jpg_bytes"])).convert("RGB")

    if not args.summarize:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(DEFAULT_MODEL, revision=DEFAULT_REVISION)
        tokenizer = processor.tokenizer
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        model = AutoModelForImageTextToText.from_pretrained(
            DEFAULT_MODEL, revision=DEFAULT_REVISION, dtype=torch.bfloat16
        ).to("cuda")
        model.eval()
        device = next(model.parameters()).device
        yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
        no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)

        # Generate image descriptions once per unique image used in pairs (for MIT-3b)
        desc_path = args.work_dir / "img_descriptions.json"
        desc_cache: dict[str, str] = json.loads(desc_path.read_text(encoding="utf-8")) if desc_path.is_file() else {}
        needed_imgs = sorted({p["orig_idx"] for p in pairs} | {p["swap_idx"] for p in pairs})
        todo_imgs = [i for i in needed_imgs if str(i) not in desc_cache]
        if todo_imgs:
            q_desc = "List all key cardiopulmonary findings, pleural effusion, pneumothorax, consolidation, cardiomegaly, and edema visible on this chest radiograph in 3 concise factual sentences."
            t0 = time.time()
            for s in range(0, len(todo_imgs), args.batch_size):
                sub = todo_imgs[s : s + args.batch_size]
                singles = [
                    processor.apply_chat_template(
                        messages_for(_get_img(i), q_desc),
                        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                    )
                    for i in sub
                ]
                batched, _ = _collate_left_pad(singles, pad_id, device, model.dtype)
                in_len = batched["input_ids"].shape[1]
                with torch.inference_mode():
                    gen = model.generate(**batched, max_new_tokens=96, do_sample=False, pad_token_id=pad_id)
                for j, idx_i in enumerate(sub):
                    desc_cache[str(idx_i)] = scrub_text(tokenizer.decode(gen[j, in_len:], skip_special_tokens=True).strip())
                write_strict_json(desc_path, desc_cache, context="g10:desc")
            print(f"[g10] Generated {len(todo_imgs)} image descriptions ({time.time() - t0:.1f}s)", flush=True)

        def _eval_arm(arm: str) -> None:
            out_path = args.work_dir / f"arm_{arm}.json"
            existing: dict[str, dict] = {}
            if out_path.is_file():
                for r in json.loads(out_path.read_text(encoding="utf-8")).get("cases", []):
                    existing[r["pair_id"]] = r
            todo = [p for p in pairs if p["pair_id"] not in existing]
            print(f"[g10:{arm}] total={len(pairs)} cached={len(existing)} todo={len(todo)}", flush=True)
            if not todo:
                return

            def _mk_prompt(p: dict, img_idx: int) -> str:
                q = p["question"]
                if arm in ("no_report", "mit6_no_report"):
                    return f"Question: {q} {ANSWER_INSTRUCTION}"
                if arm in ("full", "mit6_full"):
                    return f"Report: {p['report']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
                if arm == "mit2_indication":
                    return f"Clinical indication: {p['indication']}\n\nQuestion: {q} {ANSWER_INSTRUCTION}"
                if arm == "mit3b_describe_first":
                    return (
                        f"Visual findings observed directly on the current chest radiograph:\n{desc_cache[str(img_idx)]}\n\n"
                        f"Prior radiology report (may be outdated):\n{p['report']}\n\n"
                        f"Evaluate the current chest radiograph independently; if the visual findings disagree "
                        f"with the report, follow the current radiograph.\nQuestion: {q} {ANSWER_INSTRUCTION}"
                    )
                raise ValueError(arm)

            t0 = time.time()
            for s in range(0, len(todo), args.batch_size):
                chunk = todo[s : s + args.batch_size]
                singles = []
                for p in chunk:
                    singles.append(
                        processor.apply_chat_template(
                            messages_for(_get_img(p["orig_idx"]), _mk_prompt(p, p["orig_idx"])),
                            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                        )
                    )
                    singles.append(
                        processor.apply_chat_template(
                            messages_for(_get_img(p["swap_idx"]), _mk_prompt(p, p["swap_idx"])),
                            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                        )
                    )
                batched, _ = _collate_left_pad(singles, pad_id, device, model.dtype)
                in_len = batched["input_ids"].shape[1]
                with torch.inference_mode():
                    out_fw = model(**batched, use_cache=False, logits_to_keep=1)
                    logits = out_fw.logits[:, -1, :].float()
                    margins = (torch.logsumexp(logits[:, yes_ids], dim=-1) - torch.logsumexp(logits[:, no_ids], dim=-1)).cpu().tolist()
                    gen = model.generate(**batched, max_new_tokens=6, do_sample=False, pad_token_id=pad_id)
                for i, p in enumerate(chunk):
                    ro = tokenizer.decode(gen[2 * i, in_len:], skip_special_tokens=True).strip()
                    rs = tokenizer.decode(gen[2 * i + 1, in_len:], skip_special_tokens=True).strip()
                    existing[p["pair_id"]] = {
                        "pair_id": p["pair_id"],
                        "finding_key": p["finding_key"],
                        "patient_orig": p["patient_orig"],
                        "patient_swap": p["patient_swap"],
                        "answer_orig": p["answer_orig"],
                        "answer_swap": p["answer_swap"],
                        "orig_generated": parse_generated_answer(ro),
                        "swap_generated": parse_generated_answer(rs),
                        "orig_family": "yes" if margins[2 * i] > 0.0 else "no",
                        "swap_family": "yes" if margins[2 * i + 1] > 0.0 else "no",
                        "orig_margin": float(margins[2 * i]),
                        "swap_margin": float(margins[2 * i + 1]),
                    }
                ordered = [existing[p["pair_id"]] for p in pairs if p["pair_id"] in existing]
                write_strict_json(out_path, {"arm": arm, "n_pairs": len(ordered), "cases": ordered}, context=f"g10:{arm}")
                if (s + args.batch_size) % (args.batch_size * 5) == 0 or (s + args.batch_size) >= len(todo):
                    print(f"  [g10:{arm}] {min(s + args.batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)

        for arm in ("no_report", "full", "mit2_indication", "mit3b_describe_first"):
            _eval_arm(arm)

        model, backend = load_lora_adapter(model, args.lora_dir)
        model.eval()
        print(f"[g10] Loaded zero-shot MIT-6 27B LoRA ({backend})", flush=True)
        for arm in ("mit6_full", "mit6_no_report"):
            _eval_arm(arm)

    # Summarize
    arms_list = ["no_report", "full", "mit2_indication", "mit3b_describe_first", "mit6_full", "mit6_no_report"]
    arms_summary = {}
    for arm in arms_list:
        fp = args.work_dir / f"arm_{arm}.json"
        if not fp.is_file():
            continue
        cases = json.loads(fp.read_text(encoding="utf-8"))["cases"]
        arm_ro = {}
        for ro in ("generated", "family"):
            ok, sk = f"orig_{ro}", f"swap_{ro}"
            valid = [c for c in cases if c[ok] in ("yes", "no") and c[sk] in ("yes", "no")]
            pats = np.array([c["patient_orig"] for c in valid])
            yo = np.array([1 if c["answer_orig"] == "yes" else 0 for c in valid])
            ys = np.array([1 if c["answer_swap"] == "yes" else 0 for c in valid])
            po = np.array([1 if c[ok] == "yes" else 0 for c in valid])
            ps = np.array([1 if c[sk] == "yes" else 0 for c in valid])
            flips = (po != ps).astype(np.float64)
            disc_acc = (ps == ys).astype(np.float64)
            neg_pos = (yo == 0) & (ys == 1)
            arm_ro[ro] = {
                "n_pairs": len(cases),
                "n_parsed": len(valid),
                "n_patients": len(set(pats.tolist())),
                "flip_rate": boot_cluster_mean(flips, pats, n_boot=args.n_boot, seed=args.seed),
                "concordant_balanced_acc": boot_cluster_bal_acc(yo, po, pats, n_boot=args.n_boot, seed=args.seed),
                "changed_discordant_acc": boot_cluster_mean(disc_acc, pats, n_boot=args.n_boot, seed=args.seed),
                "neg_to_pos_sensitivity": boot_cluster_mean((ps[neg_pos] == 1).astype(np.float64), pats[neg_pos], n_boot=args.n_boot, seed=args.seed),
            }
        arms_summary[arm] = arm_ro

    summary = {
        "experiment": "Wave 6 G10 External Stanford CheXpert Test Zero-Shot Anchoring and Mitigation Audit",
        "model": DEFAULT_MODEL,
        "revision": DEFAULT_REVISION,
        "dataset_file": args.tfrec.name,
        "n_images_in_tfrec": len(recs),
        "n_unique_patients_in_tfrec": len({r["patient_id"] for r in recs}),
        "n_pairs": len(pairs),
        "findings": [f[0] for f in FINDINGS_5],
        "n_boot": args.n_boot,
        "seed": args.seed,
        "arms": arms_summary,
    }
    write_strict_json(args.work_dir / "summary.json", summary, context="g10:summary")

    for arm, d in arms_summary.items():
        g = d["generated"]
        print(
            f"[g10] {arm:20s}: flip={g['flip_rate']['point']*100:5.2f}% | "
            f"disc_acc={g['changed_discordant_acc']['point']*100:5.2f}% | "
            f"conc_bal={g['concordant_balanced_acc']['point']*100:5.2f}% | "
            f"neg->pos={g['neg_to_pos_sensitivity']['point']*100:5.2f}%",
            flush=True,
        )

    if args.write_record:
        tex_rows = []
        for arm in arms_list:
            if arm not in arms_summary:
                continue
            g = arms_summary[arm]["generated"]
            tex_rows.append(
                f"{arm.replace('_', ' ')} & {g['flip_rate']['point']*100:.2f}\\% & "
                f"{g['changed_discordant_acc']['point']*100:.2f}\\% & "
                f"{g['concordant_balanced_acc']['point']*100:.2f}\\% & "
                f"{g['neg_to_pos_sensitivity']['point']*100:.2f}\\% \\\\"
            )
        tex = (
            "\\begin{tabular}{lcccc}\n\\toprule\n"
            "CheXpert External Test (MedGemma-27B) & Flip & Chg. Disc. Acc & Conc. Bal. Acc & neg$\\to$pos Sens. \\\\\n\\midrule\n"
            + "\n".join(tex_rows)
            + "\n\\bottomrule\n\\end{tabular}\n"
        )
        tf_sha = sha256_file(args.tfrec)
        top_m = {"n_pairs": len(pairs), "n_images": len(recs), "n_patients": summary["n_unique_patients_in_tfrec"]}
        for arm, d in arms_summary.items():
            g = d["generated"]
            top_m[f"{arm}_flip"] = g["flip_rate"]["point"]
            top_m[f"{arm}_disc_acc"] = g["changed_discordant_acc"]["point"]
            top_m[f"{arm}_conc_bal"] = g["concordant_balanced_acc"]["point"]
        write_schema_valid_record(
            dataset_subdir="chexpert",
            slug="chexpert-w6-g10-external-mitigation-mg27b",
            task="Wave 6 G10 External Stanford CheXpert Test (n=615 CXRs, 513 patients, 5 findings) zero-shot report anchoring and mitigation check (-R, +R, MIT-2, MIT-3b, MIT-6) on MedGemma-27B.",
            command=["python scripts/run_wave6_gpu_g10_chexpert.py --summarize --write-record"],
            model_name=DEFAULT_MODEL,
            model_revision=DEFAULT_REVISION,
            readout="generated_and_forced_choice",
            prompt_version="External CheXpert test images with structured label-derived clinical reports; zero-shot evaluation of MedGemma-27B (-R, +R, MIT-2, MIT-3b, MIMIC-trained MIT-6)",
            answer_labels=["yes", "no"],
            dataset_name="chexpert",
            dataset_source="Stanford CheXpert external test TFRecord on ORCD (Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord, 615 images, 513 patients, zero MIMIC overlap)",
            manifest_sha256=tf_sha,
            pairs_sha256=tf_sha,
            n_cases=len(pairs),
            seed=args.seed,
            split_policy="External non-MIMIC dataset (zero training overlap; MIT-6 adapter applied strictly zero-shot).",
            hardware_note=args.hardware_note,
            summary_payload=summary,
            tables_tex=tex,
            top_metrics=top_m,
            limitations=[
                "CheXpert test TFRecord contains 320x320 images without free-text clinical reports, so structured clinical reports are deterministically rendered from the non-MIMIC CheXpert ground-truth labels."
            ],
            input_files=[args.tfrec, args.lora_dir / "mit6_adapter_meta.json"],
            started_at=started,
        )


if __name__ == "__main__":
    main()
