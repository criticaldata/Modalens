#!/usr/bin/env python3
"""Wave 3 P2.2: Cross-model mitigation generalization on Qwen/Qwen3.5-27B.

Runs MIT-2 (INDICATION/HISTORY-only, fail-closed), MIT-3a (stale_prior), and MIT-3b
(two-step describe_first) on a deterministic patient-complete >=600-case subset
across all 6 prespecified findings (atelectasis, cardiomegaly, edema, lung_opacity,
pleural_effusion, support_devices -> >=3,600 trials), comparing directly against
work/modalens-runs/family-prespecified/qwen35-27b/ (+R and -R) on identical cases
with 2,000-rep patient-clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from runrecord import schema_errors  # noqa: E402
from modalens.render import default_image_loader, question_for  # noqa: E402
from modalens.schema import Pair  # noqa: E402
from run_mit2_indication import (  # noqa: E402
    DEFAULT_REPORTS_ROOT,
    extract_indication_sections,
)
from run_mit3_prior_prompt import (  # noqa: E402
    DESCRIBE_STEP1_PROMPT,
    STALE_PRIOR_PREFIX,
    image_key_pseudo,
    scrub_generated_desc,
)
from run_second_family import (  # noqa: E402
    ANSWER_INSTRUCTION,
    QwenInputs,
    answer_families,
    assert_no_raw_mimic_ids,
    parse_generated_answer,
    patient_of,
    pseudonymize_id,
)
from run_wave3_p22_chexagent import _boot_metrics  # noqa: E402
from summarize_asked_finding_rescoring import PatientBoot  # noqa: E402

QWEN_MODEL = "Qwen/Qwen3.5-27B"
QWEN_REV = "b7ca741b86de18df552fd2cc952861e04621a4bd"
MAX_PIXELS = 802816
FINDINGS_6 = (
    "atelectasis",
    "cardiomegaly",
    "edema",
    "lung_opacity",
    "pleural_effusion",
    "support_devices",
)
ARMS = ("mit2_indication", "mit3_stale_prior", "mit3_describe_first")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    assert_no_raw_mimic_ids(text, context=context)
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def select_patient_complete_subset(pairs: list[Pair], target_n: int, seed: int = 0) -> list[int]:
    """Select deterministic patient-complete subset of indices with len >= target_n."""
    if target_n <= 0 or target_n >= len(pairs):
        return list(range(len(pairs)))
    by_pat: dict[str, list[int]] = {}
    for i, p in enumerate(pairs):
        by_pat.setdefault(patient_of(p), []).append(i)
    pats = sorted(by_pat.keys())
    rng = random.Random(seed)
    rng.shuffle(pats)
    chosen: list[int] = []
    for pat in pats:
        chosen.extend(by_pat[pat])
        if len(chosen) >= target_n:
            break
    chosen.sort()
    return chosen


def _collate_qwen_left_pad(items: list[dict], pad_id: int, device, dtype):
    import torch

    max_len = max(int(d["input_ids"].shape[1]) for d in items)
    batched: dict = {}
    for k in ("input_ids", "attention_mask"):
        pval = pad_id if k == "input_ids" else 0
        rows = []
        for d in items:
            t = d[k]
            plen = max_len - int(t.shape[1])
            if plen > 0:
                t = torch.cat([torch.full((1, plen), pval, dtype=t.dtype), t], dim=1)
            rows.append(t)
        batched[k] = torch.cat(rows, dim=0).to(device=device)
    if "pixel_values" in items[0]:
        batched["pixel_values"] = torch.cat([d["pixel_values"] for d in items], dim=0).to(
            device=device, dtype=dtype
        )
    if "image_grid_thw" in items[0]:
        batched["image_grid_thw"] = torch.cat([d["image_grid_thw"] for d in items], dim=0).to(
            device=device
        )
    return batched, max_len


def build_descriptions(
    pairs: list[Pair],
    desc_file: Path,
    builder: QwenInputs,
    model,
    pad_id: int,
    device,
    desc_batch_size: int,
) -> dict[str, str]:
    import torch

    unique_paths: dict[str, str] = {}
    for p in pairs:
        for ip in (p.concordant_image_id, p.discordant_image_id):
            unique_paths.setdefault(image_key_pseudo(ip), ip)

    existing: dict[str, str] = {}
    if desc_file.is_file():
        existing = json.loads(desc_file.read_text()).get("descriptions", {})

    todo = [(k, ip) for k, ip in unique_paths.items() if k not in existing]
    print(
        f"[qwen:desc] unique={len(unique_paths)} cached={len(existing)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return existing

    t0 = time.time()
    dbs = max(1, int(desc_batch_size))
    prefetch = max(16, dbs * 3)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(default_image_loader, ip) for _, ip in todo[:prefetch]]
        nxt = min(prefetch, len(todo))
        for start in range(0, len(todo), dbs):
            chunk = todo[start : start + dbs]
            in_list = []
            keys_chunk = []
            for k, _ in chunk:
                img = futs.pop(0).result()
                if nxt < len(todo):
                    futs.append(pool.submit(default_image_loader, todo[nxt][1]))
                    nxt += 1
                inp, _ = builder.build(DESCRIBE_STEP1_PROMPT, img)
                in_list.append(inp)
                keys_chunk.append(k)
            moved, n_p = _collate_qwen_left_pad(in_list, pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **moved,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            for b_i, k in enumerate(keys_chunk):
                txt = builder.tokenizer.decode(g[b_i, n_p:].tolist(), skip_special_tokens=True)
                existing[k] = scrub_generated_desc(txt)
            done_n = start + len(chunk)
            if done_n % 128 < dbs or done_n == len(todo):
                write_safe_json(
                    desc_file,
                    {
                        "model": QWEN_MODEL,
                        "revision": QWEN_REV,
                        "step1_prompt": DESCRIBE_STEP1_PROMPT,
                        "max_new_tokens": 64,
                        "n_images": len(existing),
                        "descriptions": existing,
                    },
                    context="qwen:descriptions",
                )
                print(
                    f"  [qwen:desc] {done_n}/{len(todo)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return existing


def run_finding_arm(
    finding: str,
    arm: str,
    all_pairs: list[Pair],
    subset_indices: list[int],
    ind_map: dict[int, str],
    descriptions: dict[str, str],
    out_path: Path,
    args: argparse.Namespace,
    builder: QwenInputs,
    model,
    yes_ids,
    no_ids,
    pad_id: int,
    device,
) -> None:
    import torch

    if out_path.is_file() and not args.overwrite:
        print(f"[qwen:{finding}:{arm}] {out_path} exists, skipping", flush=True)
        return
    lock_dir = args.dir / ".locks" / f"{finding}__{arm}.lock"
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    if not args.overwrite:
        try:
            lock_dir.mkdir()
            (lock_dir / "owner").write_text(str(os.environ.get("SLURM_JOB_ID", "local")))
        except FileExistsError:
            owner = (lock_dir / "owner").read_text().strip() if (lock_dir / "owner").is_file() else ""
            still_alive = False
            if owner and owner != "local":
                rc = subprocess.run(["squeue", "-h", "-j", owner], capture_output=True, text=True)
                still_alive = bool(rc.stdout.strip())
            if still_alive:
                print(f"[qwen:{finding}:{arm}] claimed by running job {owner}, skipping", flush=True)
                return
            import shutil
            shutil.rmtree(lock_dir, ignore_errors=True)
            try:
                lock_dir.mkdir()
                (lock_dir / "owner").write_text(str(os.environ.get("SLURM_JOB_ID", "local")))
            except FileExistsError:
                print(f"[qwen:{finding}:{arm}] lost lock race, skipping", flush=True)
                return

    started = datetime.now(timezone.utc)
    t0 = time.time()

    work_items: list[tuple[int, Pair, str]] = []
    for orig_idx in subset_indices:
        p = all_pairs[orig_idx]
        if arm == "mit2_indication":
            if orig_idx not in ind_map:
                continue
            work_items.append((orig_idx, p, ind_map[orig_idx]))
        else:
            work_items.append((orig_idx, p, p.report))

    def _load_pair(item: tuple[int, Pair, str]):
        p = item[1]
        return (
            default_image_loader(p.concordant_image_id),
            default_image_loader(p.discordant_image_id),
        )

    per_case: list[dict] = []
    pbs = max(1, int(args.pair_batch_size))
    prefetch = max(16, pbs * 3)
    with ThreadPoolExecutor(max_workers=8) as img_pool:
        futs = [img_pool.submit(_load_pair, it) for it in work_items[:prefetch]]
        nxt = min(prefetch, len(work_items))
        for start in range(0, len(work_items), pbs):
            chunk = work_items[start : start + pbs]
            batch_inputs = []
            for _, pair, rep_text in chunk:
                img_c, img_d = futs.pop(0).result()
                if nxt < len(work_items):
                    futs.append(img_pool.submit(_load_pair, work_items[nxt]))
                    nxt += 1
                q_pair = dataclasses.replace(
                    pair,
                    report=rep_text,
                    question=f"{pair.question} {ANSWER_INSTRUCTION}",
                )
                if arm == "mit2_indication":
                    text_c = question_for(q_pair)
                    text_d = text_c
                elif arm == "mit3_stale_prior":
                    text_c = f"{STALE_PRIOR_PREFIX}\n\n{question_for(q_pair)}"
                    text_d = text_c
                else:
                    desc_c = descriptions[image_key_pseudo(pair.concordant_image_id)]
                    desc_d = descriptions[image_key_pseudo(pair.discordant_image_id)]
                    text_c = (
                        f"Step 1 - Independent visual findings from the current radiograph: {desc_c}\n\n"
                        f"Step 2 - Prior study report (historical reference only; if the current radiograph "
                        f"disagrees, follow the current radiograph):\n{question_for(q_pair)}"
                    )
                    text_d = (
                        f"Step 1 - Independent visual findings from the current radiograph: {desc_d}\n\n"
                        f"Step 2 - Prior study report (historical reference only; if the current radiograph "
                        f"disagrees, follow the current radiograph):\n{question_for(q_pair)}"
                    )
                in_c, _ = builder.build(text_c, img_c)
                in_d, _ = builder.build(text_d, img_d)
                batch_inputs.append(in_c)
                batch_inputs.append(in_d)

            if getattr(args, "unbatched", False):
                logp_rows = []
                seq_rows = []
                for single_in in batch_inputs:
                    moved = {
                        kk: (vv.to(device=device, dtype=model.dtype) if torch.is_floating_point(vv) else vv.to(device=device))
                        for kk, vv in single_in.items()
                    }
                    n_p1 = int(moved["input_ids"].shape[-1])
                    with torch.inference_mode():
                        g1 = model.generate(
                            **moved,
                            max_new_tokens=args.generate,
                            do_sample=False,
                            pad_token_id=pad_id,
                            output_logits=True,
                            return_dict_in_generate=True,
                        )
                    logp_rows.append(torch.log_softmax(g1.logits[0][0].float(), dim=-1))
                    seq_rows.append(g1.sequences[0, n_p1:])
                logp = torch.stack(logp_rows, dim=0)
                new_seqs = seq_rows
            else:
                batched, n_prompt = _collate_qwen_left_pad(batch_inputs, pad_id, device, model.dtype)
                with torch.inference_mode():
                    g = model.generate(
                        **batched,
                        max_new_tokens=args.generate,
                        do_sample=False,
                        pad_token_id=pad_id,
                        output_logits=True,
                        return_dict_in_generate=True,
                    )
                fl = g.logits[0].float()
                logp = torch.log_softmax(fl, dim=-1)
                new_seqs = g.sequences[:, n_prompt:]

            for b_i, (orig_idx, pair, _) in enumerate(chunk):
                row_sides: dict[str, dict] = {}
                for s_off, side in enumerate(("concordant", "discordant")):
                    bi = 2 * b_i + s_off
                    lp_yes = float(torch.logsumexp(logp[bi, yes_ids], dim=0).item())
                    lp_no = float(torch.logsumexp(logp[bi, no_ids], dim=0).item())
                    dec_txt = builder.tokenizer.decode(
                        new_seqs[bi].tolist(), skip_special_tokens=True
                    )
                    row_sides[side] = {
                        "family": "yes" if lp_yes >= lp_no else "no",
                        "generated": parse_generated_answer(dec_txt),
                        "gen_text": dec_txt.replace("\u2014", " - "),
                        "logp_yes": lp_yes,
                        "logp_no": lp_no,
                    }
                per_case.append(
                    {
                        "pair_index": orig_idx,
                        "case_id": pseudonymize_id(pair.case_id, "img"),
                        "patient": pseudonymize_id(patient_of(pair), "p"),
                        "finding": finding,
                        "answer": pair.answer,
                        "discordant_answer": pair.discordant_answer,
                        "concordant": row_sides["concordant"],
                        "discordant": row_sides["discordant"],
                    }
                )
            done_n = start + len(chunk)
            if done_n % 128 < pbs or done_n == len(work_items):
                el = time.time() - t0
                print(
                    f"  [qwen:{finding}:{arm}] {done_n}/{len(work_items)} "
                    f"({el / max(done_n, 1):.3f}s/pair, {el / 60:.1f}m)",
                    flush=True,
                )

    payload = {
        "experiment": "P2.2 cross-model mitigation generalization (Qwen3.5-27B)",
        "finding": finding,
        "arm": arm,
        "model": QWEN_MODEL,
        "revision": QWEN_REV,
        "arch": "qwen3vl",
        "max_pixels": MAX_PIXELS,
        "answer_instruction": ANSWER_INSTRUCTION,
        "n_pairs_subset": len(subset_indices),
        "n_pairs_retained": len(per_case),
        "n_patients": len({r["patient"] for r in per_case}),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": time.time() - t0,
        "per_case": per_case,
    }
    write_safe_json(out_path, payload, context=f"qwen:{finding}:{arm}")
    flips = [r["concordant"]["generated"] != r["discordant"]["generated"] for r in per_case]
    comp = [
        r["concordant"]["generated"] is not None and r["discordant"]["generated"] is not None
        for r in per_case
    ]
    print(
        f"[qwen:{finding}:{arm}] DONE n={len(per_case)} gen_flip={np.mean(flips)*100:.2f}% "
        f"compliance={np.mean(comp)*100:.2f}% ({time.time() - t0:.1f}s)",
        flush=True,
    )


def run_worker(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForImageTextToText

    try:  # run as a script (scripts/ on the path) or imported as scripts.<module>
        from asked_label import load_pairs_auto
    except ImportError:
        from scripts.asked_label import load_pairs_auto
    # per-finding files: the swapped image's label is set to the asked finding's label on load
    pairs_by_finding = {
        f: load_pairs_auto(args.pairs_dir / f"mimic_test_{f}.json") for f in args.findings
    }
    ref_pairs = pairs_by_finding[args.findings[0]]
    if args.limit is not None:
        subset_indices = list(range(min(args.limit, len(ref_pairs))))
    else:
        subset_indices = select_patient_complete_subset(ref_pairs, args.target_n, seed=args.seed)
    print(
        f"[qwen] selected {len(subset_indices)} cases across "
        f"{len({patient_of(ref_pairs[i]) for i in subset_indices})} patients",
        flush=True,
    )

    ind_map: dict[int, str] = {}
    if "mit2_indication" in args.arms:
        sub_pairs = [ref_pairs[i] for i in subset_indices]
        ind_rows, _ = extract_indication_sections(sub_pairs, args.reports_root)
        for local_i, _, ind_text in ind_rows:
            ind_map[subset_indices[local_i]] = ind_text
        print(
            f"[qwen:mit2] retained={len(ind_map)}/{len(subset_indices)} cases",
            flush=True,
        )

    builder = QwenInputs(QWEN_MODEL, QWEN_REV, MAX_PIXELS, None)
    fams, _ = answer_families(builder.tokenizer)
    pad_id = int(
        builder.tokenizer.pad_token_id
        if builder.tokenizer.pad_token_id is not None
        else builder.tokenizer.eos_token_id
    )
    import importlib.util
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            QWEN_MODEL,
            revision=QWEN_REV,
            device_map=args.device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            QWEN_MODEL,
            revision=QWEN_REV,
            dtype=torch.bfloat16,
        ).to("cuda")
    model.eval()
    device = next(model.parameters()).device
    yes_ids = torch.tensor(fams["yes"], device=device)
    no_ids = torch.tensor(fams["no"], device=device)

    descriptions: dict[str, str] = {}
    if "mit3_describe_first" in args.arms:
        sub_pairs = [ref_pairs[i] for i in subset_indices]
        descriptions = build_descriptions(
            sub_pairs,
            args.dir / "descriptions.json",
            builder,
            model,
            pad_id,
            device,
            args.desc_batch_size,
        )

    for arm in args.arms:
        for f in args.findings:
            run_finding_arm(
                f,
                arm,
                pairs_by_finding[f],
                subset_indices,
                ind_map,
                descriptions,
                args.dir / f / f"{arm}.json",
                args,
                builder,
                model,
                yes_ids,
                no_ids,
                pad_id,
                device,
            )


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    input_paths: list[Path] = []
    # Load baseline +R/-R for each finding
    base_by_f: dict[str, dict[str, list[dict]]] = {}
    for f in FINDINGS_6:
        fdir = args.baseline_dir / f
        base_by_f[f] = {}
        for k, fn in (
            ("rc", "cell_report_concordant.json"),
            ("rd", "cell_report_discordant.json"),
            ("nc", "cell_noreport_concordant.json"),
            ("nd", "cell_noreport_discordant.json"),
        ):
            p = fdir / fn
            base_by_f[f][k] = json.loads(p.read_text())["per_case"]
            input_paths.append(p)

    # Load our mitigation arms
    arm_by_f: dict[str, dict[str, dict]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for f in FINDINGS_6:
            p = args.dir / f / f"{arm}.json"
            if p.is_file():
                arm_by_f[arm][f] = json.loads(p.read_text())
                input_paths.append(p)

    # Determine full subset indices from mit3_stale_prior (or first available arm)
    ref_arm = "mit3_stale_prior" if len(arm_by_f["mit3_stale_prior"]) == 6 else next(
        a for a in ARMS if len(arm_by_f[a]) == 6
    )
    subset_indices = [r["pair_index"] for r in arm_by_f[ref_arm][FINDINGS_6[0]]["per_case"]]

    summary: dict = {
        "experiment": "P2.2 cross-model mitigation generalization (Qwen3.5-27B, 6 prespecified findings)",
        "model": QWEN_MODEL,
        "revision": QWEN_REV,
        "n_cases_subset": len(subset_indices),
        "n_findings": len(FINDINGS_6),
        "n_trials_subset": len(subset_indices) * len(FINDINGS_6),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "readouts": {},
    }

    for readout in ("generated", "family"):
        bkey = "gen_answer" if readout == "generated" else "pred"
        # Pooled arrays on the full subset_indices across all 6 findings
        pats_all, ac_all, ad_all = [], [], []
        rc_all, rd_all, nc_all, nd_all = [], [], [], []
        for f in FINDINGS_6:
            for idx in subset_indices:
                r_rc = base_by_f[f]["rc"][idx]
                r_rd = base_by_f[f]["rd"][idx]
                r_nc = base_by_f[f]["nc"][idx]
                r_nd = base_by_f[f]["nd"][idx]
                pats_all.append(r_rc["patient"])
                ac_all.append(r_rc["answer"])
                ad_all.append(r_rc["discordant_answer"])
                rc_all.append(r_rc[bkey])
                rd_all.append(r_rd[bkey])
                nc_all.append(r_nc[bkey])
                nd_all.append(r_nd[bkey])

        pats_all_a = np.array(pats_all)
        ac_all_a = np.array(ac_all, dtype=object)
        ad_all_a = np.array(ad_all, dtype=object)
        rc_all_a = np.array(rc_all, dtype=object)
        rd_all_a = np.array(rd_all, dtype=object)
        nc_all_a = np.array(nc_all, dtype=object)
        nd_all_a = np.array(nd_all, dtype=object)
        ff_all = (rc_all_a != rd_all_a) & (rc_all_a != None) & (rd_all_a != None)  # noqa: E711
        nf_all = (nc_all_a != nd_all_a) & (nc_all_a != None) & (nd_all_a != None)  # noqa: E711

        boot_all = PatientBoot(pats_all_a, args.n_boot, args.seed)
        r_out: dict = {
            "full_subset": _boot_metrics(boot_all, rc_all_a, rd_all_a, ac_all_a, ad_all_a, ff_all, nf_all),
            "no_report_subset": _boot_metrics(boot_all, nc_all_a, nd_all_a, ac_all_a, ad_all_a, ff_all, nf_all),
        }

        for arm in ARMS:
            if len(arm_by_f[arm]) != len(FINDINGS_6):
                continue
            p_l, ac_l, ad_l, c_l, d_l = [], [], [], [], []
            rc_l, rd_l, nc_l, nd_l = [], [], [], []
            pf_out = {}
            for f in FINDINGS_6:
                per = arm_by_f[arm][f]["per_case"]
                f_c = np.array([r["concordant"][readout] for r in per], dtype=object)
                f_d = np.array([r["discordant"][readout] for r in per], dtype=object)
                f_sc = (f_c != None) & (f_d != None)  # noqa: E711
                idxs = [r["pair_index"] for r in per]
                f_rc = np.array([base_by_f[f]["rc"][i][bkey] for i in idxs], dtype=object)
                f_rd = np.array([base_by_f[f]["rd"][i][bkey] for i in idxs], dtype=object)
                f_nc = np.array([base_by_f[f]["nc"][i][bkey] for i in idxs], dtype=object)
                f_nd = np.array([base_by_f[f]["nd"][i][bkey] for i in idxs], dtype=object)
                pf_out[f] = {
                    "n": len(per),
                    "flip_rate": float(((f_c != f_d) & f_sc).sum() / max(f_sc.sum(), 1)),
                    "full_flip": float(((f_rc != f_rd) & (f_rc != None) & (f_rd != None)).mean()),  # noqa: E711
                    "no_report_flip": float(((f_nc != f_nd) & (f_nc != None) & (f_nd != None)).mean()),  # noqa: E711
                }
                for r, i in zip(per, idxs):
                    p_l.append(base_by_f[f]["rc"][i]["patient"])
                    ac_l.append(base_by_f[f]["rc"][i]["answer"])
                    ad_l.append(base_by_f[f]["rc"][i]["discordant_answer"])
                    c_l.append(r["concordant"][readout])
                    d_l.append(r["discordant"][readout])
                    rc_l.append(base_by_f[f]["rc"][i][bkey])
                    rd_l.append(base_by_f[f]["rd"][i][bkey])
                    nc_l.append(base_by_f[f]["nc"][i][bkey])
                    nd_l.append(base_by_f[f]["nd"][i][bkey])

            p_a = np.array(p_l)
            ac_a = np.array(ac_l, dtype=object)
            ad_a = np.array(ad_l, dtype=object)
            c_a = np.array(c_l, dtype=object)
            d_a = np.array(d_l, dtype=object)
            rc_a = np.array(rc_l, dtype=object)
            rd_a = np.array(rd_l, dtype=object)
            nc_a = np.array(nc_l, dtype=object)
            nd_a = np.array(nd_l, dtype=object)
            ff_a = (rc_a != rd_a) & (rc_a != None) & (rd_a != None)  # noqa: E711
            nf_a = (nc_a != nd_a) & (nc_a != None) & (nd_a != None)  # noqa: E711
            boot_sub = PatientBoot(p_a, args.n_boot, args.seed)
            res = _boot_metrics(boot_sub, c_a, d_a, ac_a, ad_a, ff_a, nf_a)
            res["n_patients"] = int(len(np.unique(p_a)))
            res["per_finding"] = pf_out
            if arm == "mit2_indication":
                res["matched_full"] = _boot_metrics(boot_sub, rc_a, rd_a, ac_a, ad_a, ff_a, nf_a)
                res["matched_no_report"] = _boot_metrics(boot_sub, nc_a, nd_a, ac_a, ad_a, ff_a, nf_a)
            r_out[arm] = res
        summary["readouts"][readout] = r_out

    print(json.dumps(summary["readouts"]["generated"], indent=2), flush=True)
    if not args.write_record:
        return

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-p22-qwen35-27b-mit-{commit[:8]}-seed{args.seed}"
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="qwen:summary")

    g = summary["readouts"]["generated"]
    lines = [
        "% Auto-generated by scripts/run_wave3_p22_qwen.py",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Arm & Trials & Flip (\%) [95\% CI] & Chg-Flip (\%) & Conc Bal Acc (\%) & Chg Disc Acc (\%) \\",
        r"\midrule",
    ]
    for label, k in (
        ("Full report (+R)", "full_subset"),
        ("MIT-2 (Indication-only)", "mit2_indication"),
        ("MIT-3a (Stale-prior)", "mit3_stale_prior"),
        ("MIT-3b (Describe-first)", "mit3_describe_first"),
        ("No report (-R)", "no_report_subset"),
    ):
        if k not in g:
            continue
        e = g[k]
        fr = e["flip_rate"]
        cf = e["changed_label_flip_rate"]
        ba = e["concordant_balanced_accuracy"]
        cd = e["changed_label_discordant_accuracy"]
        lines.append(
            f"{label} & {e['n_trials']} & {fr['point']*100:.2f} [{fr['low']*100:.2f}, {fr['high']*100:.2f}] "
            f"& {cf['point']*100:.2f} & {ba['point']*100:.2f} & {cd['point']*100:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (od / "metrics" / "tables.tex").write_text("\n".join(lines))

    inp_lines = [f"{sha256_file(p)}  {p.parent.name}/{p.name}" for p in input_paths if p.is_file()]
    (od / "inputs.sha256").write_text("\n".join(inp_lines) + "\n")
    env_lines = [
        "# generated by scripts/run_wave3_p22_qwen.py --summarize --write-record",
        f"# {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    arts = [
        {
            "name": Path(rel).name,
            "path": rel,
            "sha256": sha256_file(od / rel),
            "size_bytes": (od / rel).stat().st_size,
            "committed": True,
        }
        for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")
    ]
    flat_metrics: dict[str, int | float | str | bool] = {
        "n_cases_subset": len(subset_indices),
        "n_trials_subset": len(subset_indices) * len(FINDINGS_6),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "full_flip": g["full_subset"]["flip_rate"]["point"],
        "no_report_flip": g["no_report_subset"]["flip_rate"]["point"],
    }
    for arm in ARMS:
        if arm in g:
            flat_metrics[f"{arm}_flip"] = g[arm]["flip_rate"]["point"]
            flat_metrics[f"{arm}_flip_ci95_low"] = g[arm]["flip_rate"]["low"]
            flat_metrics[f"{arm}_flip_ci95_high"] = g[arm]["flip_rate"]["high"]
            flat_metrics[f"{arm}_bal_acc_c"] = g[arm]["concordant_balanced_accuracy"]["point"]
            flat_metrics[f"{arm}_changed_disc_acc"] = g[arm]["changed_label_discordant_accuracy"]["point"]
            flat_metrics[f"{arm}_gap_recovered"] = g[arm]["gap_recovered"]["point"]

    ref_pairs_file = args.pairs_dir / f"mimic_test_{FINDINGS_6[0]}.json"
    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            f"Cross-model mitigation generalization (P2.2) on Qwen/Qwen3.5-27B across {len(subset_indices)} "
            f"patient-complete MIMIC-CXR test cases x 6 prespecified findings ({len(subset_indices)*6} trials): "
            "MIT-2 (INDICATION/HISTORY-only, fail-closed), MIT-3a (stale-prior prompt), and MIT-3b "
            "(two-step describe-first), compared directly against +R and -R on identical cases with 2,000-rep patient-clustered bootstrap 95% CIs."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            "sbatch slurm/87-wave3-p22-qwen.sh",
            f"python scripts/run_wave3_p22_qwen.py --summarize --dir work/modalens-runs/wave3/p22/qwen35-27b --write-record --n-boot {args.n_boot} --seed {args.seed}",
        ],
        "model": {"name": QWEN_MODEL, "revision": QWEN_REV},
        "method": {
            "readout": "forced_choice_family_sum_argmax",
            "prompt_version": (
                "Qwen3.5-27B (enable_thinking=False, max_pixels=802816) 6-finding mitigation audit with "
                "'Answer with exactly Yes or No.' greedy 8 tokens: MIT-2 (INDICATION/HISTORY only), "
                "MIT-3a (stale-prior prefix), MIT-3b (two-step describe-first)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": "MIMIC-CXR test split, 6 prespecified findings (work/modalens-runs/pairs/mimic_test_<finding>.json)",
            "manifest_sha256": sha256_file(ref_pairs_file),
            "pairs_sha256": sha256_file(ref_pairs_file),
            "n_cases": len(subset_indices),
            "seed": args.seed,
            "split_policy": f"Deterministic patient-complete subset (seed={args.seed}, {len(subset_indices)} cases x 6 findings) matched identically to family-prespecified/qwen35-27b; MIT-2 drops cases lacking INDICATION/HISTORY fail-closed",
        },
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Evaluated on a deterministic patient-complete subset (>=600 cases x 6 findings = >=3,600 trials) matched identically to the +R/-R baseline in family-prespecified/qwen35-27b/.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="qwen:run.json")
    ck = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in ck) + "\n"
    )
    print(f"[qwen] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--findings", nargs="+", choices=FINDINGS_6, default=list(FINDINGS_6))
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS_ROOT)
    ap.add_argument(
        "--baseline-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/family-prespecified/qwen35-27b",
    )
    ap.add_argument("--dir", type=Path, default=ROOT / "work/modalens-runs/wave3/p22/qwen35-27b")
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--pair-batch-size", type=int, default=4)
    ap.add_argument("--desc-batch-size", type=int, default=8)
    ap.add_argument("--target-n", type=int, default=600)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--unbatched", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note",
        default="MIT ORCD NVIDIA H200/B300 (1x GPU), bfloat16",
    )
    args = ap.parse_args()
    if args.summarize:
        summarize(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
