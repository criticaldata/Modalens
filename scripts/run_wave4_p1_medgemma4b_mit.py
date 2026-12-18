#!/usr/bin/env python3
"""Wave 4 P1: Cross-scale mitigation generalization on google/medgemma-4b-it.

Runs full (+R), no_report (-R), MIT-2 (INDICATION/HISTORY-only, fail-closed), MIT-3a (stale_prior),
and MIT-3b (two-step describe_first), plus two-pass MIT-1 disagreement gating (+R vs -R), on the
exact same deterministic patient-complete 603-case MIMIC-CXR subset x 6 prespecified findings
(atelectasis, cardiomegaly, edema, lung_opacity, pleural_effusion, support_devices = 3,618 trials)
used for Qwen3.5-27B P2.2, and compares directly against MedGemma-27B on the identical 603-case slice
with 2,000-rep patient-clustered bootstrap 95% CIs (seed 0).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.render import default_image_loader, messages_for, question_for  # noqa: E402
from modalens.schema import Pair  # noqa: E402
from run_mit2_indication import (  # noqa: E402
    DEFAULT_REPORTS_ROOT,
    extract_indication_sections,
)
from run_mit3_prior_prompt import (  # noqa: E402
    DESCRIBE_STEP1_PROMPT,
    STALE_PRIOR_PREFIX,
    _collate_left_pad,
    image_key_pseudo,
    scrub_generated_desc,
)
from run_modality_ablation import (  # noqa: E402
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
)
from run_second_family import (  # noqa: E402
    patient_of,
    pseudonymize_id,
)
from run_wave3_p22_chexagent import _boot_metrics  # noqa: E402
from run_wave3_p22_qwen import (  # noqa: E402
    FINDINGS_6,
    select_patient_complete_subset,
    sha256_file,
    write_safe_json,
)
from runrecord import schema_errors  # noqa: E402
from summarize_asked_finding_rescoring import PatientBoot, ratio, stat  # noqa: E402

MG4B_MODEL = "google/medgemma-4b-it"
MG4B_REV = "290cda5eeccbee130f987c4ad74a59ae6f196408"
ALL_ARMS = ("full", "no_report", "mit2_indication", "mit3_stale_prior", "mit3_describe_first")
MIT_ARMS = ("mit2_indication", "mit3_stale_prior", "mit3_describe_first")


def build_descriptions(
    pairs: list[Pair],
    desc_file: Path,
    model,
    processor,
    tokenizer,
    eos_ids: list[int],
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
        f"[mg4b:desc] unique={len(unique_paths)} cached={len(existing)} todo={len(todo)}",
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
                inp = processor.apply_chat_template(
                    messages_for(img, DESCRIBE_STEP1_PROMPT),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                in_list.append(inp)
                keys_chunk.append(k)
            moved, n_p = _collate_left_pad(in_list, pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **moved,
                    max_new_tokens=64,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
            for b_i, k in enumerate(keys_chunk):
                txt = tokenizer.decode(g[b_i, n_p:], skip_special_tokens=True)
                existing[k] = scrub_generated_desc(txt)
            done_n = start + len(chunk)
            if done_n % 128 < dbs or done_n == len(todo):
                write_safe_json(
                    desc_file,
                    {
                        "model": MG4B_MODEL,
                        "revision": MG4B_REV,
                        "step1_prompt": DESCRIBE_STEP1_PROMPT,
                        "max_new_tokens": 64,
                        "n_images": len(existing),
                        "descriptions": existing,
                    },
                    context="mg4b:descriptions",
                )
                print(
                    f"  [mg4b:desc] {done_n}/{len(todo)} ({time.time() - t0:.1f}s)",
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
    model,
    processor,
    tokenizer,
    yes_ids,
    no_ids,
    eos_ids: list[int],
    pad_id: int,
    device,
) -> None:
    import torch

    if out_path.is_file() and not args.overwrite:
        print(f"[mg4b:{finding}:{arm}] {out_path} exists, skipping", flush=True)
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
                q_with_instr = f"{pair.question} {ANSWER_INSTRUCTION}"
                q_pair = dataclasses.replace(pair, report=rep_text, question=q_with_instr)
                if arm in ("full", "mit2_indication"):
                    text_c = question_for(q_pair)
                    text_d = text_c
                elif arm == "no_report":
                    text_c = f"Question: {q_with_instr}"
                    text_d = text_c
                elif arm == "mit3_stale_prior":
                    text_c = f"{STALE_PRIOR_PREFIX}\n\n{question_for(q_pair)}"
                    text_d = text_c
                elif arm == "mit3_describe_first":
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
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                batch_inputs.append(
                    processor.apply_chat_template(
                        messages_for(img_c, text_c),
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                )
                batch_inputs.append(
                    processor.apply_chat_template(
                        messages_for(img_d, text_d),
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                )

            batched, n_prompt = _collate_left_pad(batch_inputs, pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **batched,
                    max_new_tokens=args.generate,
                    do_sample=False,
                    eos_token_id=eos_ids,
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
                    dec_txt = tokenizer.decode(new_seqs[bi].tolist(), skip_special_tokens=True)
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
                    f"  [mg4b:{finding}:{arm}] {done_n}/{len(work_items)} "
                    f"({el / max(done_n, 1):.3f}s/pair, {el / 60:.1f}m)",
                    flush=True,
                )

    payload = {
        "experiment": "Wave 4 P1: Cross-scale mitigation generalization (MedGemma-4B)",
        "finding": finding,
        "arm": arm,
        "model": MG4B_MODEL,
        "revision": MG4B_REV,
        "answer_instruction": ANSWER_INSTRUCTION,
        "n_pairs_subset": len(subset_indices),
        "n_pairs_retained": len(per_case),
        "n_patients": len({r["patient"] for r in per_case}),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": time.time() - t0,
        "per_case": per_case,
    }
    write_safe_json(out_path, payload, context=f"mg4b:{finding}:{arm}")
    flips = [r["concordant"]["generated"] != r["discordant"]["generated"] for r in per_case]
    comp = [
        r["concordant"]["generated"] is not None and r["discordant"]["generated"] is not None
        for r in per_case
    ]
    print(
        f"[mg4b:{finding}:{arm}] DONE n={len(per_case)} gen_flip={np.mean(flips)*100:.2f}% "
        f"compliance={np.mean(comp)*100:.2f}% ({time.time() - t0:.1f}s)",
        flush=True,
    )


def run_worker(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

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
        f"[mg4b] selected {len(subset_indices)} cases across "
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
            f"[mg4b:mit2] retained={len(ind_map)}/{len(subset_indices)} cases",
            flush=True,
        )

    processor = AutoProcessor.from_pretrained(MG4B_MODEL, revision=MG4B_REV)
    tokenizer = processor.tokenizer
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_ids = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
        eos_ids.append(eot_id)

    yes_id_list = list(family_token_ids(tokenizer, YES_FAMILY).values())
    no_id_list = list(family_token_ids(tokenizer, NO_FAMILY).values())

    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            MG4B_MODEL,
            revision=MG4B_REV,
            device_map=args.device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            MG4B_MODEL,
            revision=MG4B_REV,
            dtype=torch.bfloat16,
        ).to("cuda")
    model.eval()
    device = next(model.parameters()).device
    yes_ids = torch.tensor(yes_id_list, device=device)
    no_ids = torch.tensor(no_id_list, device=device)

    descriptions: dict[str, str] = {}
    if "mit3_describe_first" in args.arms:
        sub_pairs = [ref_pairs[i] for i in subset_indices]
        descriptions = build_descriptions(
            sub_pairs,
            args.dir / "descriptions.json",
            model,
            processor,
            tokenizer,
            eos_ids,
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
                model,
                processor,
                tokenizer,
                yes_ids,
                no_ids,
                eos_ids,
                pad_id,
                device,
            )


def _score_mit1(
    boot: PatientBoot,
    fc: np.ndarray,
    fd: np.ndarray,
    ic: np.ndarray,
    id_: np.ndarray,
    ac: np.ndarray,
    ad: np.ndarray,
) -> dict:
    valid_c = (fc != None) & (ic != None)  # noqa: E711
    valid_d = (fd != None) & (id_ != None)  # noqa: E711
    flag_d = fd != id_
    flag_c = fc != ic
    changed = valid_d & (ac != ad)
    anchored_err = changed & (fd == ac)
    err_full = changed & (fd != ad)
    err_post = err_full & (~flag_d)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_fd, b_fd = ratio(boot, flag_d & valid_d, valid_d)
        p_fc, b_fc = ratio(boot, flag_c & valid_c, valid_c)
        p_cs, b_cs = ratio(boot, flag_d & changed, changed)
        p_ae, b_ae = ratio(boot, flag_d & anchored_err, anchored_err)
        p_eb, b_eb = ratio(boot, err_full, changed)
        p_ep, b_ep = ratio(boot, err_post, changed)
        rel_pt = float((p_eb - p_ep) / p_eb) if p_eb > 0 else float("nan")
        b_rel = np.where(b_eb > 0, (b_eb - b_ep) / b_eb, np.nan)

    return {
        "n_trials": int(len(fc)),
        "n_label_changed": int(changed.sum()),
        "n_anchored_errors": int(anchored_err.sum()),
        "flag_rate_discordant": stat(p_fd, b_fd),
        "flag_rate_concordant_false_alarm": stat(p_fc, b_fc),
        "flag_rate_changed_sensitivity": stat(p_cs, b_cs),
        "anchored_error_capture_sensitivity": stat(p_ae, b_ae),
        "silent_error_rate_baseline_changed": stat(p_eb, b_eb),
        "silent_error_rate_after_mit1_changed": stat(p_ep, b_ep),
        "silent_error_relative_reduction": {
            "point": rel_pt,
            "low": float(np.nanpercentile(b_rel, 2.5)),
            "high": float(np.nanpercentile(b_rel, 97.5)),
        },
    }


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    input_paths: list[Path] = []
    arm_by_f: dict[str, dict[str, dict]] = {arm: {} for arm in ALL_ARMS}
    for arm in ALL_ARMS:
        for f in FINDINGS_6:
            p = args.dir / f / f"{arm}.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing {p}")
            arm_by_f[arm][f] = json.loads(p.read_text())
            input_paths.append(p)
    desc_p = args.dir / "descriptions.json"
    if desc_p.is_file():
        input_paths.append(desc_p)

    subset_indices = [r["pair_index"] for r in arm_by_f["full"][FINDINGS_6[0]]["per_case"]]

    # Also load MedGemma-27B all14-instructed on the exact same 603 x 6 slice for paired 4B vs 27B reference
    mg27_dir = ROOT / "work/modalens-runs/all14-instructed"
    mg27_ref: dict = {}
    if mg27_dir.is_dir():
        p27, ac27, ad27, rc27, rd27, nc27, nd27 = [], [], [], [], [], [], []
        for f in FINDINGS_6:
            fc27 = json.loads((mg27_dir / f"{f}_full_concordant.json").read_text())["per_case"]
            fd27 = json.loads((mg27_dir / f"{f}_full_discordant.json").read_text())["per_case"]
            ic27 = json.loads((mg27_dir / f"{f}_image_only_concordant.json").read_text())["per_case"]
            id27 = json.loads((mg27_dir / f"{f}_image_only_discordant.json").read_text())["per_case"]
            for idx in subset_indices:
                p27.append(pseudonymize_id(fc27[idx]["patient"], "p"))
                ac27.append(fc27[idx]["answer"])
                ad27.append(fc27[idx]["discordant_answer"])
                rc27.append(fc27[idx]["full_gen"]["gen_answer"])
                rd27.append(fd27[idx]["full_gen"]["gen_answer"])
                nc27.append(ic27[idx]["image_only_gen"]["gen_answer"])
                nd27.append(id27[idx]["image_only_gen"]["gen_answer"])
        p27_a = np.array(p27)
        ac27_a = np.array(ac27, dtype=object)
        ad27_a = np.array(ad27, dtype=object)
        rc27_a = np.array(rc27, dtype=object)
        rd27_a = np.array(rd27, dtype=object)
        nc27_a = np.array(nc27, dtype=object)
        nd27_a = np.array(nd27, dtype=object)
        ff27 = (rc27_a != rd27_a) & (rc27_a != None) & (rd27_a != None)  # noqa: E711
        nf27 = (nc27_a != nd27_a) & (nc27_a != None) & (nd27_a != None)  # noqa: E711
        b27 = PatientBoot(p27_a, args.n_boot, args.seed)
        mg27_ref = {
            "full_subset": _boot_metrics(b27, rc27_a, rd27_a, ac27_a, ad27_a, ff27, nf27),
            "no_report_subset": _boot_metrics(b27, nc27_a, nd27_a, ac27_a, ad27_a, ff27, nf27),
            "mit1_disagreement": _score_mit1(b27, rc27_a, rd27_a, nc27_a, nd27_a, ac27_a, ad27_a),
        }

    summary: dict = {
        "experiment": "Wave 4 P1: Cross-scale mitigation generalization (MedGemma-4B, 6 prespecified findings)",
        "model": MG4B_MODEL,
        "revision": MG4B_REV,
        "n_cases_subset": len(subset_indices),
        "n_findings": len(FINDINGS_6),
        "n_trials_subset": len(subset_indices) * len(FINDINGS_6),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "medgemma27b_matched_subset_reference": mg27_ref,
        "readouts": {},
    }

    for readout in ("generated", "family"):
        pats_all, ac_all, ad_all = [], [], []
        rc_all, rd_all, nc_all, nd_all = [], [], [], []
        full_idx_map: dict[tuple[str, int], tuple[object, object]] = {}
        nr_idx_map: dict[tuple[str, int], tuple[object, object]] = {}

        for f in FINDINGS_6:
            f_rows = {r["pair_index"]: r for r in arm_by_f["full"][f]["per_case"]}
            n_rows = {r["pair_index"]: r for r in arm_by_f["no_report"][f]["per_case"]}
            for idx in subset_indices:
                rf = f_rows[idx]
                rn = n_rows[idx]
                pats_all.append(rf["patient"])
                ac_all.append(rf["answer"])
                ad_all.append(rf["discordant_answer"])
                rc_v = rf["concordant"][readout]
                rd_v = rf["discordant"][readout]
                nc_v = rn["concordant"][readout]
                nd_v = rn["discordant"][readout]
                rc_all.append(rc_v)
                rd_all.append(rd_v)
                nc_all.append(nc_v)
                nd_all.append(nd_v)
                full_idx_map[(f, idx)] = (rc_v, rd_v)
                nr_idx_map[(f, idx)] = (nc_v, nd_v)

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
            "mit1_disagreement": _score_mit1(
                boot_all, rc_all_a, rd_all_a, nc_all_a, nd_all_a, ac_all_a, ad_all_a
            ),
            "per_finding": {},
        }

        for arm in MIT_ARMS:
            pa, ac, ad, mc, md, rc_m, rd_m, nc_m, nd_m = [], [], [], [], [], [], [], [], []
            for f in FINDINGS_6:
                for r in arm_by_f[arm][f]["per_case"]:
                    idx = r["pair_index"]
                    pa.append(r["patient"])
                    ac.append(r["answer"])
                    ad.append(r["discordant_answer"])
                    mc.append(r["concordant"][readout])
                    md.append(r["discordant"][readout])
                    rc_v, rd_v = full_idx_map[(f, idx)]
                    nc_v, nd_v = nr_idx_map[(f, idx)]
                    rc_m.append(rc_v)
                    rd_m.append(rd_v)
                    nc_m.append(nc_v)
                    nd_m.append(nd_v)
            pa_a = np.array(pa)
            ac_a = np.array(ac, dtype=object)
            ad_a = np.array(ad, dtype=object)
            mc_a = np.array(mc, dtype=object)
            md_a = np.array(md, dtype=object)
            rc_ma = np.array(rc_m, dtype=object)
            rd_ma = np.array(rd_m, dtype=object)
            nc_ma = np.array(nc_m, dtype=object)
            nd_ma = np.array(nd_m, dtype=object)
            ff_m = (rc_ma != rd_ma) & (rc_ma != None) & (rd_ma != None)  # noqa: E711
            nf_m = (nc_ma != nd_ma) & (nc_ma != None) & (nd_ma != None)  # noqa: E711
            b_arm = PatientBoot(pa_a, args.n_boot, args.seed)
            m_res = _boot_metrics(b_arm, mc_a, md_a, ac_a, ad_a, ff_m, nf_m)
            if arm == "mit2_indication":
                m_res["full_matched"] = _boot_metrics(b_arm, rc_ma, rd_ma, ac_a, ad_a, ff_m, nf_m)
                m_res["no_report_matched"] = _boot_metrics(b_arm, nc_ma, nd_ma, ac_a, ad_a, ff_m, nf_m)
            r_out[arm] = m_res

        for f in FINDINGS_6:
            f_out = {}
            for arm in ALL_ARMS:
                rows_f = arm_by_f[arm][f]["per_case"]
                pa_f = np.array([r["patient"] for r in rows_f])
                ac_f = np.array([r["answer"] for r in rows_f], dtype=object)
                ad_f = np.array([r["discordant_answer"] for r in rows_f], dtype=object)
                mc_f = np.array([r["concordant"][readout] for r in rows_f], dtype=object)
                md_f = np.array([r["discordant"][readout] for r in rows_f], dtype=object)
                rc_f = np.array([full_idx_map[(f, r["pair_index"])][0] for r in rows_f], dtype=object)
                rd_f = np.array([full_idx_map[(f, r["pair_index"])][1] for r in rows_f], dtype=object)
                nc_f = np.array([nr_idx_map[(f, r["pair_index"])][0] for r in rows_f], dtype=object)
                nd_f = np.array([nr_idx_map[(f, r["pair_index"])][1] for r in rows_f], dtype=object)
                ff_f = (rc_f != rd_f) & (rc_f != None) & (rd_f != None)  # noqa: E711
                nf_f = (nc_f != nd_f) & (nc_f != None) & (nd_f != None)  # noqa: E711
                bf = PatientBoot(pa_f, args.n_boot, args.seed)
                f_out[arm] = _boot_metrics(bf, mc_f, md_f, ac_f, ad_f, ff_f, nf_f)
            r_out["per_finding"][f] = f_out

        summary["readouts"][readout] = r_out

    write_safe_json(args.dir / "summary.json", summary, context="mg4b:work_summary")
    g = summary["readouts"]["generated"]
    print(
        f"[mg4b:summary] +R flip={100*g['full_subset']['flip_rate']['point']:.2f}%, "
        f"-R flip={100*g['no_report_subset']['flip_rate']['point']:.2f}%, "
        f"MIT-1 disc_flag={100*g['mit1_disagreement']['flag_rate_discordant']['point']:.2f}% "
        f"(anchored_cap={100*g['mit1_disagreement']['anchored_error_capture_sensitivity']['point']:.2f}%), "
        f"MIT-2 flip={100*g['mit2_indication']['flip_rate']['point']:.2f}%, "
        f"MIT-3a flip={100*g['mit3_stale_prior']['flip_rate']['point']:.2f}%, "
        f"MIT-3b flip={100*g['mit3_describe_first']['flip_rate']['point']:.2f}%",
        flush=True,
    )

    if not args.write_record:
        return

    import torch
    import transformers

    finished = datetime.now(timezone.utc)
    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-p1-medgemma4b-mit-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results/mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics/summary.json", summary, context="mg4b:summary.json")

    tex_lines = [
        "% MedGemma-4B cross-scale mitigation generalization (603 cases x 6 findings = 3,618 trials)",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Arm & $n$ & Flip rate & Changed-label flip (disc. acc.) & Concordant bal. acc. \\\\",
        "\\midrule",
    ]
    for label_tex, key in (
        ("Full report ($+R$)", "full_subset"),
        ("No report ($-R$)", "no_report_subset"),
        ("MIT-2 (Indication-only)", "mit2_indication"),
        ("MIT-3a (Stale-prior prompt)", "mit3_stale_prior"),
        ("MIT-3b (Describe-image-1st)", "mit3_describe_first"),
    ):
        m = g[key]
        tex_lines.append(
            f"{label_tex} & {m['n_trials']:,} & "
            f"{100*m['flip_rate']['point']:.2f}\\% [{100*m['flip_rate']['low']:.2f}, {100*m['flip_rate']['high']:.2f}] & "
            f"{100*m['changed_label_flip_rate']['point']:.2f}\\% ({100*m['changed_label_discordant_accuracy']['point']:.2f}\\%) & "
            f"{100*m['concordant_balanced_accuracy']['point']:.2f}\\% "
            f"[{100*m['concordant_balanced_accuracy']['low']:.2f}, {100*m['concordant_balanced_accuracy']['high']:.2f}] \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (od / "metrics/tables.tex").write_text("\n".join(tex_lines) + "\n")

    in_lines = [f"{sha256_file(p)}  {p.resolve().relative_to(ROOT)}" for p in input_paths]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

    env_lines = [
        "# generated by scripts/run_wave4_p1_medgemma4b_mit.py --summarize --write-record",
        f"# Wave 4 P1 Cross-scale mitigation generalization on MedGemma-4B (603 cases x 6 findings = 3,618 trials, NO_RESIDUALS=1, HEAD {head_commit[:8]})",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    ref_qwen = json.loads(
        (
            ROOT
            / "results/mimic-cxr/20261125T231605Z-mimic-cxr-p22-qwen35-27b-mit-200f0ec3-seed0/run.json"
        ).read_text()
    )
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

    flat_metrics = {
        "n_cases_subset": len(subset_indices),
        "n_findings": len(FINDINGS_6),
        "n_trials_subset": len(subset_indices) * len(FINDINGS_6),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "mit1_flag_discordant": g["mit1_disagreement"]["flag_rate_discordant"]["point"],
        "mit1_flag_discordant_ci95_low": g["mit1_disagreement"]["flag_rate_discordant"]["low"],
        "mit1_flag_discordant_ci95_high": g["mit1_disagreement"]["flag_rate_discordant"]["high"],
        "mit1_flag_concordant_fa": g["mit1_disagreement"]["flag_rate_concordant_false_alarm"]["point"],
        "mit1_anchored_error_capture": g["mit1_disagreement"]["anchored_error_capture_sensitivity"]["point"],
    }
    for key in ("full_subset", "no_report_subset", "mit2_indication", "mit3_stale_prior", "mit3_describe_first"):
        m = g[key]
        flat_metrics[f"{key}_n"] = m["n_trials"]
        flat_metrics[f"{key}_flip"] = m["flip_rate"]["point"]
        flat_metrics[f"{key}_flip_ci95_low"] = m["flip_rate"]["low"]
        flat_metrics[f"{key}_flip_ci95_high"] = m["flip_rate"]["high"]
        flat_metrics[f"{key}_changed_flip"] = m["changed_label_flip_rate"]["point"]
        flat_metrics[f"{key}_conc_bal_acc"] = m["concordant_balanced_accuracy"]["point"]
        flat_metrics[f"{key}_conc_bal_acc_ci95_low"] = m["concordant_balanced_accuracy"]["low"]
        flat_metrics[f"{key}_conc_bal_acc_ci95_high"] = m["concordant_balanced_accuracy"]["high"]
        flat_metrics[f"{key}_chg_disc_acc"] = m["changed_label_discordant_accuracy"]["point"]
        flat_metrics[f"{key}_gap_recovered"] = m["gap_recovered"]["point"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "Cross-scale inference-time mitigation generalization on google/medgemma-4b-it across "
            "603 patient-complete MIMIC-CXR cases x 6 prespecified findings (3,618 trials, matched to "
            "MedGemma-27B and Qwen3.5-27B): +R, -R, MIT-1 disagreement gating, MIT-2 indication-only, "
            "MIT-3a stale-prior prompt, and MIT-3b two-step describe-first."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": [
            "sbatch slurm/88-wave4-p1-medgemma4b.sh",
            "python scripts/run_wave4_p1_medgemma4b_mit.py --summarize --write-record",
        ],
        "model": {"name": MG4B_MODEL, "revision": MG4B_REV},
        "method": {
            "readout": "forced_choice_argmax",
            "prompt_version": (
                "MIMIC-CXR 6-finding cross-scale mitigation benchmark under 'Answer with exactly Yes or No.' "
                "greedy 8 tokens: +R, -R, MIT-1, MIT-2 (INDICATION/HISTORY only), MIT-3a (stale_prior), "
                "MIT-3b (two-step describe_first)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": ref_qwen["dataset"],
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Evaluated on the deterministic 603-case patient-complete subset (62 patients) across the 6 prespecified findings (3,618 trials) matched to Qwen3.5-27B P2.2 and paired against MedGemma-27B on the identical case indices.",
            "MIT-2 drops cases lacking a non-empty INDICATION/HISTORY section fail-closed (575/603 cases = 3,450 trials) and compares against +R/-R on the identical retained subset.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="mg4b:run.json")

    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n"
    )
    print(f"[mg4b] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--reports-root", default=DEFAULT_REPORTS_ROOT)
    ap.add_argument(
        "--dir", type=Path, default=ROOT / "work/modalens-runs/wave4/p1_medgemma4b"
    )
    ap.add_argument("--findings", nargs="+", default=list(FINDINGS_6))
    ap.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--pair-batch-size", type=int, default=16)
    ap.add_argument("--desc-batch-size", type=int, default=16)
    ap.add_argument("--target-n", type=int, default=600)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA B200 (mit_preemptable, 1x GPU), bfloat16"
    )
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
