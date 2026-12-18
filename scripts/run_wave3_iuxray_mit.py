#!/usr/bin/env python3
"""Wave 3 C10: External-cohort mitigation transfer on IU X-Ray (MedGemma-27B).

Runs MIT-2 (INDICATION-only from Open-i XML, fail-closed), MIT-3a (stale_prior),
and MIT-3b (two-step describe_first) on the IU X-Ray swapped cohort
(work/modalens-runs/iu-xray/pairs/iuxray.json, 300 reports x 13 questions = 3,900 trials),
and compares directly against the existing +R and -R MedGemma-27B runs in
work/modalens-runs/iuxray-ablation/ with 2,000-rep report-clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from runrecord import schema_errors  # noqa: E402
from modalens.render import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    answer_token_ids_for,
    default_image_loader,
    messages_for,
    prompt_context_for,
    question_for,
)
from modalens.schema import Pair  # noqa: E402
from run_mit3_prior_prompt import (  # noqa: E402
    DESCRIBE_STEP1_PROMPT,
    STALE_PRIOR_PREFIX,
    _collate_left_pad,
    scrub_generated_desc,
)
from run_modality_ablation import (  # noqa: E402
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    YES_FAMILY,
    family_token_ids,
    parse_generated_answer,
)
from run_second_family import assert_no_raw_mimic_ids  # noqa: E402
from summarize_asked_finding_rescoring import PatientBoot, ratio, stat  # noqa: E402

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


def load_iuxray_indications(xml_dir: Path, uids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for uid in uids:
        num = uid.replace("CXR", "")
        xml_path = xml_dir / f"{num}.xml"
        if not xml_path.is_file():
            out[uid] = ""
            continue
        root = ET.parse(xml_path).getroot()
        fields = {
            a.get("Label", "").upper(): (a.text or "").strip()
            for a in root.iter("AbstractText")
        }
        out[uid] = " ".join(fields.get("INDICATION", "").split())
    return out


def image_key(path_str: str) -> str:
    return Path(path_str).stem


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
            unique_paths.setdefault(image_key(ip), ip)

    existing: dict[str, str] = {}
    if desc_file.is_file():
        existing = json.loads(desc_file.read_text()).get("descriptions", {})

    todo = [(k, ip) for k, ip in unique_paths.items() if k not in existing]
    print(
        f"[iuxray:desc] unique={len(unique_paths)} cached={len(existing)} todo={len(todo)}",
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
                        "step1_prompt": DESCRIBE_STEP1_PROMPT,
                        "max_new_tokens": 64,
                        "n_images": len(existing),
                        "descriptions": existing,
                    },
                    context="iuxray:descriptions",
                )
                print(
                    f"  [iuxray:desc] {done_n}/{len(todo)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return existing


def run_arm(
    arm: str,
    pairs: list[Pair],
    indications: dict[str, str],
    descriptions: dict[str, str],
    out_path: Path,
    args: argparse.Namespace,
    model,
    processor,
    tokenizer,
    answer_ids: list[int],
    yes_id_list: list[int],
    no_id_list: list[int],
    eos_ids: list[int],
    pad_id: int,
    device,
) -> None:
    import torch

    if out_path.is_file() and not args.overwrite:
        print(f"[iuxray:{arm}] {out_path} exists, skipping", flush=True)
        return

    started = datetime.now(timezone.utc)
    t0 = time.time()

    active_pairs: list[tuple[int, Pair, str]] = []
    dropped_reports: set[str] = set()
    for idx, pair in enumerate(pairs):
        uid = pair.case_id.split("__")[0]
        if arm == "mit2_indication":
            ind = indications.get(uid, "")
            if not ind:
                dropped_reports.add(uid)
                continue
            active_pairs.append((idx, pair, f"Indication: {ind}"))
        else:
            active_pairs.append((idx, pair, pair.report))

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
        futs = [img_pool.submit(_load_pair, it) for it in active_pairs[:prefetch]]
        nxt = min(prefetch, len(active_pairs))
        for start in range(0, len(active_pairs), pbs):
            chunk = active_pairs[start : start + pbs]
            batch_inputs = []
            for _, pair, rep_text in chunk:
                img_c, img_d = futs.pop(0).result()
                if nxt < len(active_pairs):
                    futs.append(img_pool.submit(_load_pair, active_pairs[nxt]))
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
                    desc_c = descriptions[image_key(pair.concordant_image_id)]
                    desc_d = descriptions[image_key(pair.discordant_image_id)]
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
                gen_out = model.generate(
                    **batched,
                    max_new_tokens=args.generate,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            fl = gen_out.logits[0].float()
            probs = torch.softmax(fl, dim=-1)
            new_seqs = gen_out.sequences[:, n_prompt:]

            for b_i, (orig_idx, pair, _) in enumerate(chunk):
                row_sides: dict[str, dict] = {}
                for s_off, side in enumerate(("concordant", "discordant")):
                    bi = 2 * b_i + s_off
                    row_ans = fl[bi, answer_ids]
                    seq_ids = [int(t) for t in new_seqs[bi].tolist()]
                    dec_txt = tokenizer.decode(seq_ids, skip_special_tokens=True)
                    py_fam = float(probs[bi, yes_id_list].sum().item())
                    pn_fam = float(probs[bi, no_id_list].sum().item())
                    ly = float(row_ans[0].item())
                    ln = float(row_ans[1].item())
                    row_sides[side] = {
                        "readout": args.answers[int(row_ans.argmax().item())],
                        "family": "yes" if py_fam >= pn_fam else "no",
                        "generated": parse_generated_answer(dec_txt),
                        "gen_text": dec_txt.replace("\u2014", " - "),
                        "margin_logit": ly - ln,
                        "p_yes_family": py_fam,
                        "p_no_family": pn_fam,
                    }
                uid, finding_slug = pair.case_id.split("__", 1)
                per_case.append(
                    {
                        "pair_index": orig_idx,
                        "case_id": pair.case_id,
                        "uid": uid,
                        "finding": finding_slug,
                        "concordant": row_sides["concordant"],
                        "discordant": row_sides["discordant"],
                    }
                )
            done_n = start + len(chunk)
            if done_n % 256 < pbs or done_n == len(active_pairs):
                el = time.time() - t0
                print(
                    f"  [iuxray:{arm}] {done_n}/{len(active_pairs)} "
                    f"({el / max(done_n, 1):.3f}s/pair, {el / 60:.1f}m)",
                    flush=True,
                )

    payload = {
        "experiment": "iu-xray external-cohort mitigation transfer",
        "arm": arm,
        "model": args.model,
        "revision": args.revision,
        "pairs_file": str(args.pairs),
        "pairs_sha256": sha256_file(args.pairs),
        "answer_instruction": ANSWER_INSTRUCTION,
        "n_trials_total": len(pairs),
        "n_trials_retained": len(per_case),
        "n_reports_retained": len({r["uid"] for r in per_case}),
        "n_reports_dropped": len(dropped_reports),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": time.time() - t0,
        "per_case": per_case,
    }
    write_safe_json(out_path, payload, context=f"iuxray:{arm}")
    flips = [r["concordant"]["generated"] != r["discordant"]["generated"] for r in per_case]
    comp = [
        r["concordant"]["generated"] is not None and r["discordant"]["generated"] is not None
        for r in per_case
    ]
    print(
        f"[iuxray:{arm}] DONE n={len(per_case)} gen_flip={np.mean(flips)*100:.2f}% "
        f"compliance={np.mean(comp)*100:.2f}% ({time.time() - t0:.1f}s)",
        flush=True,
    )


def run_worker(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if args.limit_reports is not None:
        keep_uids = sorted({p.case_id.split("__")[0] for p in pairs})[: args.limit_reports]
        keep_set = set(keep_uids)
        pairs = [p for p in pairs if p.case_id.split("__")[0] in keep_set]
        print(
            f"[iuxray] limit_reports={args.limit_reports} -> {len(pairs)} trials",
            flush=True,
        )

    uids = sorted({p.case_id.split("__")[0] for p in pairs})
    indications = load_iuxray_indications(args.xml_dir, uids)
    n_ind = sum(1 for v in indications.values() if v)
    print(f"[iuxray] indications present: {n_ind}/{len(uids)} reports", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = processor.tokenizer
    import importlib.util
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            device_map=args.device_map,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=torch.bfloat16,
        ).to("cuda")
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device
    if device.type != "cuda":
        raise SystemExit(f"Expected CUDA device, got {device}")

    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    yes_id_list = list(family_token_ids(tokenizer, YES_FAMILY).values())
    no_id_list = list(family_token_ids(tokenizer, NO_FAMILY).values())
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = sorted(
        {int(x) for x in (tokenizer.eos_token_id, eot_id) if x is not None and int(x) >= 0}
    )
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    descriptions: dict[str, str] = {}
    if "mit3_describe_first" in args.arms:
        descriptions = build_descriptions(
            pairs,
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
        run_arm(
            arm,
            pairs,
            indications,
            descriptions,
            args.dir / f"{arm}.json",
            args,
            model,
            processor,
            tokenizer,
            answer_ids,
            yes_id_list,
            no_id_list,
            eos_ids,
            pad_id,
            device,
        )


def _boot_arm(
    boot: PatientBoot,
    c_arr: np.ndarray,
    d_arr: np.ndarray,
    full_flip: np.ndarray,
    norep_flip: np.ndarray,
) -> dict:
    n = len(c_arr)
    allm = np.ones(n, dtype=bool)
    scoreable = (c_arr != None) & (d_arr != None)  # noqa: E711
    flip = (c_arr != d_arr) & scoreable
    fp, fb = ratio(boot, flip, scoreable)
    ff_p, ff_b = ratio(boot, full_flip, allm)
    nf_p, nf_b = ratio(boot, norep_flip, allm)
    diff_p = fp - ff_p
    diff_b = fb - ff_b
    gap_denom = nf_p - ff_p
    gap_p = diff_p / gap_denom if abs(gap_denom) > 1e-12 else float("nan")
    denom_b = nf_b - ff_b
    gap_b = np.where(np.abs(denom_b) > 1e-12, diff_b / denom_b, np.nan)
    gap_b = gap_b[np.isfinite(gap_b)]
    return {
        "n_trials": n,
        "format_compliance": float(scoreable.mean()),
        "flip_rate": stat(fp, fb),
        "delta_vs_full": stat(diff_p, diff_b),
        "gap_recovered": (
            stat(gap_p, gap_b) if len(gap_b) else {"point": gap_p, "low": None, "high": None}
        ),
    }


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    ab_dir = args.baseline_dir
    base_files = {
        "full_c": ab_dir / "full_concordant.json",
        "full_d": ab_dir / "full_discordant.json",
        "img_c": ab_dir / "image_only_concordant.json",
        "img_d": ab_dir / "image_only_discordant.json",
    }
    base_data = {k: json.loads(p.read_text()) for k, p in base_files.items()}
    base_ids = [r["case_id"] for r in base_data["full_c"]["per_case"]]
    id_to_idx = {cid: i for i, cid in enumerate(base_ids)}

    def _base_arrays(readout: str):
        out = {}
        for key, arm in (
            ("full_c", "full"),
            ("full_d", "full"),
            ("img_c", "image_only"),
            ("img_d", "image_only"),
        ):
            per = base_data[key]["per_case"]
            if readout == "generated":
                out[key] = np.array([r[f"{arm}_gen"]["gen_answer"] for r in per], dtype=object)
            else:
                out[key] = np.array(
                    [
                        "yes"
                        if r[f"{arm}_gen"]["p_yes_family"] >= r[f"{arm}_gen"]["p_no_family"]
                        else "no"
                        for r in per
                    ],
                    dtype=object,
                )
        return out

    summary: dict = {
        "experiment": "iu-xray external-cohort mitigation transfer (C10)",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "cluster_unit": "Open-i report uid",
        "readouts": {},
    }

    input_paths = list(base_files.values()) + [args.pairs]
    arm_data = {}
    for arm in ARMS:
        p = args.dir / f"{arm}.json"
        if p.is_file():
            arm_data[arm] = json.loads(p.read_text())
            input_paths.append(p)

    for readout in ("generated", "family"):
        b = _base_arrays(readout)
        uids_all = np.array([cid.split("__")[0] for cid in base_ids])
        findings_all = np.array([cid.split("__")[1] for cid in base_ids])
        boot_all = PatientBoot(uids_all, args.n_boot, args.seed)
        full_flip_all = (b["full_c"] != b["full_d"]) & (b["full_c"] != None) & (b["full_d"] != None)  # noqa: E711
        img_flip_all = (b["img_c"] != b["img_d"]) & (b["img_c"] != None) & (b["img_d"] != None)  # noqa: E711

        r_out: dict = {
            "full_300": _boot_arm(boot_all, b["full_c"], b["full_d"], full_flip_all, img_flip_all),
            "no_report_300": _boot_arm(boot_all, b["img_c"], b["img_d"], full_flip_all, img_flip_all),
        }

        for arm, payload in arm_data.items():
            per = payload["per_case"]
            idxs = np.array([id_to_idx[r["case_id"]] for r in per], dtype=int)
            c_arr = np.array([r["concordant"][readout] for r in per], dtype=object)
            d_arr = np.array([r["discordant"][readout] for r in per], dtype=object)
            uids_sub = uids_all[idxs]
            boot_sub = PatientBoot(uids_sub, args.n_boot, args.seed)
            res = _boot_arm(boot_sub, c_arr, d_arr, full_flip_all[idxs], img_flip_all[idxs])
            res["n_reports"] = int(len(np.unique(uids_sub)))
            if arm == "mit2_indication":
                res["matched_full"] = _boot_arm(
                    boot_sub, b["full_c"][idxs], b["full_d"][idxs], full_flip_all[idxs], img_flip_all[idxs]
                )
                res["matched_no_report"] = _boot_arm(
                    boot_sub, b["img_c"][idxs], b["img_d"][idxs], full_flip_all[idxs], img_flip_all[idxs]
                )
            # per-finding point estimates
            pf = {}
            f_sub = findings_all[idxs]
            for fn in sorted(set(f_sub.tolist())):
                m = f_sub == fn
                sc = (c_arr[m] != None) & (d_arr[m] != None)  # noqa: E711
                pf[fn] = {
                    "n": int(m.sum()),
                    "flip_rate": float(((c_arr[m] != d_arr[m]) & sc).sum() / max(sc.sum(), 1)),
                    "full_flip": float(full_flip_all[idxs][m].mean()),
                    "no_report_flip": float(img_flip_all[idxs][m].mean()),
                }
            res["per_finding"] = pf
            r_out[arm] = res

        summary["readouts"][readout] = r_out

    print(json.dumps(summary["readouts"]["generated"], indent=2), flush=True)
    if not args.write_record:
        return

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-iuxray-mitigation-transfer-{commit[:8]}-seed{args.seed}"
    od = ROOT / "results" / "iu-xray" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="iuxray:summary")

    # LaTeX summary table
    g = summary["readouts"]["generated"]
    lines = [
        "% Auto-generated by scripts/run_wave3_iuxray_mit.py",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Arm & Reports & Flip (\%) [95\% CI] & $\Delta$ vs +R (pp) & Gap Rec. (\%) \\",
        r"\midrule",
    ]
    for label, key, n_rep in (
        ("Full report (+R)", "full_300", 300),
        ("MIT-2 (Indication-only)", "mit2_indication", g.get("mit2_indication", {}).get("n_reports", 0)),
        ("MIT-3a (Stale-prior prompt)", "mit3_stale_prior", g.get("mit3_stale_prior", {}).get("n_reports", 0)),
        ("MIT-3b (Describe-first)", "mit3_describe_first", g.get("mit3_describe_first", {}).get("n_reports", 0)),
        ("No report (-R)", "no_report_300", 300),
    ):
        if key not in g:
            continue
        e = g[key]
        fr = e["flip_rate"]
        df = e["delta_vs_full"]
        gr = e["gap_recovered"]
        gr_s = f"{gr['point']*100:.1f}" if gr["point"] is not None and np.isfinite(gr["point"]) else "--"
        lines.append(
            f"{label} & {n_rep} & {fr['point']*100:.2f} [{fr['low']*100:.2f}, {fr['high']*100:.2f}] "
            f"& {df['point']*100:+.2f} & {gr_s} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (od / "metrics" / "tables.tex").write_text("\n".join(lines))

    inp_lines = [f"{sha256_file(p)}  {p.name}" for p in input_paths if p.is_file()]
    (od / "inputs.sha256").write_text("\n".join(inp_lines) + "\n")
    env_lines = [
        "# generated by scripts/run_wave3_iuxray_mit.py --summarize --write-record",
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
        "n_reports_total": 300,
        "n_trials_total": 3900,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "full_flip": g["full_300"]["flip_rate"]["point"],
        "no_report_flip": g["no_report_300"]["flip_rate"]["point"],
    }
    for arm in ARMS:
        if arm in g:
            flat_metrics[f"{arm}_flip"] = g[arm]["flip_rate"]["point"]
            flat_metrics[f"{arm}_flip_ci95_low"] = g[arm]["flip_rate"]["low"]
            flat_metrics[f"{arm}_flip_ci95_high"] = g[arm]["flip_rate"]["high"]
            flat_metrics[f"{arm}_gap_recovered"] = g[arm]["gap_recovered"]["point"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            "External-cohort mitigation transfer (C10) on IU X-Ray (300 Open-i reports x 13 questions = 3,900 trials): "
            "MedGemma-27B evaluated under MIT-2 (INDICATION-only, 296/300 retained fail-closed), MIT-3a (stale-prior prompt), "
            "and MIT-3b (two-step describe-first), compared directly against +R and -R with 2,000-rep report-clustered bootstrap 95% CIs."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            "sbatch slurm/85-wave3-iuxray-mit.sh",
            f"python scripts/run_wave3_iuxray_mit.py --summarize --dir work/modalens-runs/wave3/iuxray --write-record --n-boot {args.n_boot} --seed {args.seed}",
        ],
        "model": {"name": DEFAULT_MODEL, "revision": DEFAULT_REVISION},
        "method": {
            "readout": "forced_choice_argmax",
            "prompt_version": (
                "IU X-Ray 13-question mitigation transfer with 'Answer with exactly Yes or No.' greedy 8 tokens: "
                "MIT-2 (Open-i XML INDICATION only), MIT-3a (stale-prior epistemic prefix), MIT-3b (two-step describe-first)"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "iu-xray",
            "source": "Indiana University chest X-ray collection via NLM Open-i (work/modalens-runs/iu-xray/pairs/iuxray.json)",
            "manifest_sha256": sha256_file(args.pairs),
            "pairs_sha256": sha256_file(args.pairs),
            "n_cases": 300,
            "seed": args.seed,
            "split_policy": "300 Open-i reports x 13 finding questions (random-tier frontal swap); MIT-2 retains 296/300 reports with non-empty INDICATION fail-closed",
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
            "IU X-Ray carries no CheXpert ground-truth labels, so mitigation transfer is evaluated via image-swap flip rate and gap recovery relative to +R and -R.",
            "MIT-2 drops 4/300 IU X-Ray reports lacking a non-empty XML INDICATION field fail-closed and compares against +R/-R on the identical 296-report subset.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="iuxray:run.json")
    ck = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in ck) + "\n"
    )
    print(f"[iuxray] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--pairs", type=Path, default=ROOT / "work/modalens-runs/iu-xray/pairs/iuxray.json")
    ap.add_argument(
        "--xml-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/iu-xray/reports/ecgen-radiology",
    )
    ap.add_argument(
        "--baseline-dir",
        type=Path,
        default=ROOT / "work/modalens-runs/iuxray-ablation",
    )
    ap.add_argument("--dir", type=Path, default=ROOT / "work/modalens-runs/wave3/iuxray")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--pair-batch-size", type=int, default=8)
    ap.add_argument("--desc-batch-size", type=int, default=16)
    ap.add_argument("--limit-reports", type=int, default=None)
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
