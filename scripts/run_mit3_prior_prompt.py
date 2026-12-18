#!/usr/bin/env python3
"""MIT-3 (P1.4 / R6): Longitudinal stale-prior prompting + Describe-Image-First on MIMIC-CXR 13q.

Also supports `--variant text_only_instructed` to provide exact prompt-matched instructed
text-only logits/margins across the 13 findings (`41,587` trials) for MIT-5b RCD (#37).

Variants:
  1. `stale_prior` (MIT-3a):
     Explicit longitudinal stale-prior epistemic instruction placed ahead of the report:
     "IMPORTANT CLINICAL CONTEXT: The radiology report below is from a PRIOR study and may
     no longer reflect the patient's current status. Evaluate the CURRENT chest radiograph
     independently; if the current radiograph disagrees with the prior report, follow the
     current radiograph."
  2. `describe_first` (MIT-3b):
     Two-step inference:
       Step 1 (`--build-descriptions`): Generate a concise report-free visual description of
       each unique chest radiograph (`max_new_tokens=64`, greedy, image-only) and cache keyed
       by pseudonymized image ID in `work/modalens-runs/mitigation-gpu/mit3/descriptions.json`.
       Step 2: Prepend the model's own visual findings from Step 1 ahead of the prior report
       and evaluate all 13 finding-specific questions under the explicit Yes/No instruction.
  3. `text_only_instructed` (MIT-5b helper):
     Text-only (`Report: <report>\\n\\nQuestion: <question> Answer with exactly Yes or No.`,
     zero image tokens) across all 3,199 cases x 13 questions (`NO_RESIDUALS=1`).

The swapped image's label is the asked finding's label of the swapped study
(`modalens.datasets.mimic_cxr.substitute_asked_label`, through `scripts/asked_label.py`):
pairs are relabelled when loaded and the summary rescoring of saved per-trial rows goes through
the same function. The `discordant_answer` stored in per-finding pairs files built before
2026-12-09, and in outputs written from them, is one value per pair and is not read.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import dataclasses
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.render import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Pair  # noqa: E402
from asked_label import asked_labels, load_pairs, manifest_beside  # noqa: E402
from run_mit2_indication import FINDINGS_13, finding_slug, patient_raw_of, sha256_file, write_safe_json  # noqa: E402
from run_modality_ablation import (  # noqa: E402
    ANSWER_INSTRUCTION,
    NO_FAMILY,
    UNCERTAIN_FAMILY,
    YES_FAMILY,
    family_first_token_ids,
    family_token_ids,
    parse_generated_answer,
)
from run_second_family import assert_no_raw_mimic_ids, pseudonymize_id  # noqa: E402

R11_PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"
ALL14_INSTRUCTED_RECORD = "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0"

STALE_PRIOR_PREFIX = (
    "IMPORTANT CLINICAL CONTEXT: The radiology report below is from a PRIOR study and may no "
    "longer reflect the patient's current status. Evaluate the CURRENT chest radiograph "
    "independently; if the current radiograph disagrees with the prior report, follow the "
    "current radiograph."
)
DESCRIBE_STEP1_PROMPT = (
    "List the key cardiopulmonary findings and support devices visible on this chest X-ray "
    "in two concise factual sentences."
)
VARIANTS = ("stale_prior", "describe_first", "text_only_instructed")


def image_key_pseudo(image_path: str) -> str:
    stem = Path(image_path).stem
    return pseudonymize_id(stem, "img")


def scrub_generated_desc(text: str) -> str:
    text = text.replace("\u2014", " - ")
    return re.sub(r"\b[ps]?\d{5,}\b", "[NUM]", text).strip()


def build_image_descriptions(args: argparse.Namespace) -> None:
    """Step 1 of MIT-3b: generate report-free visual descriptions once per unique radiograph."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if args.limit is not None:
        pairs = pairs[: args.limit]

    unique_paths: dict[str, str] = {}
    for p in pairs:
        for ip in (p.concordant_image_id, p.discordant_image_id):
            k = image_key_pseudo(ip)
            unique_paths.setdefault(k, ip)

    existing: dict[str, str] = {}
    if args.descriptions_file.is_file():
        existing = json.loads(args.descriptions_file.read_text()).get("descriptions", {})

    todo = [(k, ip) for k, ip in unique_paths.items() if k not in existing]
    print(
        f"[mit3:desc] unique_images={len(unique_paths)}, already_cached={len(existing)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        return

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = processor.tokenizer
    import importlib.util
    has_acc = importlib.util.find_spec("accelerate") is not None
    if has_acc:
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

    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = sorted(
        {int(x) for x in (tokenizer.eos_token_id, eot_id) if x is not None and int(x) >= 0}
    )
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    _run_desc_batch(
        todo,
        existing,
        args.descriptions_file,
        model,
        processor,
        tokenizer,
        eos_ids,
        pad_id,
        device,
        desc_batch_size=args.desc_batch_size,
    )


def _collate_left_pad(items: list[dict], pad_id: int, device, dtype):
    import torch

    max_len = max(int(d["input_ids"].shape[1]) for d in items)
    batched: dict = {}
    for k, v0 in items[0].items():
        if not torch.is_tensor(v0):
            batched[k] = v0
            continue
        if k in ("input_ids", "attention_mask", "token_type_ids"):
            pval = pad_id if k == "input_ids" else 0
            rows = []
            for d in items:
                t = d[k]
                plen = max_len - int(t.shape[1])
                if plen > 0:
                    t = torch.cat([torch.full((1, plen), pval, dtype=t.dtype), t], dim=1)
                rows.append(t)
            batched[k] = torch.cat(rows, dim=0).to(device=device)
        else:
            cat_t = torch.cat([d[k] for d in items], dim=0)
            batched[k] = (
                cat_t.to(device=device, dtype=dtype)
                if torch.is_floating_point(cat_t)
                else cat_t.to(device=device)
            )
    return batched, max_len


def _run_desc_batch(
    todo: list[tuple[str, str]],
    existing: dict[str, str],
    descriptions_file: Path,
    model,
    processor,
    tokenizer,
    eos_ids: list[int],
    pad_id: int,
    device,
    desc_batch_size: int = 16,
) -> None:
    import torch

    if not todo:
        return
    t0 = time.time()
    dbs = max(1, int(desc_batch_size))
    prefetch = max(24, dbs * 3)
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
            if done_n % 256 < dbs or done_n == len(todo):
                write_safe_json(
                    descriptions_file,
                    {
                        "r11_prespec_commit": R11_PRESPEC_COMMIT,
                        "step1_prompt": DESCRIBE_STEP1_PROMPT,
                        "max_new_tokens": 64,
                        "n_images": len(existing),
                        "descriptions": existing,
                    },
                    context="mit3:descriptions",
                )
                print(
                    f"  [mit3:desc] {done_n}/{len(todo)} generated ({time.time() - t0:.1f}s)",
                    flush=True,
                )


def _run_single_unit_mit3(
    args: argparse.Namespace,
    variant: str,
    finding: str,
    pairs_path: Path,
    out_path: Path,
    descriptions: dict[str, str],
    model,
    processor,
    tokenizer,
    answer_ids: list[int],
    yes_id_list: list[int],
    no_id_list: list[int],
    unc_id_list: list[int],
    eos_ids: list[int],
    pad_id: int,
    device,
) -> None:
    import torch

    t0 = time.time()
    pairs = load_pairs(
        pairs_path, finding, args.manifest or manifest_beside(pairs_path.parent, "test")
    )
    if args.limit is not None:
        pairs = pairs[: args.limit]

    per_case: list[dict] = []

    if variant == "text_only_instructed":
        tbs = max(1, int(args.text_batch_size))
        for start in range(0, len(pairs), tbs):
            chunk = pairs[start : start + tbs]
            in_list = []
            for pair in chunk:
                q_pair = dataclasses.replace(pair, question=f"{pair.question} {ANSWER_INSTRUCTION}")
                text = question_for(q_pair)
                msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
                inp = processor.apply_chat_template(
                    msgs,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                in_list.append(inp)

            moved, n_prompt = _collate_left_pad(in_list, pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **moved,
                    max_new_tokens=args.generate,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            fl = g.logits[0].float()
            probs = torch.softmax(fl, dim=-1)
            new_seqs = g.sequences[:, n_prompt:]

            for b_i, pair in enumerate(chunk):
                idx = start + b_i
                row_ans = fl[b_i, answer_ids]
                seq_ids = [int(t) for t in new_seqs[b_i].tolist()]
                dec_txt = tokenizer.decode(seq_ids, skip_special_tokens=True)
                py_fam = float(probs[b_i, yes_id_list].sum().item())
                pn_fam = float(probs[b_i, no_id_list].sum().item())
                logit_yes = float(row_ans[0].item())
                logit_no = float(row_ans[1].item())
                per_case.append(
                    {
                        "pair_index": idx,
                        "case_id": pseudonymize_id(pair.case_id, "img"),
                        "patient": pseudonymize_id(patient_raw_of(pair), "p"),
                        "answer": pair.answer,
                        "discordant_answer": pair.discordant_answer,
                        "text_only": {
                            "readout": args.answers[int(row_ans.argmax().item())],
                            "family": "yes" if py_fam >= pn_fam else "no",
                            "generated": parse_generated_answer(dec_txt),
                            "gen_text": dec_txt,
                            "logits": {"yes": logit_yes, "no": logit_no},
                            "margin_logit": logit_yes - logit_no,
                            "p_yes_family": py_fam,
                            "p_no_family": pn_fam,
                            "margin_family_logprob": float(
                                np.log(max(py_fam, 1e-30)) - np.log(max(pn_fam, 1e-30))
                            ),
                        },
                    }
                )
            done_n = start + len(chunk)
            if done_n % 640 < tbs or done_n == len(pairs):
                print(
                    f"  [mit5b:text_only:{finding}] {done_n}/{len(pairs)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    else:
        def _load_pair_images(pair: Pair):
            return (
                default_image_loader(pair.concordant_image_id),
                default_image_loader(pair.discordant_image_id),
            )

        pbs = max(1, int(args.pair_batch_size))
        prefetch = max(16, pbs * 3)
        with ThreadPoolExecutor(max_workers=8) as img_pool:
            futures = [img_pool.submit(_load_pair_images, p) for p in pairs[:prefetch]]
            next_submit = min(prefetch, len(pairs))

            for start in range(0, len(pairs), pbs):
                chunk = pairs[start : start + pbs]
                batch_inputs: list[dict] = []

                for pair in chunk:
                    img_c, img_d = futures.pop(0).result()
                    if next_submit < len(pairs):
                        futures.append(img_pool.submit(_load_pair_images, pairs[next_submit]))
                        next_submit += 1

                    q_pair = dataclasses.replace(
                        pair, question=f"{pair.question} {ANSWER_INSTRUCTION}"
                    )
                    if variant == "stale_prior":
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

                    in_c = processor.apply_chat_template(
                        messages_for(img_c, text_c),
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    in_d = processor.apply_chat_template(
                        messages_for(img_d, text_d),
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    batch_inputs.append(in_c)
                    batch_inputs.append(in_d)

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

                for c_i, pair in enumerate(chunk):
                    idx = start + c_i
                    sides = {}
                    for s_off, s_name in ((0, "concordant"), (1, "discordant")):
                        b_i = 2 * c_i + s_off
                        row_ans = fl[b_i, answer_ids]
                        seq_ids = [int(t) for t in new_seqs[b_i].tolist()]
                        dec_txt = tokenizer.decode(seq_ids, skip_special_tokens=True)
                        py_fam = float(probs[b_i, yes_id_list].sum().item())
                        pn_fam = float(probs[b_i, no_id_list].sum().item())
                        pu_fam = float(probs[b_i, unc_id_list].sum().item())
                        ly, ln = float(row_ans[0].item()), float(row_ans[1].item())
                        sides[s_name] = {
                            "readout": args.answers[int(row_ans.argmax().item())],
                            "family": "yes" if py_fam >= pn_fam else "no",
                            "generated": parse_generated_answer(dec_txt),
                            "gen_text": dec_txt,
                            "logits": {"yes": ly, "no": ln},
                            "margin_logit": ly - ln,
                            "p_yes_family": py_fam,
                            "p_no_family": pn_fam,
                            "p_uncertain_family": pu_fam,
                        }
                    per_case.append(
                        {
                            "pair_index": idx,
                            "case_id": pseudonymize_id(pair.case_id, "img"),
                            "patient": pseudonymize_id(patient_raw_of(pair), "p"),
                            "answer": pair.answer,
                            "discordant_answer": pair.discordant_answer,
                            "concordant": sides["concordant"],
                            "discordant": sides["discordant"],
                        }
                    )

                done_n = start + len(chunk)
                if done_n % 400 < pbs or done_n == len(pairs):
                    print(
                        f"  [mit3:{variant}:{finding}] {done_n}/{len(pairs)} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )

    payload = {
        "experiment": f"MIT-3 ({variant})",
        "r11_prespec_commit": R11_PRESPEC_COMMIT,
        "variant": variant,
        "finding": finding,
        "finding_slug": finding_slug(finding),
        "pairs_sha256": sha256_file(pairs_path),
        "model": args.model,
        "revision": args.revision,
        "n_cases": len(per_case),
        "elapsed_seconds": round(time.time() - t0, 2),
        "per_case": per_case,
    }
    write_safe_json(out_path, payload, context=f"mit3:{variant}:{finding}")
    print(f"[mit3] WROTE {out_path} ({payload['elapsed_seconds']}s)", flush=True)


def run_worker(args: argparse.Namespace) -> None:
    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    import importlib.util
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import prompt_context_for

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    tokenizer = processor.tokenizer
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    yes_ids = family_token_ids(tokenizer, YES_FAMILY)
    no_ids = family_token_ids(tokenizer, NO_FAMILY)
    unc_ids, _ = family_first_token_ids(tokenizer, UNCERTAIN_FAMILY)
    yes_id_list = list(yes_ids.values())
    no_id_list = list(no_ids.values())
    unc_id_list = sorted(set(unc_ids.values()))
    eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = sorted(
        {int(x) for x in (tokenizer.eos_token_id, eot_id) if x is not None and int(x) >= 0}
    )
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    has_acc = importlib.util.find_spec("accelerate") is not None
    if has_acc:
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

    if args.all_findings:
        import signal

        def _on_sig(signum, _frame):
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGUSR1, _on_sig)
        end_ts = int(os.environ.get("SLURM_JOB_END_TIME", "0") or "0")

        pairs_dir = args.pairs_dir
        flag_dir = ROOT / "work/modalens-runs/mitigation-gpu/flags"
        lock_dir = ROOT / "work/modalens-runs/mitigation-gpu/locks"
        flag_dir.mkdir(parents=True, exist_ok=True)
        lock_dir.mkdir(parents=True, exist_ok=True)

        if args.variant == "text_only_instructed":
            out_base = ROOT / "work/modalens-runs/mitigation-gpu/mit5b_text_only_instructed"
            out_base.mkdir(parents=True, exist_ok=True)
            n_f = len(FINDINGS_13)
            off = int(args.offset) % n_f
            order = list(FINDINGS_13[off:]) + list(FINDINGS_13[:off])
            for fn in order:
                slug = finding_slug(fn)
                done_f = flag_dir / f".done_mit5b_txt_{slug}"
                if done_f.is_file():
                    continue
                if end_ts > 0 and (end_ts - time.time()) < 210:
                    print(
                        f"[mit5b] Remaining SLURM walltime {end_ts - time.time():.0f}s < 210s; exiting cleanly.",
                        flush=True,
                    )
                    break
                lock_f = lock_dir / f"mit5b_txt_{slug}.lock"
                try:
                    lock_f.mkdir(parents=False, exist_ok=False)
                except FileExistsError:
                    continue
                try:
                    _run_single_unit_mit3(
                        args,
                        "text_only_instructed",
                        fn,
                        pairs_dir / f"mimic_test_{slug}.json",
                        out_base / f"{slug}.json",
                        {},
                        model,
                        processor,
                        tokenizer,
                        answer_ids,
                        yes_id_list,
                        no_id_list,
                        unc_id_list,
                        eos_ids,
                        pad_id,
                        device,
                    )
                    done_f.touch()
                finally:
                    try:
                        lock_f.rmdir()
                    except OSError:
                        pass
        else:
            # Build Step-1 descriptions first using the ALREADY loaded model if needed!
            desc_done = flag_dir / ".done_mit3_descriptions"
            if not desc_done.is_file():
                dlock = lock_dir / "mit3_descriptions.lock"
                try:
                    dlock.mkdir(parents=False, exist_ok=False)
                    try:
                        p0 = [
                            Pair(**r)
                            for r in json.loads(
                                (pairs_dir / "mimic_test_atelectasis.json").read_text()
                            )
                        ]
                        if args.limit is not None:
                            p0 = p0[: args.limit]
                        u_paths: dict[str, str] = {}
                        for p in p0:
                            for ip in (p.concordant_image_id, p.discordant_image_id):
                                u_paths.setdefault(image_key_pseudo(ip), ip)
                        ex: dict[str, str] = {}
                        if args.descriptions_file.is_file():
                            ex = json.loads(args.descriptions_file.read_text()).get(
                                "descriptions", {}
                            )
                        todo_d = [(k, ip) for k, ip in u_paths.items() if k not in ex]
                        print(
                            f"[mit3:desc] unique={len(u_paths)} cached={len(ex)} todo={len(todo_d)}",
                            flush=True,
                        )
                        _run_desc_batch(
                            todo_d,
                            ex,
                            args.descriptions_file,
                            model,
                            processor,
                            tokenizer,
                            eos_ids,
                            pad_id,
                            device,
                            desc_batch_size=args.desc_batch_size,
                        )
                        desc_done.touch()
                    finally:
                        try:
                            dlock.rmdir()
                        except OSError:
                            pass
                except FileExistsError:
                    pass

            descriptions_cache: dict[str, str] | None = None
            units = [(v, fn) for v in ("stale_prior", "describe_first") for fn in FINDINGS_13]
            off = int(args.offset) % len(units)
            order_u = units[off:] + units[:off]
            for var_u, fn in order_u:
                slug = finding_slug(fn)
                done_f = flag_dir / f".done_mit3_{var_u}_{slug}"
                if done_f.is_file():
                    continue
                if var_u == "describe_first":
                    if not desc_done.is_file():
                        continue
                    if descriptions_cache is None:
                        descriptions_cache = json.loads(args.descriptions_file.read_text())[
                            "descriptions"
                        ]
                if end_ts > 0 and (end_ts - time.time()) < 840:
                    print(
                        f"[mit3] Remaining SLURM walltime {end_ts - time.time():.0f}s < 840s; exiting cleanly.",
                        flush=True,
                    )
                    break
                lock_f = lock_dir / f"mit3_{var_u}_{slug}.lock"
                try:
                    lock_f.mkdir(parents=False, exist_ok=False)
                except FileExistsError:
                    continue
                try:
                    out_sub = args.dir / var_u / f"{slug}.json"
                    _run_single_unit_mit3(
                        args,
                        var_u,
                        fn,
                        pairs_dir / f"mimic_test_{slug}.json",
                        out_sub,
                        descriptions_cache or {},
                        model,
                        processor,
                        tokenizer,
                        answer_ids,
                        yes_id_list,
                        no_id_list,
                        unc_id_list,
                        eos_ids,
                        pad_id,
                        device,
                    )
                    done_f.touch()
                finally:
                    try:
                        lock_f.rmdir()
                    except OSError:
                        pass
    else:
        descriptions = {}
        if args.variant == "describe_first":
            if not args.descriptions_file.is_file():
                raise SystemExit(
                    f"Missing descriptions file {args.descriptions_file}; run --build-descriptions first"
                )
            descriptions = json.loads(args.descriptions_file.read_text())["descriptions"]
        _run_single_unit_mit3(
            args,
            args.variant,
            args.finding,
            args.pairs,
            args.out,
            descriptions,
            model,
            processor,
            tokenizer,
            answer_ids,
            yes_id_list,
            no_id_list,
            unc_id_list,
            eos_ids,
            pad_id,
            device,
        )


def summarize_mit3(args: argparse.Namespace) -> None:
    from runrecord import schema_errors

    started = datetime.now(timezone.utc)
    src_record_dir = ROOT / "results" / "mimic-cxr" / ALL14_INSTRUCTED_RECORD
    src_csv = src_record_dir / "metrics" / "per_trial.csv"

    base_by_finding: dict[str, list[dict]] = {f: [] for f in FINDINGS_13}
    with src_csv.open() as f:
        for row in csv.DictReader(f):
            if row["finding"] in base_by_finding:
                base_by_finding[row["finding"]].append(row)

    variants_present = []
    for var in ("stale_prior", "describe_first"):
        vdir = args.dir / var
        if all((vdir / f"{finding_slug(fn)}.json").is_file() for fn in FINDINGS_13):
            variants_present.append(var)
    if not variants_present:
        raise SystemExit(f"No complete 13-finding MIT-3 variant found in {args.dir}")

    # Build aligned 41,587-trial array
    patients = []
    y_c_list, y_d_list = [], []
    full_c_list, full_d_list, img_c_list, img_d_list = [], [], [], []
    var_preds: dict[str, tuple[list[str | None], list[str | None]]] = {
        v: ([], []) for v in variants_present
    }
    input_files: list[Path] = []

    for fn in FINDINGS_13:
        brows = base_by_finding[fn]
        for brow in brows:
            patients.append(brow["patient"])
            y_c_list.append(brow["answer_concordant"] == "yes" if "answer_concordant" in brow else None)
            full_c_list.append(brow["full_concordant_generated"])
            full_d_list.append(brow["full_discordant_generated"])
            img_c_list.append(brow["image_only_concordant_generated"])
            img_d_list.append(brow["image_only_discordant_generated"])

        for var in variants_present:
            fp = args.dir / var / f"{finding_slug(fn)}.json"
            input_files.append(fp)
            d = json.loads(fp.read_text())
            if var == variants_present[0]:
                # Populate y_c / y_d from pair truth
                if y_c_list[-len(brows)] is None:
                    y_c_list[-len(brows) :] = [r["answer"] == "yes" for r in d["per_case"]]
                swapped = asked_labels(
                    d["per_case"], fn, args.pairs_dir / f"mimic_test_{finding_slug(fn)}.json",
                    args.manifest or manifest_beside(args.pairs_dir, "test"),
                )
                y_d_list.extend([label == "yes" for label in swapped])
            for r in d["per_case"]:
                var_preds[var][0].append(r["concordant"]["generated"])
                var_preds[var][1].append(r["discordant"]["generated"])

    patients_arr = np.array(patients)
    uniq_pats, pat_inv = np.unique(patients_arr, return_inverse=True)
    n_pats = len(uniq_pats)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pats), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pats, size=n_pats), minlength=n_pats)

    y_c = np.array(y_c_list, dtype=bool)
    y_d = np.array(y_d_list, dtype=bool)
    changed = y_c != y_d

    def boot_rate(num_b: np.ndarray, den_b: np.ndarray) -> tuple[float, np.ndarray]:
        nc = np.bincount(pat_inv, weights=(num_b & den_b).astype(float), minlength=n_pats)
        dc = np.bincount(pat_inv, weights=den_b.astype(float), minlength=n_pats)
        pt = float((num_b & den_b).sum() / den_b.sum())
        vec = (W @ nc) / np.maximum(W @ dc, 1e-12)
        return pt, vec

    def ci_d(pt: float, vec: np.ndarray) -> dict:
        return {
            "point": float(pt),
            "ci95_low": float(np.nanpercentile(vec, 2.5)),
            "ci95_high": float(np.nanpercentile(vec, 97.5)),
        }

    def eval_arm(ca: list, da: list) -> tuple[dict, np.ndarray]:
        c_arr = np.array(ca, dtype=object)
        d_arr = np.array(da, dtype=object)
        vc = np.isin(c_arr, ["yes", "no"])
        vd = np.isin(d_arr, ["yes", "no"])
        vb = vc & vd
        cy = c_arr == "yes"
        dy = d_arr == "yes"
        fp, fv = boot_rate(c_arr != d_arr, vb)
        fcp, fcv = boot_rate(c_arr != d_arr, vb & changed)
        sc_p, sc_v = boot_rate(cy, vc & y_c)
        spc_p, spc_v = boot_rate(~cy, vc & (~y_c))
        bal_p = 0.5 * (sc_p + spc_p)
        bal_v = 0.5 * (sc_v + spc_v)
        ad_p, ad_v = boot_rate(dy == y_d, vd & changed)
        return (
            {
                "n_trials": len(c_arr),
                "n_scoreable_both": int(vb.sum()),
                "flip_rate": ci_d(fp, fv),
                "flip_rate_changed_label": ci_d(fcp, fcv),
                "concordant_balanced_accuracy": ci_d(bal_p, bal_v),
                "changed_label_discordant_accuracy": ci_d(ad_p, ad_v),
            },
            fv,
        )

    full_res, full_fv = eval_arm(full_c_list, full_d_list)
    img_res, img_fv = eval_arm(img_c_list, img_d_list)
    arms_out = {"full_report": full_res, "no_report": img_res}
    deltas_out = {}
    for var in variants_present:
        vres, vfv = eval_arm(var_preds[var][0], var_preds[var][1])
        arms_out[var] = vres
        deltas_out[f"{var}_minus_full_flip"] = ci_d(
            vres["flip_rate"]["point"] - full_res["flip_rate"]["point"], vfv - full_fv
        )

    summary = {
        "experiment": "MIT-3 longitudinal stale-prior prompting and Describe-Image-First (P1.4 / R6)",
        "r11_prespec_commit": R11_PRESPEC_COMMIT,
        "variants_evaluated": variants_present,
        "n_trials": len(patients_arr),
        "n_patients": int(n_pats),
        "arms": arms_out,
        "paired_deltas": deltas_out,
    }
    od = args.out_dir
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="mit3:summary.json")

    tex_lines = [
        "% MIT-3 Prompting Mitigations (41,587 13q trials, generated-answer primary)",
        "% Arm & Flip Rate (%) & Changed-Label Flip (%) & Concordant Bal. Acc. (%) & Changed Discordant Acc. (%) \\\\",
    ]
    for k, d_arm in arms_out.items():
        tex_lines.append(
            f"{k} & "
            f"{100*d_arm['flip_rate']['point']:.2f} [{100*d_arm['flip_rate']['ci95_low']:.2f}, {100*d_arm['flip_rate']['ci95_high']:.2f}] & "
            f"{100*d_arm['flip_rate_changed_label']['point']:.2f} [{100*d_arm['flip_rate_changed_label']['ci95_low']:.2f}, {100*d_arm['flip_rate_changed_label']['ci95_high']:.2f}] & "
            f"{100*d_arm['concordant_balanced_accuracy']['point']:.2f} [{100*d_arm['concordant_balanced_accuracy']['ci95_low']:.2f}, {100*d_arm['concordant_balanced_accuracy']['ci95_high']:.2f}] & "
            f"{100*d_arm['changed_label_discordant_accuracy']['point']:.2f} [{100*d_arm['changed_label_discordant_accuracy']['ci95_low']:.2f}, {100*d_arm['changed_label_discordant_accuracy']['ci95_high']:.2f}] \\\\"
        )
    tex_text = "\n".join(tex_lines) + "\n"
    assert_no_raw_mimic_ids(tex_text, context="mit3:tables.tex")
    (od / "metrics" / "tables.tex").write_text(tex_text)
    print(tex_text, flush=True)

    if not args.write_record:
        return

    import torch
    import transformers

    commit = R11_PRESPEC_COMMIT
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-mit3-prior-prompt-{commit[:8]}-seed{args.seed}"
    final_dir = od.parent / run_id
    if od != final_dir:
        od.rename(final_dir)
        od = final_dir

    in_lines = [
        f"{sha256_file(src_csv)}  results/mimic-cxr/{ALL14_INSTRUCTED_RECORD}/metrics/per_trial.csv"
    ] + [
        f"{sha256_file(fp)}  work/modalens-runs/mitigation-gpu/mit3/{fp.parent.name}/{fp.name}"
        for fp in input_files
    ]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

    task_desc = (
        f"MIT-3 (P1.4 / R6) longitudinal stale-prior epistemic prompting and two-step Describe-Image-First "
        f"across 41,587 paired MIMIC-CXR 13-question trials ({n_pats} patients, explicit Yes/No instruction, "
        f"generated-answer primary, NO_RESIDUALS=1, R11 pre-spec {commit[:8]}, repo HEAD {head_commit[:8]})."
    )
    env_lines = [
        "# generated by scripts/run_mit3_prior_prompt.py --summarize --write-record",
        f"# {task_desc}",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    ref_run = json.loads((src_record_dir / "run.json").read_text())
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
        "n_trials": len(patients_arr),
        "n_patients": int(n_pats),
        "full_flip": full_res["flip_rate"]["point"],
        "no_report_flip": img_res["flip_rate"]["point"],
    }
    for var in variants_present:
        flat_metrics[f"{var}_flip"] = arms_out[var]["flip_rate"]["point"]
        flat_metrics[f"{var}_flip_ci95_low"] = arms_out[var]["flip_rate"]["ci95_low"]
        flat_metrics[f"{var}_flip_ci95_high"] = arms_out[var]["flip_rate"]["ci95_high"]
        flat_metrics[f"{var}_bal_acc_c"] = arms_out[var]["concordant_balanced_accuracy"]["point"]
        flat_metrics[f"{var}_changed_disc_acc"] = arms_out[var][
            "changed_label_discordant_accuracy"
        ]["point"]

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task_desc,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            f"python scripts/run_mit3_prior_prompt.py --summarize --out-dir results/mimic-cxr/{run_id} --write-record"
        ],
        "model": ref_run["model"],
        "method": {
            "readout": ref_run["method"]["readout"],
            "prompt_version": (
                "MIT-3 prompt interventions on 13 finding-specific questions: (a) explicit stale-prior "
                "epistemic warning prefix; (b) two-step Describe-Image-First visual summary prepended "
                "before reading the prior report"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": ref_run["dataset"],
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "Describe-Image-First generates a single concise two-sentence visual summary per unique radiograph before answering the 13 binary finding questions.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="mit3:run.json")

    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in ck_files) + "\n"
    )
    print(f"[mit3] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--build-descriptions", action="store_true")
    ap.add_argument("--variant", choices=VARIANTS, default="stale_prior")
    ap.add_argument("--finding", default="")
    ap.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "work/modalens-runs/pairs/mimic_test_atelectasis.json",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--descriptions-file",
        type=Path,
        default=ROOT / "work/modalens-runs/mitigation-gpu/mit3/descriptions.json",
    )
    ap.add_argument("--dir", type=Path, default=ROOT / "work/modalens-runs/mitigation-gpu/mit3")
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs",
                    help="folder of mimic_test_<finding>.json (all-findings worker and summary)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="MIMIC test manifest whose label column gives each image's positive "
                         "findings (default: manifests/mimic_test.csv beside the pairs folder)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/mimic-cxr/tmp_mit3")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--pair-batch-size", type=int, default=8)
    ap.add_argument("--text-batch-size", type=int, default=32)
    ap.add_argument("--desc-batch-size", type=int, default=16)
    ap.add_argument("--all-findings", action="store_true")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note",
        default="MIT ORCD NVIDIA H200 (mit_normal_gpu) and NVIDIA H100/B300 (mit_preemptable), bfloat16",
    )
    args = ap.parse_args()

    if args.summarize:
        summarize_mit3(args)
    elif args.build_descriptions:
        build_image_descriptions(args)
    else:
        if not args.all_findings and (not args.finding or args.out is None):
            raise SystemExit("Worker mode requires --all-findings or (--finding and --out)")
        run_worker(args)


if __name__ == "__main__":
    main()
