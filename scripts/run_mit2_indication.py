#!/usr/bin/env python3
"""MIT-2 (P1.3 / R5): Section-selective indication-only conditioning on MIMIC-CXR 13q.

Strips diagnostic FINDINGS and IMPRESSION sections from raw MIMIC-CXR reports and retains
only INDICATION / HISTORY clinical context via the vendored MIT-LCP section splitter plus
study-level rules in MODALENS_MIMIC_SECTION_RULES. Cases lacking both INDICATION and HISTORY
are counted and dropped fail-closed (never replaced with empty or diagnostic text).

Evaluates MedGemma-27B across the 13 finding-specific CheXpert questions under the frozen R11
primary protocol (explicit "Answer with exactly Yes or No." instruction, greedy 8-token
generated answer + yes/no logits and family probabilities, NO_RESIDUALS=1).

The swapped image's label is the asked finding's label of the swapped study
(modalens.datasets.mimic_cxr.substitute_asked_label, through scripts/asked_label.py): pairs
are relabelled when loaded, and the summary rescoring of saved per-trial rows goes through the
same function. The ``discordant_answer`` stored in per-finding pairs files built before
2026-12-09, and in outputs written from them, is one value per pair and is not read.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.datasets._mimic_cxr_sections import custom_mimic_cxr_rules, section_text  # noqa: E402
from modalens.render import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    default_image_loader,
    messages_for,
    question_for,
)
from modalens.schema import Pair  # noqa: E402
from asked_label import asked_labels, load_pairs, manifest_beside  # noqa: E402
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
PRIMARY_13Q_RECORD = "20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0"
DEFAULT_REPORTS_ROOT = Path("/orcd/pool/006/lceli_shared/data/mimic-cxr-reports")

FINDINGS_13 = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)

_STUDY_PATH_RE = re.compile(r"/(p\d+/p(\d+)/(s\d+))/")
_DEID_RE = re.compile(r"_{2,}")
_WS_RE = re.compile(r"\s+")


def finding_slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patient_raw_of(pair: Pair) -> str:
    m = _STUDY_PATH_RE.search(pair.concordant_image_id or "")
    return f"p{m.group(2)}" if m else pair.case_id


def extract_indication_sections(
    pairs: list[Pair], reports_root: Path
) -> tuple[list[tuple[int, Pair, str]], dict]:
    """Extract INDICATION and HISTORY sections for all pairs using parallel file reads."""
    if not os.environ.get("MODALENS_MIMIC_SECTION_RULES"):
        default_rules = ROOT / "work" / "private" / "mimic_cxr_section_rules.json"
        if default_rules.is_file():
            os.environ["MODALENS_MIMIC_SECTION_RULES"] = str(default_rules)
    c_names, _ = custom_mimic_cxr_rules()

    study_paths: dict[str, Path] = {}
    pair_studies: list[str] = []
    for p in pairs:
        m = _STUDY_PATH_RE.search(p.concordant_image_id or "")
        if not m:
            raise ValueError("Missing /pXX/pXXXXXXXX/sYYYYYYYY/ path segment in concordant_image_id")
        rel, _, sid = m.group(1), m.group(2), m.group(3)
        study_paths[sid] = reports_root / f"{rel}.txt"
        pair_studies.append(sid)

    def _read_one(item: tuple[str, Path]) -> tuple[str, str]:
        sid, pth = item
        return sid, pth.read_text()

    with ThreadPoolExecutor(max_workers=32) as pool:
        raw_by_sid = dict(pool.map(_read_one, study_paths.items()))

    ind_by_sid: dict[str, tuple[str, list[str]]] = {}
    for sid, raw in raw_by_sid.items():
        texts, names, _ = section_text(raw)
        if sid in c_names and "last_paragraph" in names:
            idx = names.index("last_paragraph")
            names[idx] = c_names[sid]
        by_name: dict[str, str] = {}
        for nm, tx in zip(names, texts):
            if tx.strip():
                by_name.setdefault(nm, tx)
        used = [w for w in ("indication", "history") if w in by_name and by_name[w].strip()]
        if not used:
            ind_by_sid[sid] = ("", [])
        else:
            joined = " ".join(by_name[w] for w in used)
            cleaned = _WS_RE.sub(" ", _DEID_RE.sub("", joined)).strip()
            ind_by_sid[sid] = (cleaned, used)

    kept: list[tuple[int, Pair, str]] = []
    n_indication_only = 0
    n_history_only = 0
    n_both = 0
    n_dropped = 0
    for idx, (pair, sid) in enumerate(zip(pairs, pair_studies, strict=True)):
        txt, used = ind_by_sid[sid]
        if not txt:
            n_dropped += 1
            continue
        if used == ["indication"]:
            n_indication_only += 1
        elif used == ["history"]:
            n_history_only += 1
        else:
            n_both += 1
        kept.append((idx, pair, txt))

    meta = {
        "n_pairs_input": len(pairs),
        "n_unique_studies": len(study_paths),
        "n_kept": len(kept),
        "n_dropped_no_indication_or_history": n_dropped,
        "section_source_counts": {
            "indication_only": n_indication_only,
            "history_only": n_history_only,
            "indication_and_history": n_both,
        },
        "custom_rules_loaded": bool(c_names),
        "n_custom_name_rules": len(c_names),
    }
    return kept, meta


def write_safe_json(path: Path, obj: dict, *, context: str) -> None:
    text = json.dumps(obj, indent=2) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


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


def _run_single_finding_mit2(
    args: argparse.Namespace,
    finding: str,
    pairs_path: Path,
    out_path: Path,
    model,
    processor,
    tokenizer,
    answer_ids: list[int],
    yes_ids: dict,
    no_ids: dict,
    yes_id_list: list[int],
    no_id_list: list[int],
    unc_id_list: list[int],
    eos_ids: list[int],
    pad_id: int,
    device,
) -> None:
    import torch

    t0 = time.time()
    all_pairs = load_pairs(
        pairs_path, finding, args.manifest or manifest_beside(pairs_path.parent, "test")
    )
    if args.limit is not None:
        all_pairs = all_pairs[: args.limit]
    kept, sec_meta = extract_indication_sections(all_pairs, args.reports_root)
    if not kept:
        raise SystemExit("Zero cases retained after INDICATION/HISTORY extraction")
    print(
        f"[mit2] finding={finding!r} total={len(all_pairs)} kept={len(kept)} "
        f"dropped={sec_meta['n_dropped_no_indication_or_history']} pair_batch={args.pair_batch_size}",
        flush=True,
    )

    def _load_pair_images(pair: Pair):
        return (
            default_image_loader(pair.concordant_image_id),
            default_image_loader(pair.discordant_image_id),
        )

    per_case: list[dict] = []
    n_tok_orig_list: list[int] = []
    n_tok_ind_list: list[int] = []
    pbs = max(1, int(args.pair_batch_size))
    prefetch = max(16, pbs * 3)

    with ThreadPoolExecutor(max_workers=8) as img_pool:
        futures = [img_pool.submit(_load_pair_images, p) for _, p, _ in kept[:prefetch]]
        next_submit = min(prefetch, len(kept))

        for start in range(0, len(kept), pbs):
            chunk = kept[start : start + pbs]
            batch_inputs: list[dict] = []
            chunk_meta: list[tuple[int, Pair, int, int]] = []

            for pair_idx, pair, ind_text in chunk:
                img_c, img_d = futures.pop(0).result()
                if next_submit < len(kept):
                    futures.append(img_pool.submit(_load_pair_images, kept[next_submit][1]))
                    next_submit += 1

                n_tok_orig = len(tokenizer(pair.report or "", add_special_tokens=False).input_ids)
                n_tok_ind = len(tokenizer(ind_text, add_special_tokens=False).input_ids)
                n_tok_orig_list.append(n_tok_orig)
                n_tok_ind_list.append(n_tok_ind)

                mod_pair = dataclasses.replace(
                    pair,
                    report=ind_text,
                    question=f"{pair.question} {ANSWER_INSTRUCTION}",
                )
                prompt_text = question_for(mod_pair)
                in_c = processor.apply_chat_template(
                    messages_for(img_c, prompt_text),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                in_d = processor.apply_chat_template(
                    messages_for(img_d, prompt_text),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                if not torch.equal(in_c["input_ids"], in_d["input_ids"]):
                    raise RuntimeError(
                        f"Token mismatch between concordant and discordant at index {pair_idx}"
                    )
                batch_inputs.append(in_c)
                batch_inputs.append(in_d)
                chunk_meta.append((pair_idx, pair, n_tok_orig, n_tok_ind))

            batched, n_prompt = _collate_left_pad(batch_inputs, pad_id, device, model.dtype)
            with torch.inference_mode():
                gen_out = model.generate(
                    **batched,
                    max_new_tokens=args.generate,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    output_logits=True,
                    output_hidden_states=False,
                    return_dict_in_generate=True,
                )

            first_logits = gen_out.logits[0].float()
            probs = torch.softmax(first_logits, dim=-1)
            new_seqs = gen_out.sequences[:, n_prompt:]

            for c_i, (pair_idx, pair, n_tok_orig, n_tok_ind) in enumerate(chunk_meta):
                sides = {}
                for s_off, side_name in ((0, "concordant"), (1, "discordant")):
                    b_idx = 2 * c_i + s_off
                    row_ans = first_logits[b_idx, answer_ids]
                    readout_pred = args.answers[int(row_ans.argmax().item())]
                    seq_ids = [int(t) for t in new_seqs[b_idx].tolist()]
                    dec_txt = tokenizer.decode(seq_ids, skip_special_tokens=True)
                    gen_ans = parse_generated_answer(dec_txt)
                    py_fam = float(probs[b_idx, yes_id_list].sum().item())
                    pn_fam = float(probs[b_idx, no_id_list].sum().item())
                    pu_fam = float(probs[b_idx, unc_id_list].sum().item())
                    fam_pred = "yes" if py_fam >= pn_fam else "no"
                    logit_yes = float(row_ans[0].item())
                    logit_no = float(row_ans[1].item())
                    sides[side_name] = {
                        "readout": readout_pred,
                        "family": fam_pred,
                        "generated": gen_ans,
                        "gen_text": dec_txt,
                        "gen_token_ids": seq_ids,
                        "logits": {"yes": logit_yes, "no": logit_no},
                        "margin_logit": logit_yes - logit_no,
                        "p_yes_family": py_fam,
                        "p_no_family": pn_fam,
                        "p_uncertain_family": pu_fam,
                        "margin_family_logprob": float(
                            np.log(max(py_fam, 1e-30)) - np.log(max(pn_fam, 1e-30))
                        ),
                    }

                per_case.append(
                    {
                        "pair_index": pair_idx,
                        "case_id": pseudonymize_id(pair.case_id, "img"),
                        "patient": pseudonymize_id(patient_raw_of(pair), "p"),
                        "answer": pair.answer,
                        "discordant_answer": pair.discordant_answer,
                        "n_tokens_full_report": n_tok_orig,
                        "n_tokens_indication": n_tok_ind,
                        "concordant": sides["concordant"],
                        "discordant": sides["discordant"],
                    }
                )

            done_n = start + len(chunk)
            if done_n % 400 < pbs or done_n == len(kept):
                elapsed = time.time() - t0
                rate = done_n / max(elapsed, 1e-6)
                print(
                    f"  [mit2:{finding}] {done_n}/{len(kept)} cases "
                    f"({elapsed:.1f}s, {rate:.2f} cases/s)",
                    flush=True,
                )

    gen_flips = [
        int(c["concordant"]["generated"] != c["discordant"]["generated"])
        for c in per_case
        if c["concordant"]["generated"] in ("yes", "no")
        and c["discordant"]["generated"] in ("yes", "no")
    ]
    payload = {
        "experiment": "MIT-2 section-selective indication-only conditioning (P1.3 / R5)",
        "r11_prespec_commit": R11_PRESPEC_COMMIT,
        "finding": finding,
        "finding_slug": finding_slug(finding),
        "pairs_sha256": sha256_file(pairs_path),
        "model": args.model,
        "revision": args.revision,
        "answer_instruction": ANSWER_INSTRUCTION,
        "max_new_tokens": args.generate,
        "no_residuals": True,
        "readout_token_ids": dict(zip(args.answers, answer_ids)),
        "yes_family_ids": yes_ids,
        "no_family_ids": no_ids,
        "section_extraction": {
            **sec_meta,
            "mean_tokens_full_report": float(np.mean(n_tok_orig_list)),
            "mean_tokens_indication": float(np.mean(n_tok_ind_list)),
        },
        "quick_summary": {
            "n_kept": len(per_case),
            "n_generated_scoreable_both": len(gen_flips),
            "generated_flip_rate_raw": float(np.mean(gen_flips)) if gen_flips else None,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
        "per_case": per_case,
    }
    write_safe_json(out_path, payload, context=f"mit2:{finding}")
    print(
        f"[mit2] WROTE {out_path} ({len(per_case)} cases in {payload['elapsed_seconds']}s, "
        f"raw_gen_flip={payload['quick_summary']['generated_flip_rate_raw']:.4f})",
        flush=True,
    )


def run_worker(args: argparse.Namespace) -> None:
    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required at scale for MIT-2")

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
    print(f"[mit2] model loaded on device={device} dtype={model.dtype}", flush=True)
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
        args.dir.mkdir(parents=True, exist_ok=True)
        n_f = len(FINDINGS_13)
        off = int(args.offset) % n_f
        order = list(FINDINGS_13[off:]) + list(FINDINGS_13[:off])
        for fn in order:
            slug = finding_slug(fn)
            done_f = flag_dir / f".done_mit2_{slug}"
            if done_f.is_file():
                continue
            if end_ts > 0 and (end_ts - time.time()) < 840:
                print(
                    f"[mit2] Remaining SLURM walltime {end_ts - time.time():.0f}s < 840s; exiting cleanly.",
                    flush=True,
                )
                break
            lock_f = lock_dir / f"mit2_{slug}.lock"
            try:
                lock_f.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                continue
            try:
                _run_single_finding_mit2(
                    args,
                    fn,
                    pairs_dir / f"mimic_test_{slug}.json",
                    args.dir / f"{slug}.json",
                    model,
                    processor,
                    tokenizer,
                    answer_ids,
                    yes_ids,
                    no_ids,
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
        _run_single_finding_mit2(
            args,
            args.finding,
            args.pairs,
            args.out,
            model,
            processor,
            tokenizer,
            answer_ids,
            yes_ids,
            no_ids,
            yes_id_list,
            no_id_list,
            unc_id_list,
            eos_ids,
            pad_id,
            device,
        )


def summarize_mit2(args: argparse.Namespace) -> None:
    from runrecord import schema_errors

    started = datetime.now(timezone.utc)
    src_record_dir = ROOT / "results" / "mimic-cxr" / ALL14_INSTRUCTED_RECORD
    src_csv = src_record_dir / "metrics" / "per_trial.csv"
    if not src_csv.is_file():
        raise SystemExit(f"Missing baseline per_trial.csv: {src_csv}")

    base_by_finding: dict[str, list[dict]] = {f: [] for f in FINDINGS_13}
    with src_csv.open() as f:
        for row in csv.DictReader(f):
            fn = row["finding"]
            if fn in base_by_finding:
                base_by_finding[fn].append(row)
    for fn in FINDINGS_13:
        if len(base_by_finding[fn]) != 3199:
            raise SystemExit(
                f"Expected 3199 rows for {fn} in baseline CSV, got {len(base_by_finding[fn])}"
            )

    finding_files: dict[str, Path] = {}
    joined_trials: list[dict] = []
    sec_meta_ref = None

    for fn in FINDINGS_13:
        fp = args.dir / f"{finding_slug(fn)}.json"
        if not fp.is_file():
            raise SystemExit(f"Missing MIT-2 finding output: {fp}")
        finding_files[fn] = fp
        data = json.loads(fp.read_text())
        if sec_meta_ref is None:
            sec_meta_ref = data["section_extraction"]
        base_rows = base_by_finding[fn]
        swapped = asked_labels(
            data["per_case"], fn, args.pairs_dir / f"mimic_test_{finding_slug(fn)}.json",
            args.manifest or manifest_beside(args.pairs_dir, "test"),
        )
        for rec, swapped_label in zip(data["per_case"], swapped, strict=True):
            pidx = int(rec["pair_index"])
            brow = base_rows[pidx]
            joined_trials.append(
                {
                    "finding": fn,
                    "pair_index": pidx,
                    "patient": brow["patient"],
                    "y_c": rec["answer"] == "yes",
                    "y_d": swapped_label == "yes",
                    "changed": rec["answer"] != swapped_label,
                    "mit2_c_gen": rec["concordant"]["generated"],
                    "mit2_d_gen": rec["discordant"]["generated"],
                    "mit2_c_fam": rec["concordant"]["family"],
                    "mit2_d_fam": rec["discordant"]["family"],
                    "mit2_c_tok": rec["concordant"]["readout"],
                    "mit2_d_tok": rec["discordant"]["readout"],
                    "full_c_gen": brow["full_concordant_generated"],
                    "full_d_gen": brow["full_discordant_generated"],
                    "img_c_gen": brow["image_only_concordant_generated"],
                    "img_d_gen": brow["image_only_discordant_generated"],
                    "full_c_fam": brow["full_concordant_family"],
                    "full_d_fam": brow["full_discordant_family"],
                    "img_c_fam": brow["image_only_concordant_family"],
                    "img_d_fam": brow["image_only_discordant_family"],
                    "full_c_tok": brow["full_concordant_readout"],
                    "full_d_tok": brow["full_discordant_readout"],
                    "img_c_tok": brow["image_only_concordant_readout"],
                    "img_d_tok": brow["image_only_discordant_readout"],
                }
            )

    n_trials = len(joined_trials)
    patients = np.array([t["patient"] for t in joined_trials])
    uniq_pats, pat_inv = np.unique(patients, return_inverse=True)
    n_pats = len(uniq_pats)
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.n_boot, n_pats), dtype=float)
    for b in range(args.n_boot):
        W[b] = np.bincount(rng.integers(0, n_pats, size=n_pats), minlength=n_pats)

    def boot_rate(num_bool: np.ndarray, den_bool: np.ndarray) -> tuple[float, np.ndarray]:
        num_c = np.bincount(pat_inv, weights=(num_bool & den_bool).astype(float), minlength=n_pats)
        den_c = np.bincount(pat_inv, weights=den_bool.astype(float), minlength=n_pats)
        pt = float((num_bool & den_bool).sum() / den_bool.sum())
        vec = (W @ num_c) / np.maximum(W @ den_c, 1e-12)
        return pt, vec

    def ci_dict(pt: float, vec: np.ndarray) -> dict:
        return {
            "point": float(pt),
            "ci95_low": float(np.nanpercentile(vec, 2.5)),
            "ci95_high": float(np.nanpercentile(vec, 97.5)),
        }

    y_c = np.array([t["y_c"] for t in joined_trials], dtype=bool)
    y_d = np.array([t["y_d"] for t in joined_trials], dtype=bool)
    changed = np.array([t["changed"] for t in joined_trials], dtype=bool)
    unchanged = ~changed
    all_mask = np.ones(n_trials, dtype=bool)

    def eval_arm(c_arr: np.ndarray, d_arr: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
        valid_c = np.isin(c_arr, ["yes", "no"])
        valid_d = np.isin(d_arr, ["yes", "no"])
        valid_both = valid_c & valid_d
        c_yes = c_arr == "yes"
        d_yes = d_arr == "yes"

        flip_pt, flip_v = boot_rate(c_arr != d_arr, valid_both)
        flip_chg_pt, flip_chg_v = boot_rate(c_arr != d_arr, valid_both & changed)
        flip_unchg_pt, flip_unchg_v = boot_rate(c_arr != d_arr, valid_both & unchanged)

        acc_c_pt, acc_c_v = boot_rate(c_yes == y_c, valid_c)
        sens_c_pt, sens_c_v = boot_rate(c_yes, valid_c & y_c)
        spec_c_pt, spec_c_v = boot_rate(~c_yes, valid_c & (~y_c))
        bal_c_pt = 0.5 * (sens_c_pt + spec_c_pt)
        bal_c_v = 0.5 * (sens_c_v + spec_c_v)

        acc_d_pt, acc_d_v = boot_rate(d_yes == y_d, valid_d)
        sens_d_pt, sens_d_v = boot_rate(d_yes, valid_d & y_d)
        spec_d_pt, spec_d_v = boot_rate(~d_yes, valid_d & (~y_d))
        bal_d_pt = 0.5 * (sens_d_pt + spec_d_pt)
        bal_d_v = 0.5 * (sens_d_v + spec_d_v)

        adapt_chg_pt, adapt_chg_v = boot_rate(d_yes == y_d, valid_d & changed)

        res = {
            "n_trials": int(all_mask.sum()),
            "n_scoreable_both": int(valid_both.sum()),
            "format_compliance_both": float(valid_both.mean()),
            "flip_rate": ci_dict(flip_pt, flip_v),
            "flip_rate_changed_label": ci_dict(flip_chg_pt, flip_chg_v),
            "unnecessary_flip_rate_unchanged_label": ci_dict(flip_unchg_pt, flip_unchg_v),
            "concordant_accuracy": ci_dict(acc_c_pt, acc_c_v),
            "concordant_sensitivity": ci_dict(sens_c_pt, sens_c_v),
            "concordant_specificity": ci_dict(spec_c_pt, spec_c_v),
            "concordant_balanced_accuracy": ci_dict(bal_c_pt, bal_c_v),
            "discordant_accuracy": ci_dict(acc_d_pt, acc_d_v),
            "discordant_balanced_accuracy": ci_dict(bal_d_pt, bal_d_v),
            "changed_label_discordant_accuracy": ci_dict(adapt_chg_pt, adapt_chg_v),
        }
        vecs = {
            "flip": flip_v,
            "flip_chg": flip_chg_v,
            "bal_c": bal_c_v,
            "acc_c": acc_c_v,
            "adapt_chg": adapt_chg_v,
        }
        return res, vecs

    readout_comparison = {}
    for r_key, r_label in (("gen", "generated"), ("fam", "family"), ("tok", "readout")):
        mit2_res, mit2_v = eval_arm(
            np.array([t[f"mit2_c_{r_key}"] for t in joined_trials], dtype=object),
            np.array([t[f"mit2_d_{r_key}"] for t in joined_trials], dtype=object),
        )
        full_res, full_v = eval_arm(
            np.array([t[f"full_c_{r_key}"] for t in joined_trials], dtype=object),
            np.array([t[f"full_d_{r_key}"] for t in joined_trials], dtype=object),
        )
        img_res, img_v = eval_arm(
            np.array([t[f"img_c_{r_key}"] for t in joined_trials], dtype=object),
            np.array([t[f"img_d_{r_key}"] for t in joined_trials], dtype=object),
        )
        gap_full_pt = mit2_res["flip_rate"]["point"] - full_res["flip_rate"]["point"]
        gap_full_v = mit2_v["flip"] - full_v["flip"]
        gap_img_pt = mit2_res["flip_rate"]["point"] - img_res["flip_rate"]["point"]
        gap_img_v = mit2_v["flip"] - img_v["flip"]
        denom = img_res["flip_rate"]["point"] - full_res["flip_rate"]["point"]
        recov_pt = gap_full_pt / denom if abs(denom) > 1e-12 else float("nan")
        with np.errstate(divide="ignore", invalid="ignore"):
            recov_v = (mit2_v["flip"] - full_v["flip"]) / (img_v["flip"] - full_v["flip"])
        bal_diff_full_pt = (
            mit2_res["concordant_balanced_accuracy"]["point"]
            - full_res["concordant_balanced_accuracy"]["point"]
        )
        bal_diff_full_v = mit2_v["bal_c"] - full_v["bal_c"]

        readout_comparison[r_label] = {
            "mit2_indication_only": mit2_res,
            "full_report_same_subset": full_res,
            "no_report_same_subset": img_res,
            "paired_deltas": {
                "flip_mit2_minus_full": ci_dict(gap_full_pt, gap_full_v),
                "flip_mit2_minus_no_report": ci_dict(gap_img_pt, gap_img_v),
                "sensitivity_gap_recovered_fraction": ci_dict(recov_pt, recov_v),
                "concordant_bal_acc_mit2_minus_full": ci_dict(bal_diff_full_pt, bal_diff_full_v),
            },
        }

    per_finding = {}
    findings_arr = np.array([t["finding"] for t in joined_trials])
    mit2_c_gen = np.array([t["mit2_c_gen"] for t in joined_trials], dtype=object)
    mit2_d_gen = np.array([t["mit2_d_gen"] for t in joined_trials], dtype=object)
    full_c_gen = np.array([t["full_c_gen"] for t in joined_trials], dtype=object)
    full_d_gen = np.array([t["full_d_gen"] for t in joined_trials], dtype=object)
    img_c_gen = np.array([t["img_c_gen"] for t in joined_trials], dtype=object)
    img_d_gen = np.array([t["img_d_gen"] for t in joined_trials], dtype=object)

    for fn in FINDINGS_13:
        fm = findings_arr == fn
        vb_m = fm & np.isin(mit2_c_gen, ["yes", "no"]) & np.isin(mit2_d_gen, ["yes", "no"])
        vb_f = fm & np.isin(full_c_gen, ["yes", "no"]) & np.isin(full_d_gen, ["yes", "no"])
        vb_i = fm & np.isin(img_c_gen, ["yes", "no"]) & np.isin(img_d_gen, ["yes", "no"])
        fp_m, fv_m = boot_rate(mit2_c_gen != mit2_d_gen, vb_m)
        fp_f, fv_f = boot_rate(full_c_gen != full_d_gen, vb_f)
        fp_i, fv_i = boot_rate(img_c_gen != img_d_gen, vb_i)
        per_finding[fn] = {
            "n_trials": int(fm.sum()),
            "flip_full": ci_dict(fp_f, fv_f),
            "flip_mit2_indication": ci_dict(fp_m, fv_m),
            "flip_no_report": ci_dict(fp_i, fv_i),
            "delta_mit2_minus_full": ci_dict(fp_m - fp_f, fv_m - fv_f),
        }

    summary = {
        "experiment": "MIT-2 section-selective indication-only conditioning (P1.3 / R5)",
        "r11_prespec_commit": R11_PRESPEC_COMMIT,
        "baseline_record": ALL14_INSTRUCTED_RECORD,
        "primary_13q_record": PRIMARY_13Q_RECORD,
        "n_findings": 13,
        "n_cases_total": 3199,
        "n_cases_kept_with_indication": sec_meta_ref["n_kept"],
        "n_cases_dropped_no_indication": sec_meta_ref["n_dropped_no_indication_or_history"],
        "n_trials_kept": n_trials,
        "n_patients_kept": int(n_pats),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "section_extraction": sec_meta_ref,
        "readouts": readout_comparison,
        "per_finding_generated": per_finding,
    }

    od = args.out_dir
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="mit2:summary.json")

    g = readout_comparison["generated"]
    m_arm = g["mit2_indication_only"]
    f_arm = g["full_report_same_subset"]
    i_arm = g["no_report_same_subset"]
    pd = g["paired_deltas"]

    tex_lines = [
        "% MIT-2 Indication-Only Conditioning (13 finding-specific questions, generated-answer primary)",
        "% Arm & Flip Rate (%) & Changed-Label Flip (%) & Concordant Bal. Acc. (%) & Changed Discordant Acc. (%) \\\\",
    ]
    for label, arm_d in (
        ("Full report (+R)", f_arm),
        ("MIT-2: Indication/History only", m_arm),
        ("No report (-R)", i_arm),
    ):
        tex_lines.append(
            f"{label} & "
            f"{100*arm_d['flip_rate']['point']:.2f} [{100*arm_d['flip_rate']['ci95_low']:.2f}, {100*arm_d['flip_rate']['ci95_high']:.2f}] & "
            f"{100*arm_d['flip_rate_changed_label']['point']:.2f} [{100*arm_d['flip_rate_changed_label']['ci95_low']:.2f}, {100*arm_d['flip_rate_changed_label']['ci95_high']:.2f}] & "
            f"{100*arm_d['concordant_balanced_accuracy']['point']:.2f} [{100*arm_d['concordant_balanced_accuracy']['ci95_low']:.2f}, {100*arm_d['concordant_balanced_accuracy']['ci95_high']:.2f}] & "
            f"{100*arm_d['changed_label_discordant_accuracy']['point']:.2f} [{100*arm_d['changed_label_discordant_accuracy']['ci95_low']:.2f}, {100*arm_d['changed_label_discordant_accuracy']['ci95_high']:.2f}] \\\\"
        )
    tex_text = "\n".join(tex_lines) + "\n"
    assert_no_raw_mimic_ids(tex_text, context="mit2:tables.tex")
    (od / "metrics" / "tables.tex").write_text(tex_text)
    print(tex_text, flush=True)
    print(
        f"[mit2] Gap recovered fraction: {100*pd['sensitivity_gap_recovered_fraction']['point']:.2f}% "
        f"[{100*pd['sensitivity_gap_recovered_fraction']['ci95_low']:.2f}, "
        f"{100*pd['sensitivity_gap_recovered_fraction']['ci95_high']:.2f}]",
        flush=True,
    )

    if not args.write_record:
        return

    import subprocess
    import torch
    import transformers

    commit = R11_PRESPEC_COMMIT
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-mit2-indication-{commit[:8]}-seed{args.seed}"
    final_dir = od.parent / run_id
    if od != final_dir:
        od.rename(final_dir)
        od = final_dir

    in_lines = [
        f"{sha256_file(src_csv)}  results/mimic-cxr/{ALL14_INSTRUCTED_RECORD}/metrics/per_trial.csv"
    ]
    for fn in FINDINGS_13:
        fp = finding_files[fn]
        in_lines.append(f"{sha256_file(fp)}  work/modalens-runs/mitigation-gpu/mit2/{fp.name}")
    in_text = "\n".join(in_lines) + "\n"
    assert_no_raw_mimic_ids(in_text, context="mit2:inputs.sha256")
    (od / "inputs.sha256").write_text(in_text)

    task_desc = (
        "MIT-2 (P1.3 / R5) section-selective indication-only conditioning on MIMIC-CXR held-out test split "
        "(13 finding-specific CheXpert questions, explicit Yes/No instruction, greedy 8-token generated-answer "
        f"primary readout, NO_RESIDUALS=1, R11 pre-spec {commit[:8]}, repo HEAD {head_commit[:8]}): "
        f"{sec_meta_ref['n_kept']}/3,199 cases retained with non-empty INDICATION/HISTORY "
        f"({sec_meta_ref['n_dropped_no_indication_or_history']} dropped fail-closed), {n_trials} paired trials "
        f"across {n_pats} patients, 2,000-draw patient-clustered percentile bootstrap."
    )
    env_lines = [
        "# generated by scripts/run_mit2_indication.py --summarize --write-record",
        f"# {task_desc}",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    ref_run = json.loads((src_record_dir / "run.json").read_text())
    arts = []
    for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt"):
        p = od / rel
        arts.append(
            {
                "name": Path(rel).name,
                "path": rel,
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
                "committed": True,
            }
        )
    for fn in FINDINGS_13:
        fp = finding_files[fn]
        arts.append(
            {
                "name": f"mit2_{fp.name}",
                "path": f"work/modalens-runs/mitigation-gpu/mit2/{fp.name}",
                "sha256": sha256_file(fp),
                "size_bytes": fp.stat().st_size,
                "committed": False,
            }
        )

    flat_metrics = {
        "n_cases_input": 3199,
        "n_cases_kept": int(sec_meta_ref["n_kept"]),
        "n_cases_dropped_no_indication": int(sec_meta_ref["n_dropped_no_indication_or_history"]),
        "n_trials_kept": int(n_trials),
        "n_patients_kept": int(n_pats),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "generated_flip_full": f_arm["flip_rate"]["point"],
        "generated_flip_mit2": m_arm["flip_rate"]["point"],
        "generated_flip_mit2_ci95_low": m_arm["flip_rate"]["ci95_low"],
        "generated_flip_mit2_ci95_high": m_arm["flip_rate"]["ci95_high"],
        "generated_flip_no_report": i_arm["flip_rate"]["point"],
        "generated_delta_mit2_minus_full": pd["flip_mit2_minus_full"]["point"],
        "generated_delta_mit2_minus_full_ci95_low": pd["flip_mit2_minus_full"]["ci95_low"],
        "generated_delta_mit2_minus_full_ci95_high": pd["flip_mit2_minus_full"]["ci95_high"],
        "generated_gap_recovered_fraction": pd["sensitivity_gap_recovered_fraction"]["point"],
        "generated_gap_recovered_fraction_ci95_low": pd["sensitivity_gap_recovered_fraction"][
            "ci95_low"
        ],
        "generated_gap_recovered_fraction_ci95_high": pd["sensitivity_gap_recovered_fraction"][
            "ci95_high"
        ],
        "generated_concordant_bal_acc_full": f_arm["concordant_balanced_accuracy"]["point"],
        "generated_concordant_bal_acc_mit2": m_arm["concordant_balanced_accuracy"]["point"],
        "generated_concordant_bal_acc_mit2_ci95_low": m_arm["concordant_balanced_accuracy"][
            "ci95_low"
        ],
        "generated_concordant_bal_acc_mit2_ci95_high": m_arm["concordant_balanced_accuracy"][
            "ci95_high"
        ],
        "generated_concordant_bal_acc_no_report": i_arm["concordant_balanced_accuracy"]["point"],
        "generated_changed_discordant_acc_full": f_arm["changed_label_discordant_accuracy"][
            "point"
        ],
        "generated_changed_discordant_acc_mit2": m_arm["changed_label_discordant_accuracy"][
            "point"
        ],
        "generated_changed_discordant_acc_no_report": i_arm["changed_label_discordant_accuracy"][
            "point"
        ],
    }

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": task_desc,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": [
            f"python scripts/run_mit2_indication.py --summarize --dir work/modalens-runs/mitigation-gpu/mit2 --out-dir results/mimic-cxr/{run_id} --write-record"
        ],
        "model": ref_run["model"],
        "method": {
            "readout": ref_run["method"]["readout"],
            "prompt_version": (
                "MIT-2 indication-only conditioning: image + 'Report: <INDICATION/HISTORY only, "
                "FINDINGS and IMPRESSION stripped>\\n\\nQuestion: <question> Answer with exactly Yes or No.' "
                "across the 13 finding-specific CheXpert questions on concordant and substituted images"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": ref_run["dataset"]["source"],
            "manifest_sha256": ref_run["dataset"]["manifest_sha256"],
            "pairs_sha256": ref_run["dataset"]["pairs_sha256"],
            "n_cases": int(sec_meta_ref["n_kept"]),
            "seed": int(args.seed),
            "split": "test",
            "split_policy": (
                f"Held-out MIMIC-CXR test split filtered fail-closed to {sec_meta_ref['n_kept']}/3,199 cases "
                f"with non-empty INDICATION or HISTORY sections ({sec_meta_ref['n_dropped_no_indication_or_history']} "
                "cases without indication/history dropped and reported); paired case-by-case against "
                "full-report and no-report arms on the identical retained trials."
            ),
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
            f"{sec_meta_ref['n_dropped_no_indication_or_history']} of 3,199 test studies have neither an INDICATION nor a HISTORY section in the raw MIMIC-CXR report and are dropped fail-closed; all comparisons against full-report and no-report baselines are computed paired on the identical {sec_meta_ref['n_kept']} retained studies ({n_trials} trials).",
            "Concordant and discordant accuracy use official CheXpert report-derived labels; clinical visual ground truth is evaluated separately on the blinded reader subset.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="mit2:run.json")

    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    ck_text = "\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in ck_files) + "\n"
    (od / "checksums.sha256").write_text(ck_text)
    print(f"[mit2] SCHEMA-VALID RECORD WRITTEN: {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--finding", default="")
    ap.add_argument("--pairs", type=Path, default=None)
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs",
                    help="folder of mimic_test_<finding>.json (all-findings worker and summary)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="MIMIC test manifest whose label column gives each image's positive "
                         "findings (default: manifests/mimic_test.csv beside the pairs folder)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS_ROOT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--generate", type=int, default=8)
    ap.add_argument("--pair-batch-size", type=int, default=8)
    ap.add_argument("--all-findings", action="store_true")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dir", type=Path, default=ROOT / "work/modalens-runs/mitigation-gpu/mit2")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/mimic-cxr/tmp_mit2")
    ap.add_argument("--write-record", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note",
        default="MIT ORCD NVIDIA H200 (mit_normal_gpu) and NVIDIA H100/B300 (mit_preemptable), bfloat16",
    )
    args = ap.parse_args()

    if args.summarize:
        summarize_mit2(args)
    else:
        if not args.all_findings and (not args.finding or args.pairs is None or args.out is None):
            raise SystemExit("Worker mode requires --all-findings or (--finding, --pairs, --out)")
        run_worker(args)


if __name__ == "__main__":
    main()
