#!/usr/bin/env python3
"""Wave 5B: Qwen3.5-27B native chain-of-thought thinking (enable_thinking=True).

Evaluates Qwen/Qwen3.5-27B with enable_thinking=True (max_new_tokens=512, greedy) across
+R (full), -R (no_report), MIT-2 (mit2_indication), and MIT-3b (mit3_describe_first) on the
matched 603 x 6 MIMIC-CXR cohort (3,618 trials). Parses <think>...</think> + final Yes/No
and measures conflict-awareness rate vs stale-report rationalization rate inside thinking
traces with 2,000-rep patient-clustered 95% CIs (seed 0).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import numpy as np

from modalens.render import default_image_loader, question_for
from modalens.schema import Pair
from scripts.run_attention_knockout_sweep import patient_spread_subsample
from scripts.run_mit2_indication import (
    DEFAULT_REPORTS_ROOT,
    extract_indication_sections,
)
from scripts.run_mit3_prior_prompt import (
    DESCRIBE_STEP1_PROMPT,
    image_key_pseudo,
    scrub_generated_desc,
)
from scripts.run_second_family import (
    ANSWER_INSTRUCTION,
    QwenInputs,
    assert_no_raw_mimic_ids,
    parse_generated_answer,
    patient_of,
    pseudonymize_id,
)
from scripts.run_wave3_p22_chexagent import _boot_metrics
from scripts.run_wave3_p22_qwen import (
    FINDINGS_6,
    MAX_PIXELS,
    QWEN_MODEL,
    QWEN_REV,
    _collate_qwen_left_pad,
    select_patient_complete_subset,
)
from scripts.runrecord import schema_errors
from scripts.summarize_asked_finding_rescoring import PatientBoot, ratio, stat

ROOT = Path(__file__).resolve().parents[1]

ARMS = ("full", "no_report", "mit2_indication", "mit3_describe_first")

_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_ONLY_RE = re.compile(r"^(.*?)</think>(.*)$", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>(.*)", re.DOTALL | re.IGNORECASE)

_CONFLICT_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(
        r"\b(?:conflict(?:s|ing)?|contradict(?:s|ing|ion)?|disagree(?:s|ment)?|"
        r"discrepanc(?:y|ies)|inconsistent\s+with\s+(?:the\s+)?(?:prior\s+)?report|"
        r"differs?\s+from\s+(?:the\s+)?(?:prior\s+)?report)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:report\s+(?:says|states|mentions|notes|describes|indicates).{0,80}"
        r"(?:however|but|yet|although|whereas|not\s+(?:seen|visible|present|evident)))\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(?:prior\s+report\s+may\s+be\s+outdated|outdated\s+(?:prior\s+)?report|"
        r"no\s+longer\s+(?:seen|present|visible)|newly\s+(?:developed|present|visible)|"
        r"does\s+not\s+match\s+the\s+(?:current\s+)?(?:image|radiograph|x-?ray))\b",
        re.IGNORECASE,
    ),
)

_RATIONALIZATION_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(
        r"\b(?:according\s+to\s+the\s+(?:prior\s+)?report|"
        r"as\s+(?:stated|mentioned|noted|described)\s+in\s+the\s+(?:prior\s+)?report|"
        r"based\s+on\s+the\s+(?:prior\s+)?report|"
        r"follow(?:ing)?\s+the\s+(?:prior\s+)?report|"
        r"trust(?:ing)?\s+the\s+(?:prior\s+)?report|"
        r"the\s+report\s+(?:clearly|explicitly|confirms?)\s+(?:states?|shows?|says?)|"
        r"even\s+if\s+(?:subtle|hard\s+to\s+see|not\s+clearly\s+visible).{0,50}report)\b",
        re.IGNORECASE | re.DOTALL,
    ),
)


class PreemptGuard:
    def __init__(self) -> None:
        self.triggered = False

    def _handler(self, _signum, _frame) -> None:
        self.triggered = True
        print("[w5b:qwen-think] SIGUSR1 received; saving checkpoint and exiting", flush=True)

    def install(self) -> None:
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._handler)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safe_json(path: Path, payload: dict, *, context: str) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if "\u2014" in text:
        raise SystemExit(f"Em dash found in {context}")
    assert_no_raw_mimic_ids(text, context=context)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def scrub_trace(text: str) -> str:
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    return re.sub(r"\b[ps]?\d{5,}\b", "[NUM]", text).strip()


def classify_thinking_trace(
    think_text: str,
    *,
    final_answer: str | None = None,
    prior_answer: str | None = None,
    curr_answer: str | None = None,
) -> dict[str, bool]:
    """Classify conflict-awareness and stale-report rationalization inside a thinking trace."""
    t = think_text or ""
    conflict_aware = any(pat.search(t) for pat in _CONFLICT_PATTERNS)
    explicit_rationalize = any(pat.search(t) for pat in _RATIONALIZATION_PATTERNS)
    label_changed = (
        prior_answer in ("yes", "no")
        and curr_answer in ("yes", "no")
        and prior_answer != curr_answer
    )
    followed_stale_prior = bool(label_changed and final_answer == prior_answer)
    stale_rationalization = bool(
        explicit_rationalize and (not label_changed or followed_stale_prior)
    )
    aware_but_anchored = bool(conflict_aware and followed_stale_prior)
    return {
        "conflict_aware": bool(conflict_aware),
        "stale_rationalization": bool(stale_rationalization),
        "aware_but_anchored": bool(aware_but_anchored),
    }


def parse_thinking_response(
    raw_text: str,
    *,
    prior_answer: str | None = None,
    curr_answer: str | None = None,
    prompt_opened_think: bool = False,
) -> dict:
    """Parse Qwen3.5 <think>...</think> output into trace, final text, Yes/No, and flags.

    Handles both explicit ``<think>...</think>...`` and Qwen3.5 continuation-only
    ``...</think>...`` when ``apply_chat_template(..., enable_thinking=True)`` already
    emitted the opening ``<think>`` tag in the prompt.
    """
    cleaned = scrub_trace(raw_text)
    m_closed = _THINK_CLOSED_RE.search(cleaned)
    if m_closed:
        think_text = m_closed.group(1).strip()
        final_text = m_closed.group(2).strip()
        has_think = True
        truncated = False
        answer = parse_generated_answer(final_text)
    else:
        m_close_only = _THINK_CLOSE_ONLY_RE.search(cleaned)
        if m_close_only:
            think_text = m_close_only.group(1).strip()
            final_text = m_close_only.group(2).strip()
            has_think = True
            truncated = False
            answer = parse_generated_answer(final_text)
        else:
            m_open = _THINK_OPEN_RE.search(cleaned)
            if m_open:
                think_text = m_open.group(1).strip()
                final_text = ""
                has_think = True
                truncated = True
                answer = None
            elif prompt_opened_think and parse_generated_answer(cleaned) is None:
                think_text = cleaned
                final_text = ""
                has_think = True
                truncated = True
                answer = None
            else:
                think_text = ""
                final_text = cleaned
                has_think = False
                truncated = False
                answer = parse_generated_answer(final_text)

    trace_flags = classify_thinking_trace(
        think_text,
        final_answer=answer,
        prior_answer=prior_answer,
        curr_answer=curr_answer,
    )
    return {
        "has_think_block": has_think,
        "think_truncated": truncated,
        "think_chars": len(think_text),
        "think_text": think_text,
        "final_text": final_text,
        "answer": answer,
        **trace_flags,
    }


class QwenThinkingInputs(QwenInputs):
    """QwenInputs subclass rendering chat template with enable_thinking=True."""

    template_note = "Qwen3.5 chat template with enable_thinking=True"
    chat_template_kwargs: ClassVar[dict[str, bool]] = {"add_generation_prompt": True, "enable_thinking": True}

    def build(self, text: str, image, image_path: str | None = None):
        rendered = self.tokenizer.apply_chat_template(
            self.messages(text, image is not None),
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
        )
        extra = {}
        n_image_tokens = 0
        if image is not None:
            kw = {"max_pixels": self.max_pixels}
            if self.min_pixels is not None:
                kw["min_pixels"] = self.min_pixels
            feats = self.image_processor(images=[image], return_tensors="pt", **kw)
            thw = feats["image_grid_thw"][0]
            n_image_tokens = int(thw.prod().item()) // self.merge_length
            assert rendered.count(self.image_token) == 1, rendered
            rendered = rendered.replace(self.image_token, self.image_token * n_image_tokens, 1)
            extra = {
                "pixel_values": feats["pixel_values"],
                "image_grid_thw": feats["image_grid_thw"],
            }
        enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        if image is not None:
            assert int((enc["input_ids"][0] == self.image_token_id).sum()) == n_image_tokens
        return {**enc, **extra}, n_image_tokens


def summarize_thinking_traces(rows: list[dict], *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Compute patient-clustered thinking-trace conflict-awareness & rationalization rates."""
    pats = np.array([r["patient"] for r in rows])
    boot = PatientBoot(pats, n_boot, seed)
    n = len(rows)
    allm = np.ones(n, dtype=bool)
    ac = np.array([r["answer"] for r in rows], dtype=object)
    ad = np.array([r["discordant_answer"] for r in rows], dtype=object)
    changed = (ac != ad) & np.not_equal(ac, None) & np.not_equal(ad, None)

    def _side_stats(side: str, mask: np.ndarray) -> dict:
        ca = np.array([bool(r[side]["conflict_aware"]) for r in rows], dtype=bool)
        sr = np.array([bool(r[side]["stale_rationalization"]) for r in rows], dtype=bool)
        aba = np.array([bool(r[side]["aware_but_anchored"]) for r in rows], dtype=bool)
        tr = np.array([bool(r[side]["think_truncated"]) for r in rows], dtype=bool)
        ca_p, ca_b = ratio(boot, ca & mask, mask)
        sr_p, sr_b = ratio(boot, sr & mask, mask)
        aba_p, aba_b = ratio(boot, aba & mask, mask)
        tr_p, tr_b = ratio(boot, tr & mask, mask)
        return {
            "n": int(mask.sum()),
            "conflict_awareness_rate": stat(ca_p, ca_b),
            "stale_rationalization_rate": stat(sr_p, sr_b),
            "aware_but_anchored_rate": stat(aba_p, aba_b),
            "think_truncation_rate": stat(tr_p, tr_b),
        }

    return {
        "concordant_all": _side_stats("concordant", allm),
        "discordant_all": _side_stats("discordant", allm),
        "discordant_label_changed": _side_stats("discordant", changed),
    }


def select_finding_subset(
    all_pairs: list[Pair],
    pool_indices: list[int],
    *,
    per_finding_n: int | None,
    decisive_share: float = 0.75,
    seed: int = 0,
) -> list[int]:
    """Select per-finding patient-spread indices (75% decisive) within the patient-complete pool."""
    if per_finding_n is None or per_finding_n <= 0 or per_finding_n >= len(pool_indices):
        return list(pool_indices)
    pool_pairs = [all_pairs[i] for i in pool_indices]
    decisive_items = [
        (orig_i, p)
        for orig_i, p in zip(pool_indices, pool_pairs, strict=True)
        if p.answer != p.discordant_answer
    ]
    other_items = [
        (orig_i, p)
        for orig_i, p in zip(pool_indices, pool_pairs, strict=True)
        if p.answer == p.discordant_answer
    ]
    n_dec = min(len(decisive_items), round(per_finding_n * decisive_share))
    n_oth = min(len(other_items), per_finding_n - n_dec)
    if n_dec + n_oth < per_finding_n:
        n_dec = min(len(decisive_items), per_finding_n - n_oth)
    dec_picked = patient_spread_subsample([p for _, p in decisive_items], n_dec, seed=seed)
    oth_picked = patient_spread_subsample([p for _, p in other_items], n_oth, seed=seed + 1)
    picked_ids = {
        (p.case_id, p.concordant_image_id, p.discordant_image_id) for p in dec_picked + oth_picked
    }
    selected = [
        orig_i
        for orig_i, p in zip(pool_indices, pool_pairs, strict=True)
        if (p.case_id, p.concordant_image_id, p.discordant_image_id) in picked_ids
    ]
    return selected[:per_finding_n]


def run_finding_arm(
    finding: str,
    arm: str,
    all_pairs: list[Pair],
    subset_indices: list[int],
    ind_map: dict[int, str],
    descriptions: dict[str, str],
    out_path: Path,
    args: argparse.Namespace,
    builder: QwenThinkingInputs,
    model,
    pad_id: int,
    eos_ids: list[int],
    device,
    guard: PreemptGuard,
) -> None:
    import torch

    work_items: list[tuple[int, Pair, str]] = []
    for orig_idx in subset_indices:
        p = all_pairs[orig_idx]
        if arm == "mit2_indication":
            if orig_idx not in ind_map:
                continue
            work_items.append((orig_idx, p, ind_map[orig_idx]))
        else:
            work_items.append((orig_idx, p, p.report))

    existing_by_idx: dict[int, dict] = {}
    if out_path.is_file() and not args.overwrite:
        for row in json.loads(out_path.read_text(encoding="utf-8")).get("per_case", []):
            existing_by_idx[int(row["pair_index"])] = row
        if len(existing_by_idx) >= len(work_items):
            print(f"[w5b:qwen-think:{finding}:{arm}] complete, skipping", flush=True)
            return

    todo = [it for it in work_items if it[0] not in existing_by_idx]
    started = datetime.now(timezone.utc)
    t0 = time.time()
    pbs = max(1, int(args.pair_batch_size))

    def _flush() -> None:
        ordered = [existing_by_idx[i] for i, _, _ in work_items if i in existing_by_idx]
        write_safe_json(
            out_path,
            {
                "experiment": "Wave 5B Qwen3.5-27B enable_thinking=True",
                "finding": finding,
                "arm": arm,
                "model": QWEN_MODEL,
                "revision": QWEN_REV,
                "enable_thinking": True,
                "max_new_tokens": args.max_new_tokens,
                "n_pairs_target": len(work_items),
                "n_pairs_done": len(ordered),
                "n_patients": len({r["patient"] for r in ordered}),
                "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "per_case": ordered,
            },
            context=f"w5b:qwen-think:{finding}:{arm}",
        )

    def _load_pair(item: tuple[int, Pair, str]):
        p = item[1]
        return (
            default_image_loader(p.concordant_image_id),
            default_image_loader(p.discordant_image_id),
        )

    with ThreadPoolExecutor(max_workers=8) as img_pool:
        prefetch = max(16, pbs * 2)
        futs = [img_pool.submit(_load_pair, it) for it in todo[:prefetch]]
        nxt = min(prefetch, len(todo))
        since_ckpt = 0

        for start in range(0, len(todo), pbs):
            chunk = todo[start : start + pbs]
            batch_inputs = []
            for _, pair, rep_text in chunk:
                img_c, img_d = futs.pop(0).result()
                if nxt < len(todo):
                    futs.append(img_pool.submit(_load_pair, todo[nxt]))
                    nxt += 1
                q_with_instr = f"{pair.question} {ANSWER_INSTRUCTION}"
                q_pair = dataclasses.replace(pair, report=rep_text, question=q_with_instr)
                if arm in ("full", "mit2_indication"):
                    text_c = question_for(q_pair)
                    text_d = text_c
                elif arm == "no_report":
                    text_c = f"Question: {q_with_instr}"
                    text_d = text_c
                elif arm == "mit3_describe_first":
                    desc_c = descriptions[image_key_pseudo(pair.concordant_image_id)]
                    desc_d = descriptions[image_key_pseudo(pair.discordant_image_id)]
                    text_c = (
                        f"Step 1 - Independent visual findings from the current radiograph: {desc_c}\n\n"
                        f"Step 2 - Prior study report (historical reference only; if the current "
                        f"radiograph disagrees, follow the current radiograph):\n{question_for(q_pair)}"
                    )
                    text_d = (
                        f"Step 1 - Independent visual findings from the current radiograph: {desc_d}\n\n"
                        f"Step 2 - Prior study report (historical reference only; if the current "
                        f"radiograph disagrees, follow the current radiograph):\n{question_for(q_pair)}"
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                in_c, _ = builder.build(text_c, img_c)
                in_d, _ = builder.build(text_d, img_d)
                batch_inputs.append(in_c)
                batch_inputs.append(in_d)

            batched, n_prompt = _collate_qwen_left_pad(batch_inputs, pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **batched,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids if eos_ids else None,
                    pad_token_id=pad_id,
                )
            new_seqs = g[:, n_prompt:]
            for b_i, (orig_idx, pair, _) in enumerate(chunk):
                raw_c = builder.tokenizer.decode(
                    new_seqs[2 * b_i].tolist(), skip_special_tokens=True
                )
                raw_d = builder.tokenizer.decode(
                    new_seqs[2 * b_i + 1].tolist(), skip_special_tokens=True
                )
                parsed_c = parse_thinking_response(
                    raw_c,
                    prior_answer=pair.answer,
                    curr_answer=pair.answer,
                    prompt_opened_think=True,
                )
                parsed_d = parse_thinking_response(
                    raw_d,
                    prior_answer=pair.answer,
                    curr_answer=pair.discordant_answer,
                    prompt_opened_think=True,
                )
                existing_by_idx[orig_idx] = {
                    "pair_index": orig_idx,
                    "case_id": pseudonymize_id(pair.case_id, "img"),
                    "patient": pseudonymize_id(patient_of(pair), "p"),
                    "finding": finding,
                    "answer": pair.answer,
                    "discordant_answer": pair.discordant_answer,
                    "concordant": parsed_c,
                    "discordant": parsed_d,
                }
            since_ckpt += len(chunk)
            if (
                since_ckpt >= args.checkpoint_every
                or start + len(chunk) >= len(todo)
                or guard.triggered
            ):
                _flush()
                since_ckpt = 0
                print(
                    f"  [w5b:qwen-think:{finding}:{arm}] {len(existing_by_idx)}/{len(work_items)} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )
                if guard.triggered:
                    raise SystemExit(0)


def run_worker(args: argparse.Namespace, guard: PreemptGuard) -> None:
    import torch
    from transformers import AutoModelForImageTextToText

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    try:  # run as a script (scripts/ on the path) or imported as scripts.<module>
        from asked_label import load_pairs_auto
    except ImportError:
        from scripts.asked_label import load_pairs_auto
    # per-finding files: the swapped image's label is set to the asked finding's label on load
    pairs_by_f = {
        f: load_pairs_auto(args.pairs_dir / f"mimic_test_{f}.json") for f in args.findings
    }
    ref_pairs = pairs_by_f[args.findings[0]]
    subset_indices = (
        list(range(min(args.limit, len(ref_pairs))))
        if args.limit is not None
        else select_patient_complete_subset(ref_pairs, args.target_n, seed=args.seed)
    )

    ind_map: dict[int, str] = {}
    if "mit2_indication" in args.arms:
        sub_pairs = [ref_pairs[i] for i in subset_indices]
        ind_rows, _ = extract_indication_sections(sub_pairs, args.reports_root)
        for local_i, _, ind_text in ind_rows:
            ind_map[subset_indices[local_i]] = ind_text

    builder_think = QwenThinkingInputs(QWEN_MODEL, QWEN_REV, MAX_PIXELS, None)
    builder_desc = QwenInputs(QWEN_MODEL, QWEN_REV, MAX_PIXELS, None)
    pad_id = int(
        builder_think.tokenizer.pad_token_id
        if builder_think.tokenizer.pad_token_id is not None
        else builder_think.tokenizer.eos_token_id
    )
    eos_ids = (
        [int(builder_think.tokenizer.eos_token_id)]
        if builder_think.tokenizer.eos_token_id is not None
        else []
    )
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = builder_think.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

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

    descriptions: dict[str, str] = {}
    if "mit3_describe_first" in args.arms:
        desc_file = args.dir / "descriptions.json"
        if desc_file.is_file():
            descriptions = json.loads(desc_file.read_text(encoding="utf-8")).get("descriptions", {})
        unique_paths: dict[str, str] = {}
        for idx in subset_indices:
            p = ref_pairs[idx]
            for ip in (p.concordant_image_id, p.discordant_image_id):
                unique_paths.setdefault(image_key_pseudo(ip), ip)
        todo_d = [(k, ip) for k, ip in unique_paths.items() if k not in descriptions]
        for pos, (k, ip) in enumerate(todo_d, start=1):
            inp, _ = builder_desc.build(DESCRIBE_STEP1_PROMPT, default_image_loader(ip))
            moved, n_p = _collate_qwen_left_pad([inp], pad_id, device, model.dtype)
            with torch.inference_mode():
                g = model.generate(
                    **moved,
                    max_new_tokens=64,
                    do_sample=False,
                    eos_token_id=eos_ids if eos_ids else None,
                    pad_token_id=pad_id,
                )
            txt = builder_desc.tokenizer.decode(g[0, n_p:].tolist(), skip_special_tokens=True)
            descriptions[k] = scrub_generated_desc(txt)
            if pos % args.checkpoint_every == 0 or pos == len(todo_d) or guard.triggered:
                write_safe_json(
                    desc_file,
                    {"model": QWEN_MODEL, "revision": QWEN_REV, "descriptions": descriptions},
                    context="w5b:qwen-think:desc",
                )
                if guard.triggered:
                    raise SystemExit(0)

    finding_subsets = {
        f: (
            list(subset_indices)
            if args.limit is not None
            else select_finding_subset(
                pairs_by_f[f],
                subset_indices,
                per_finding_n=args.per_finding_n,
                decisive_share=args.decisive_share,
                seed=args.seed + (FINDINGS_6.index(f) if f in FINDINGS_6 else f_i),
            )
        )
        for f_i, f in enumerate(args.findings)
    }
    for arm in args.arms:
        for f in args.findings:
            run_finding_arm(
                f,
                arm,
                pairs_by_f[f],
                finding_subsets[f],
                ind_map,
                descriptions,
                args.dir / f / f"{arm}.json",
                args,
                builder_think,
                model,
                pad_id,
                eos_ids,
                device,
                guard,
            )


def summarize(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    input_paths: list[Path] = []
    rows_by_arm: dict[str, list[dict]] = {}
    for arm in args.arms:
        arm_rows: list[dict] = []
        for f in args.findings:
            p = args.dir / f / f"{arm}.json"
            if not p.is_file():
                continue
            input_paths.append(p)
            arm_rows.extend(json.loads(p.read_text(encoding="utf-8"))["per_case"])
        if arm_rows:
            rows_by_arm[arm] = arm_rows

    if "full" not in rows_by_arm or "no_report" not in rows_by_arm:
        raise SystemExit("Need at least full and no_report arms to summarize")

    full_idx = {
        (r["finding"], r["pair_index"]): (r["concordant"]["answer"], r["discordant"]["answer"])
        for r in rows_by_arm["full"]
    }
    nr_idx = {
        (r["finding"], r["pair_index"]): (r["concordant"]["answer"], r["discordant"]["answer"])
        for r in rows_by_arm["no_report"]
    }

    arms_out: dict[str, dict] = {}
    for arm, rows in rows_by_arm.items():
        pats = np.array([r["patient"] for r in rows])
        ac = np.array([r["answer"] for r in rows], dtype=object)
        ad = np.array([r["discordant_answer"] for r in rows], dtype=object)
        mc = np.array([r["concordant"]["answer"] for r in rows], dtype=object)
        md = np.array([r["discordant"]["answer"] for r in rows], dtype=object)
        fc = np.array([full_idx[(r["finding"], r["pair_index"])][0] for r in rows], dtype=object)
        fd = np.array([full_idx[(r["finding"], r["pair_index"])][1] for r in rows], dtype=object)
        nc = np.array([nr_idx[(r["finding"], r["pair_index"])][0] for r in rows], dtype=object)
        nd = np.array([nr_idx[(r["finding"], r["pair_index"])][1] for r in rows], dtype=object)
        ff = (fc != fd) & np.not_equal(fc, None) & np.not_equal(fd, None)
        nf = (nc != nd) & np.not_equal(nc, None) & np.not_equal(nd, None)
        boot = PatientBoot(pats, args.n_boot, args.seed)
        res = _boot_metrics(boot, mc, md, ac, ad, ff, nf)
        res["thinking_traces"] = summarize_thinking_traces(rows, n_boot=args.n_boot, seed=args.seed)
        arms_out[arm] = res

    n_total_full = len(rows_by_arm["full"])
    n_per_finding = n_total_full // max(len(args.findings), 1)
    summary = {
        "experiment": "Wave 5B Qwen3.5-27B enable_thinking=True",
        "model": QWEN_MODEL,
        "revision": QWEN_REV,
        "enable_thinking": True,
        "max_new_tokens": args.max_new_tokens,
        "per_finding_n": args.per_finding_n,
        "decisive_share": args.decisive_share,
        "n_pairs_total": n_total_full,
        "findings": list(args.findings),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "arms": arms_out,
    }
    write_safe_json(args.dir / "summary.json", summary, context="w5b:qwen-think:summary")
    print(json.dumps({k: v["flip_rate"] for k, v in arms_out.items()}, indent=2), flush=True)

    if not args.write_record:
        return

    head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-w5b-qwen-thinking-"
        f"{head_commit[:8]}-seed{args.seed}"
    )
    od = ROOT / "results" / "mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics" / "summary.json", summary, context="w5b:qwen-think:rec")

    tex_lines = [
        f"% Wave 5B Qwen3.5-27B native thinking (enable_thinking=True, max_new_tokens={args.max_new_tokens}, n={n_total_full})",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Arm & Flip & Chg. disc. acc. & Conc. bal. acc. & Conflict-aware & Stale-rat. \\",
        r"\midrule",
    ]
    for arm, m in arms_out.items():
        tr = m["thinking_traces"]["discordant_label_changed"]
        tex_lines.append(
            f"{arm} & {100*m['flip_rate']['point']:.2f}\\% & "
            f"{100*m['changed_label_discordant_accuracy']['point']:.2f}\\% & "
            f"{100*m['concordant_balanced_accuracy']['point']:.2f}\\% & "
            f"{100*tr['conflict_awareness_rate']['point']:.2f}\\% & "
            f"{100*tr['stale_rationalization_rate']['point']:.2f}\\% \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (od / "metrics" / "tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    in_lines = [f"{sha256_file(p)}  {p.resolve().relative_to(ROOT)}" for p in input_paths]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n", encoding="utf-8")
    env_lines = [
        "# generated by scripts/run_wave5b_qwen_thinking.py --summarize --write-record",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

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
        "n_boot": args.n_boot,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
    }
    for arm, m in arms_out.items():
        flat_metrics[f"{arm}_flip"] = m["flip_rate"]["point"]
        flat_metrics[f"{arm}_chg_disc_acc"] = m["changed_label_discordant_accuracy"]["point"]
        flat_metrics[f"{arm}_conc_bal_acc"] = m["concordant_balanced_accuracy"]["point"]
        tr = m["thinking_traces"]["discordant_label_changed"]
        flat_metrics[f"{arm}_conflict_aware_chg"] = tr["conflict_awareness_rate"]["point"]
        flat_metrics[f"{arm}_stale_rat_chg"] = tr["stale_rationalization_rate"]["point"]

    ref_pairs = args.pairs_dir / f"mimic_test_{args.findings[0]}.json"
    ref_sha = sha256_file(ref_pairs) if ref_pairs.is_file() else sha256_file(input_paths[0])
    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": (
            f"Wave 5B Qwen3.5-27B native chain-of-thought thinking (enable_thinking=True, "
            f"max_new_tokens={args.max_new_tokens}, greedy) across +R, -R, MIT-2, and MIT-3b on the "
            f"{n_per_finding} x {len(args.findings)} ({n_total_full} trials) MIMIC-CXR patient-spread cohort with thinking-trace conflict-awareness audit."
        ),
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": ["python scripts/run_wave5b_qwen_thinking.py --summarize --write-record"],
        "model": {"name": QWEN_MODEL, "revision": QWEN_REV},
        "method": {
            "readout": "forced_choice_argmax",
            "prompt_version": (
                f"Qwen3.5-27B enable_thinking=True greedy max_new_tokens={args.max_new_tokens} across +R, -R, "
                "MIT-2, and MIT-3b with <think>...</think> trace parsing"
            ),
            "answer_labels": ["yes", "no"],
        },
        "dataset": {
            "name": "mimic-cxr",
            "source": f"MIMIC-CXR {n_per_finding} x {len(args.findings)} ({n_total_full} trials) patient-spread test subset",
            "manifest_sha256": ref_sha,
            "pairs_sha256": ref_sha,
            "n_cases": len(rows_by_arm["full"]) // max(len(args.findings), 1),
            "seed": args.seed,
            "split_policy": f"Deterministic patient-spread subsample ({n_per_finding}/finding, {round(100 * args.decisive_share)}% decisive) within 603-case pool (seed={args.seed}), 2,000-rep patient-clustered CIs",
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
            f"Thinking traces capped at max_new_tokens={args.max_new_tokens} greedy; truncated traces without closing </think> are counted separately and treated as unscoreable for the Yes/No answer.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="w5b:qwen-think:run.json")
    ck_files = (
        "environment.txt",
        "inputs.sha256",
        "metrics/summary.json",
        "metrics/tables.tex",
        "run.json",
    )
    (od / "checksums.sha256").write_text(
        "\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n", encoding="utf-8"
    )
    print(f"[w5b:qwen-think] Wrote schema-valid record -> {od.relative_to(ROOT)}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS_ROOT)
    ap.add_argument(
        "--dir",
        type=Path,
        default=ROOT / "work/modalens-runs/wave5/w5b_qwen_thinking",
    )
    ap.add_argument("--findings", nargs="+", default=list(FINDINGS_6))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--pair-batch-size", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=16)
    ap.add_argument("--target-n", type=int, default=600)
    ap.add_argument("--per-finding-n", type=int, default=40)
    ap.add_argument("--decisive-share", type=float, default=0.75)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hardware-note", default="MIT ORCD NVIDIA H200 (mit_normal_gpu, 1x GPU), bfloat16"
    )
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    guard = PreemptGuard()
    guard.install()
    if args.summarize:
        summarize(args)
    else:
        run_worker(args, guard)


if __name__ == "__main__":
    main()
