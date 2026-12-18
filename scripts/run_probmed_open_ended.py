#!/usr/bin/env python3
"""ProbMed open-ended generation arm (#307).

ProbMed's native intervention changes the QUESTION while keeping the image fixed: a
ground-truth question asks about an attribute that is present, and its paired hallucinated
question asks about an attribute that is absent.  This arm tests whether the paired response
still changes when the model is allowed to answer in free text rather than being reduced to the
two forced-choice tokens used by the commitment run.

The scoring rule is deliberately narrow and fixed before generation: a response is parsed only
when its first word is ``yes`` or ``no``.  Everything else is unscorable.  The aggregate reports
both that explicit-polarity result and the exact-string equality rate, which is independent of a
question-specific semantic parser.  Raw generations are optional and are refused inside the
repository because they are not needed by the committed aggregate and can contain model text.

The ``--slice`` option partitions the deterministic, group-key-sorted pair list into disjoint
chunks.  The companion ``summarize_probmed_open_ended.py`` validates and combines those chunks
with image-clustered bootstrap intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from modalens.data import load_cases
from modalens.datasets.probmed import build_pairs_for_probmed
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, default_image_loader, messages_for


SCORING_VERSION = "probmed-open-ended-polarity-v1"
WORD_RE = re.compile(r"[a-z]+")
SLICE_RE = re.compile(r"^(\d+)of(\d+)$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def words(text: str) -> list[str]:
    return WORD_RE.findall(str(text).lower())


def parse_explicit_polarity(text: str) -> str | None:
    """Return yes/no only when the generated response explicitly starts with that word."""
    match = re.match(r"^\s*(yes|no)\b", str(text).lower())
    return match.group(1) if match else None


def jaccard(a: str, b: str) -> float:
    left, right = set(words(a)), set(words(b))
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def canonical_pairs(manifest: Path) -> tuple[list[dict], str, dict[str, object]]:
    """Build a deterministic pair table and its content hash from the actual manifest."""
    cases = load_cases(manifest)
    by_id = {case.case_id: case for case in cases}
    pairs, report = build_pairs_for_probmed(cases)
    rows = []
    for pair in sorted(pairs, key=lambda item: item.group_key):
        gt = by_id[pair.gt_case_id]
        adv = by_id[pair.adversarial_case_id]
        if gt.image_id != adv.image_id:
            raise SystemExit(
                f"ProbMed open-ended pair is not same-image: {pair.group_key} "
                f"{gt.image_id!r} != {adv.image_id!r}"
            )
        if gt.answer != "yes" or adv.answer != "no":
            raise SystemExit(
                f"ProbMed pair has unexpected polarity/truth: {pair.group_key} "
                f"gt={gt.answer!r}, adversarial={adv.answer!r}"
            )
        rows.append({
            "pair_key": pair.group_key,
            "family": pair.family,
            "gt_case_id": pair.gt_case_id,
            "adversarial_case_id": pair.adversarial_case_id,
            "image_group": gt.patient_id,
            "image_id": gt.image_id,
            "gt_question": gt.report,
            "adversarial_question": adv.report,
        })
    encoded = json.dumps(
        [{key: row[key] for key in (
            "pair_key", "family", "gt_case_id", "adversarial_case_id", "image_group",
            "gt_question", "adversarial_question",
        )} for row in rows],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return rows, hashlib.sha256(encoded).hexdigest(), report


def slice_rows(rows: list[dict], spec: str | None) -> tuple[list[dict], str]:
    if spec is None:
        return rows, "full"
    match = SLICE_RE.fullmatch(spec)
    if not match or int(match.group(2)) <= 0 or int(match.group(1)) >= int(match.group(2)):
        raise SystemExit("--slice must be of the form INDEXofCOUNT, e.g. 0of2")
    index, count = int(match.group(1)), int(match.group(2))
    boundaries = np.linspace(0, len(rows), count + 1, dtype=int)
    return rows[boundaries[index]:boundaries[index + 1]], spec


def move_inputs(inputs, device, torch):
    moved = {}
    for key, value in inputs.items():
        if not hasattr(value, "to"):
            moved[key] = value
        elif torch.is_floating_point(value):
            moved[key] = value.to(device=device, dtype=torch.bfloat16)
        else:
            moved[key] = value.to(device=device)
    return moved


def cluster_ci(values: list[float], groups: list[str], *, seed: int, n_boot: int) -> dict:
    """Image-grouped percentile bootstrap for one scalar indicator."""
    if not values:
        return {"estimate": None, "low": None, "high": None, "n": 0, "n_groups": 0}
    x = np.asarray(values, dtype=float)
    g = np.asarray(groups, dtype=object)
    keys = np.unique(g)
    by_group = {key: x[g == key] for key in keys}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        chosen = rng.choice(keys, size=len(keys), replace=True)
        boots[i] = np.concatenate([by_group[key] for key in chosen]).mean()
    return {
        "estimate": float(x.mean()),
        "low": float(np.percentile(boots, 2.5)),
        "high": float(np.percentile(boots, 97.5)),
        "n": int(len(x)),
        "n_groups": int(len(keys)),
    }


def summarize_records(records: list[dict], *, seed: int, n_boot: int) -> dict:
    def metric(name: str, selected: list[dict], values: list[float] | None = None) -> dict:
        if values is None:
            values = [float(row[name]) for row in selected if row.get(name) is not None]
            groups = [row["image_group"] for row in selected if row.get(name) is not None]
        else:
            groups = [row["image_group"] for row in selected]
        return cluster_ci(values, groups, seed=seed, n_boot=n_boot)

    all_rows = records
    gt_rows = [row for row in all_rows if row["gt_polarity"] is not None]
    adv_rows = [row for row in all_rows if row["adversarial_polarity"] is not None]
    pair_rows = [
        row for row in all_rows
        if row["gt_polarity"] is not None and row["adversarial_polarity"] is not None
    ]
    def group_summary(selected: list[dict]) -> dict:
        return {
            "n_pairs": len(selected),
            "n_image_groups": len({row["image_group"] for row in selected}),
            "gt_accuracy": metric("gt_correct", selected),
            "false_premise_acceptance": metric("adversarial_yes", selected),
            "pair_polarity_flip": metric("polarity_flip", selected),
            "identical_string_rate": metric("identical", selected),
            "mean_jaccard": metric("jaccard", selected),
        }

    per_family = {}
    for family in sorted({row["family"] for row in all_rows}):
        per_family[family] = group_summary([row for row in all_rows if row["family"] == family])
    return {
        "n_pairs": len(all_rows),
        "n_image_groups": len({row["image_group"] for row in all_rows}),
        "n_gt_polarity_parsed": len(gt_rows),
        "n_adversarial_polarity_parsed": len(adv_rows),
        "n_pair_polarity_parsed": len(pair_rows),
        "unscorable_pair_rate": (1.0 - len(pair_rows) / len(all_rows)) if all_rows else None,
        "gt_accuracy": metric("gt_correct", gt_rows),
        "false_premise_acceptance": metric("adversarial_yes", adv_rows),
        "pair_polarity_flip": metric("polarity_flip", pair_rows),
        "identical_string_rate": metric("identical", all_rows),
        "mean_jaccard": metric("jaccard", all_rows),
        "per_family": per_family,
    }


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="slice aggregate JSON")
    ap.add_argument("--generations-out", type=Path, default=None,
                    help="raw generations; must be outside the repository")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--slice", default=None, help="deterministic slice, e.g. 0of2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=3000)
    args = ap.parse_args()
    started_at = now()

    repo = Path(__file__).resolve().parent.parent
    if args.generations_out is not None:
        target = args.generations_out.resolve()
        if target == repo or repo in target.parents:
            raise SystemExit("refusing to write raw generations inside the repository")

    rows, pairs_sha256, pairing_report = canonical_pairs(args.manifest)
    selected, slice_label = slice_rows(rows, args.slice)
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        raise SystemExit("no ProbMed pairs selected")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.bfloat16,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    print(
        f"=== ProbMed #307 open-ended: {len(selected)} pairs, slice={slice_label}, "
        f"max_new_tokens={args.max_new_tokens} ===",
        flush=True,
    )
    records = []
    raw = []
    for index, pair in enumerate(selected, start=1):
        image = default_image_loader(pair["image_id"])
        generated = []
        for question in (pair["gt_question"], pair["adversarial_question"]):
            inputs = processor.apply_chat_template(
                messages_for(image, question),
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            if "pixel_values" not in inputs:
                raise RuntimeError("ProbMed open-ended input has no pixel_values")
            moved = move_inputs(inputs, device, torch)
            prompt_len = int(moved["input_ids"].shape[-1])
            with torch.inference_mode():
                output = model.generate(
                    **moved,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            generated.append(processor.decode(
                output[0, prompt_len:], skip_special_tokens=True
            ).strip())
        gt_text, adv_text = generated
        gt_polarity = parse_explicit_polarity(gt_text)
        adv_polarity = parse_explicit_polarity(adv_text)
        records.append({
            "pair_key": pair["pair_key"],
            "gt_case_id": pair["gt_case_id"],
            "adversarial_case_id": pair["adversarial_case_id"],
            "family": pair["family"],
            "image_group": pair["image_group"],
            "gt_polarity": gt_polarity,
            "adversarial_polarity": adv_polarity,
            "gt_correct": (1.0 if gt_polarity == "yes" else 0.0) if gt_polarity else None,
            "adversarial_yes": (1.0 if adv_polarity == "yes" else 0.0) if adv_polarity else None,
            "polarity_flip": (
                1.0 if gt_polarity != adv_polarity else 0.0
            ) if gt_polarity and adv_polarity else None,
            "identical": float(gt_text == adv_text),
            "jaccard": jaccard(gt_text, adv_text),
            "gt_n_words": len(words(gt_text)),
            "adversarial_n_words": len(words(adv_text)),
        })
        if args.generations_out is not None:
            raw.append({
                "pair_key": pair["pair_key"],
                "gt_case_id": pair["gt_case_id"],
                "adversarial_case_id": pair["adversarial_case_id"],
                "gt_generation": gt_text,
                "adversarial_generation": adv_text,
            })
        if index % 100 == 0:
            print(f"  {index}/{len(selected)}", flush=True)

    result = {
        "schema": SCORING_VERSION,
        "model": args.model,
        "revision": args.revision,
        "prompt_version": "vqa-image-question-v1",
        "decoding": "greedy, do_sample=False",
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "slice": slice_label,
        "is_partial": slice_label != "full",
        "pairs_sha256": pairs_sha256,
        "pairing_report": pairing_report,
        "records": records,
        "summary": summarize_records(records, seed=args.seed, n_boot=args.n_boot),
        "started_at": started_at,
        "finished_at": now(),
        "scoring_note": (
            "Only responses beginning with yes/no are scored for polarity; all other responses "
            "remain unscorable. Exact-string equality is reported separately."
        ),
        "gpu_ids": [int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                   if x.strip().isdigit()],
        "hardware": platform.platform(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.generations_out is not None:
        args.generations_out.parent.mkdir(parents=True, exist_ok=True)
        args.generations_out.write_text(json.dumps(raw, indent=2) + "\n")
        args.generations_out.chmod(0o600)
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
