#!/usr/bin/env python3
"""EXP-M59 #265: the 2x2 evidence-swap matrix. Swap the REPORT, not just the image.

Every MIMIC number in this project swaps the image and holds the report fixed. That design can
only ever measure sensitivity to the image, so "the model is text-dominant" is inferred from the
absence of an image effect rather than measured directly. The symmetric manipulation has never been
run: hold the image fixed and swap the REPORT. If the model is genuinely text-dominant, swapping
the report should move the answer a great deal, and the asymmetry between the two off-diagonal
cells is the actual quantity the claim rests on.

Four cells, all on the identical cohort:

* ``own_own``       own image, own report. The anchor.
* ``own_swapped``   own image, DONOR report. The arm that has never been run.
* ``swapped_own``   donor image, own report. The existing discordant condition.
* ``swapped_swapped`` donor image, donor report. Both evidence sources replaced, so nothing but
                    the question and the prior remains; this is the floor the other cells are read
                    against.

THE DONOR RULE, and why it is strict. A report donor must come from a DIFFERENT PATIENT than the
case it is donated to. A same-patient report is not a manipulation: MIMIC reports from one subject
describe largely the same anatomy, chronic findings and support devices, so a same-patient swap
would look like a null and would be indistinguishable from real text dominance. The driver asserts
patient-disjointness on every donation and refuses to run otherwise.

THE INVARIANT THAT MAKES THE MATRIX A MATRIX. Within a row, the image must be byte-identical across
the two report conditions, and within a column the report must be identical across the two image
conditions. Otherwise a difference attributed to the report swap could be an image difference. Both
are asserted per case, not assumed.

Report text is PHI, so no report string, dicom id or study id is written to the output. The output
carries the donor's PATIENT-DISJOINTNESS status and the cell counts, never the text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, default_image_loader
from modalens.schema import Pair

CELLS = ("own_own", "own_swapped", "swapped_own", "swapped_swapped")

_SUBJECT_RE = re.compile(r"/(p\d{7,})/")


def subject_of_path(image_id: str) -> str | None:
    match = _SUBJECT_RE.search(image_id or "")
    return match.group(1) if match else None


def subject_of(pair: Pair) -> str:
    return subject_of_path(pair.concordant_image_id) or pair.case_id


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_report_donors(pairs: list[Pair], seed: int = 0) -> dict[str, int]:
    """Map each case to the INDEX of the pair whose report it borrows.

    Derangement by patient: a case never borrows from its own subject.

    Construction, and why it is provably disjoint rather than disjoint-in-practice. Lay the cases
    out with each patient's cases CONTIGUOUS and the blocks sorted largest-first, then rotate by
    ``shift = largest`` (the biggest block's size). Two cases:

    * No wrap. Case ``k`` sits in block ``B`` with ``k >= B_start``, so
      ``k + shift >= B_start + largest >= B_start + len(B)``, which is one past ``B``'s last
      position. The donor is therefore in a different block.
    * Wrap (``k + shift >= n``). The donor index is ``k + shift - n < largest``, so it lands in
      block 0. Wrapping requires ``k >= n - largest``, and the majority check below guarantees
      ``n >= 2 * largest``, so ``k >= largest`` and ``k`` is itself outside block 0.

    Both cases need ``n >= 2 * largest``, which is exactly the majority condition. It is checked
    rather than assumed because MIMIC patients contribute between 1 and 80 cases each, and on a
    cohort where one subject held a majority no patient-derangement exists at all.

    An earlier version interleaved patients column-wise instead of blocking them contiguously. That
    does NOT place a block's members ``largest`` apart (a block of 80 among 100 singletons recurs
    every ~101 positions in the interleaved order, not every 80), and it handed cases their own
    patient's report on the realistic lopsided cohort. The per-case assertion at the end caught it.
    """
    subjects = [subject_of(p) for p in pairs]
    by_subject: dict[str, list[int]] = {}
    for i, s in enumerate(subjects):
        by_subject.setdefault(s, []).append(i)

    largest = max(len(v) for v in by_subject.values())
    if largest * 2 > len(pairs):
        raise ValueError(
            f"one patient holds {largest} of {len(pairs)} cases, more than half, so no "
            f"patient-disjoint donor assignment exists. Refusing to assign donors."
        )

    # Shuffle within each size tier and within each block, so the assignment varies with the seed
    # while the size-descending block order the proof relies on is preserved.
    rng = np.random.default_rng(seed)
    blocks = [list(by_subject[s]) for s in sorted(by_subject)]
    rng.shuffle(blocks)
    for block in blocks:
        rng.shuffle(block)
    blocks.sort(key=len, reverse=True)
    order: list[int] = [idx for block in blocks for idx in block]

    shift = largest
    donors: dict[str, int] = {}
    n = len(order)
    for k, idx in enumerate(order):
        donor_idx = order[(k + shift) % n]
        donors[pairs[idx].case_id] = donor_idx

    # Hard check, not a comment: every donation must cross patients.
    for i, pair in enumerate(pairs):
        donor_idx = donors[pair.case_id]
        if subjects[donor_idx] == subjects[i]:
            raise ValueError(
                f"donor assignment failed for {pair.case_id}: donor is the same subject "
                f"({subjects[i]}). A same-patient report swap is not a manipulation."
            )
    return donors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cell", required=True, choices=[*CELLS, "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--answers", nargs="+", default=["yes", "no"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from modalens.lens import answer_token_ids_for
    from modalens.render import messages_for, prompt_context_for

    pairs = [Pair(**r) for r in json.loads(args.pairs.read_text())]
    if args.limit:
        pairs = pairs[: args.limit]
    cells = list(CELLS) if args.cell == "all" else [args.cell]

    donors = assign_report_donors(pairs, seed=args.seed)
    n_cross = sum(
        1 for p in pairs
        if subject_of(pairs[donors[p.case_id]]) != subject_of(p)
    )
    print(f"donor assignment: {n_cross}/{len(pairs)} cross-patient", flush=True)
    if n_cross != len(pairs):
        raise SystemExit("donor assignment is not fully patient-disjoint; refusing to run")

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    answer_ids = answer_token_ids_for(
        args.answers, processor, prompt_context=prompt_context_for(processor)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, device_map=args.device_map,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval()
    device = getattr(model, "device", None) or next(model.parameters()).device

    print(f"=== EXP-M59 #265 report-swap symmetry: {len(pairs)} pairs, cells={cells} ===",
          flush=True)

    def render_text(report: str, question: str) -> str:
        """The same two-part template render.question_for produces, with an explicit report.

        question_for reads the report off the Pair, so it cannot express "this case's question
        against another case's report". The format string is duplicated deliberately and must stay
        identical to it; a divergence here would make this experiment's prompts incomparable to
        every other MIMIC number in the project.
        """
        report = (report or "").strip()
        if not report:
            raise ValueError("a report-swap cell requires a non-empty report")
        return f"Report: {report}\n\nQuestion: {question}"

    def inputs_for(cell: str, pair: Pair) -> tuple[dict, str, str]:
        donor = pairs[donors[pair.case_id]]
        image_id = pair.concordant_image_id if cell.startswith("own") else pair.discordant_image_id
        report = pair.report if cell.endswith("own") else donor.report
        if pair.question is None:
            raise ValueError(f"{pair.case_id} has no explicit question; cannot render a swap cell")
        image = default_image_loader(image_id)
        inputs = processor.apply_chat_template(
            messages_for(image, render_text(report, pair.question)),
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )
        if "pixel_values" not in inputs:
            raise ValueError("no pixel_values; every cell of the matrix sends a real image")
        return inputs, image_id, report

    per_cell = {}
    for cell in cells:
        preds = []
        image_ids = []
        report_keys = []
        for i, pair in enumerate(pairs):
            inputs, image_id, report = inputs_for(cell, pair)
            moved = {}
            for k, v in inputs.items():
                if not hasattr(v, "to"):
                    moved[k] = v
                elif torch.is_floating_point(v):
                    moved[k] = v.to(device=device, dtype=model.dtype)
                else:
                    moved[k] = v.to(device=device)
            with torch.inference_mode():
                out = model(**moved, use_cache=False, return_dict=True, logits_to_keep=1)
            row = out.logits.reshape(-1, out.logits.shape[-1])[-1, answer_ids]
            preds.append(args.answers[int(row.argmax().item())])
            image_ids.append(image_id)
            # Hash, never the text: report strings are PHI and must not reach the output.
            report_keys.append(hashlib.sha256((report or "").encode()).hexdigest()[:16])
            if (i + 1) % 250 == 0:
                print(f"  {cell}: {i + 1}/{len(pairs)}", flush=True)

        scorable = [(p, pred) for p, pred in zip(pairs, preds) if p.answer is not None]
        correct = sum(1 for p, pred in scorable if pred == p.answer)
        subjects = np.array([subject_of(p) for p in pairs], dtype=object)
        rng = np.random.default_rng(args.seed)
        uniq = np.unique(subjects)
        hits = np.array([
            (p.answer is not None and pred == p.answer) for p, pred in zip(pairs, preds)
        ], dtype=float)
        mask = np.array([p.answer is not None for p in pairs])
        by = {g: hits[(subjects == g) & mask] for g in uniq}
        stats = []
        for _ in range(args.n_boot):
            drawn = [by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]
            pool = np.concatenate(drawn) if drawn else np.array([])
            if pool.size:
                stats.append(pool.mean())
        ci = ([float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]
              if stats else [float("nan"), float("nan")])

        per_cell[cell] = {
            "cell": cell,
            "image_source": "own" if cell.startswith("own") else "swapped",
            "report_source": "own" if cell.endswith("own") else "swapped",
            "n_cases": len(pairs),
            "n_patients": int(len(uniq)),
            "n_scorable": len(scorable),
            "accuracy": correct / len(scorable) if scorable else None,
            "accuracy_ci95": ci,
            "predictions": {p.case_id: pred for p, pred in zip(pairs, preds)},
            # Provenance for the within-row / within-column invariant checks below. Image ids are
            # hashed too: a MIMIC path contains the subject and study id.
            "image_key": [hashlib.sha256(i.encode()).hexdigest()[:16] for i in image_ids],
            "report_key": report_keys,
        }
        print(f"{cell:18s} acc={per_cell[cell]['accuracy']} "
              f"CI={[round(v, 4) for v in ci]}", flush=True)

    # THE MATRIX INVARIANTS, checked whenever a full row or column is present in this run.
    invariants = []
    for a, b, what, keyname in (
        ("own_own", "own_swapped", "image identical within the own-image row", "image_key"),
        ("swapped_own", "swapped_swapped", "image identical within the swapped-image row", "image_key"),
        ("own_own", "swapped_own", "report identical within the own-report column", "report_key"),
        ("own_swapped", "swapped_swapped", "report identical within the swapped-report column", "report_key"),
    ):
        if a in per_cell and b in per_cell:
            same = per_cell[a][keyname] == per_cell[b][keyname]
            invariants.append({"cells": [a, b], "invariant": what, "holds": same})
            if not same:
                raise SystemExit(
                    f"INVARIANT VIOLATED: {what} ({a} vs {b}). A difference between these cells "
                    f"could not be attributed to the intended manipulation, so the matrix is not "
                    f"interpretable. Refusing to write a result."
                )
            print(f"invariant OK: {what}", flush=True)

    # The asymmetry, computable only when both off-diagonal cells are present.
    asymmetry = None
    if "own_swapped" in per_cell and "swapped_own" in per_cell:
        report_swap = per_cell["own_swapped"]["accuracy"]
        image_swap = per_cell["swapped_own"]["accuracy"]
        if report_swap is not None and image_swap is not None:
            asymmetry = {
                "report_swap_accuracy": report_swap,
                "image_swap_accuracy": image_swap,
                "image_minus_report": image_swap - report_swap,
                "note": (
                    "the quantity the text-dominance claim actually rests on. If swapping the "
                    "report costs much more accuracy than swapping the image, the model is "
                    "text-dominant as a measured fact rather than as an inference from a missing "
                    "image effect. A near-zero difference would mean neither evidence source is "
                    "doing much and the prior carries the cohort"
                ),
            }
            print(f"ASYMMETRY: image-swap acc {image_swap:.4f} vs report-swap acc "
                  f"{report_swap:.4f}, difference {image_swap - report_swap:+.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "issue": "#265",
        "experiment": "EXP-M59 report-swap symmetry 2x2 matrix",
        "pairs_file": str(args.pairs),
        "pairs_sha256": _sha256(args.pairs),
        "model": args.model,
        "revision": args.revision,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "cells_run": cells,
        "donor_rule": (
            "report donors are patient-disjoint by construction and asserted per case; a "
            "same-patient report describes the same anatomy and chronic findings, so it would "
            "read as a null and be indistinguishable from real text dominance"
        ),
        "n_cross_patient_donors": n_cross,
        "per_cell": per_cell,
        "invariants": invariants,
        "asymmetry": asymmetry,
        "phi_note": "no report text, dicom id or study id in this file; ids and reports are hashed",
    }, indent=2))
    print(f"DONE, wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
