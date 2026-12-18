#!/usr/bin/env python3
"""EXP-S36 (#287): SLAKE open-ended generation (mirrors MIMIC #269 / EXP-M63).

Free-generate an answer (greedy, default max 96 new tokens) and score with a *frozen*
keyword rule plus a position-0 yes/no probability floor. Reports:

* accuracy among answered (mapped and not abstained)
* accuracy_mapped (the frozen rule maps a label; the primary matrix cell)
* abstention_rate (max P(yes/no) at position 0 < floor)
* unmapped_rate (frozen rule returns None)
* agreement_with_greedy (mapped free-text label vs constrained logit argmax)
* selection_by_token_cap: mapped/unmapped cross-tabulated against whether the generation
  hit max_new_tokens, with accuracy_mapped on each half. Whether the rule can map a text
  depends on whether the text ran out of tokens (PR #426 review), so the primary cell is
  reported with that split beside it rather than on its own.

    CUDA_VISIBLE_DEVICES=7 HF_HOME=/data/.cache/huggingface HF_HUB_OFFLINE=1 \\
      python scripts/run_slake_exp_s36_open_ended.py \\
      --out /data/PROJECTS/modalens/runs/<run_id>/metrics/summary.json

Re-score a committed per_case.json without a GPU or the model. The summary is a pure
function of the rows and the bootstrap is seeded, so this reproduces the committed
summary byte for byte and adds nothing a fresh generation would not:

    python scripts/run_slake_exp_s36_open_ended.py \\
      --per-case results/slake/<run_id>/metrics/per_case.json \\
      --out results/slake/<run_id>/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modalens.cache import ReadoutStore
from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION, messages_for
from modalens.stats import bootstrap_ci
from modalens.trajectory import final_answer

FLOOR = 0.5
LABELS = ["yes", "no"]
DEFAULT_MAX_NEW_TOKENS = 96


def _load_model(model_id: str, revision: str, device: str):
    proc = AutoProcessor.from_pretrained(model_id, revision=revision)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map=device
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16, device_map=device
        )
    model.eval()
    return model, proc


def _answer_ids(proc) -> list[int]:
    ids = []
    for ans in LABELS:
        tok = proc.tokenizer(ans, add_special_tokens=False)["input_ids"]
        if len(tok) != 1:
            raise SystemExit(f"answer {ans!r} is multi-token: {tok}")
        ids.append(int(tok[0]))
    return ids


def frozen_rule(text: str) -> str | None:
    """Frozen text→label rule (fixed, never tuned): ordered checks on lowercased tokens.

    1. leading token "yes"       → yes
    2. leading token "no"/"not"  → no
    3. "not" anywhere            → no
    4. otherwise                 → None (UNMAPPED)

    Leading-token, not startswith, so "normal"/"notable" do not count as "no".
    """
    words = text.strip().lower().split()
    if not words:
        return None
    head = words[0].strip(",.!:;")
    if head == "yes":
        return "yes"
    if head in ("no", "not") or "not" in words:
        return "no"
    return None


@torch.inference_mode()
def _generate(
    model, proc, inputs, answer_ids: list[int], max_new_tokens: int
) -> tuple[str, float, str, int, bool]:
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        output_scores=True,
        return_dict_in_generate=True,
    )
    new_ids = out.sequences[0, inputs["input_ids"].shape[1] :]
    text = proc.decode(new_ids, skip_special_tokens=True).strip()
    logits0 = out.scores[0][0]
    probs0 = torch.softmax(logits0.float(), dim=-1)
    p_ans = float(probs0[answer_ids].max())
    greedy = LABELS[int(logits0[answer_ids].argmax())]
    n_new_tokens = int(new_ids.shape[0])
    return text, p_ans, greedy, n_new_tokens, n_new_tokens >= max_new_tokens


def _rate(flags: np.ndarray) -> dict:
    if flags.size == 0:
        return {"rate": None, "ci95": None, "n": 0}
    ci = bootstrap_ci(flags.astype(float), np.mean, n_boot=10000, seed=0)
    return {
        "rate": float(ci.point),
        "ci95": [float(ci.low), float(ci.high)],
        "n": int(flags.size),
    }


_STANDALONE_STRIP = ",.!:;\"'()"


def _standalone_yes_no(text: str) -> bool:
    """Whether a standalone ``yes`` or ``no`` token occurs anywhere in ``text``.

    Diagnostic only, never a label. The frozen rule reads the leading token and ``not``
    anywhere, so an unmapped text that still says ``yes`` or ``no`` later carries an answer
    the rule cannot read. This counts those so the asymmetry is disclosed; the rule itself
    stays frozen.
    """
    words = [w.strip(_STANDALONE_STRIP) for w in text.lower().split()]
    return any(w in ("yes", "no") for w in words)


def _cap_split(rows: list[dict]) -> dict:
    """Cross-tabulate mapped against cap-hit, with accuracy_mapped on each half.

    Whether the frozen rule can map a generation depends on whether the generation ran out
    of tokens, and the two mapped halves differ in accuracy, so the headline
    ``accuracy_mapped`` is a mixture of them. Both halves are reported beside it, with the
    mapped label counts, because the ``not``-anywhere clause gives longer text more chances
    to map to ``no``.
    """

    def _half(sub: list[dict]) -> dict:
        mapped = [r for r in sub if r["mapped_label"] is not None]
        return {
            "n": len(sub),
            "n_mapped": len(mapped),
            "n_unmapped": len(sub) - len(mapped),
            "unmapped_rate": _rate(
                np.array([r["mapped_label"] is None for r in sub], dtype=float)
            ),
            "n_correct_mapped": int(sum(r["mapped_label"] == r["gt"] for r in mapped)),
            "accuracy_mapped": _rate(
                np.array([r["mapped_label"] == r["gt"] for r in mapped], dtype=float)
            ),
            "mapped_yes": int(sum(r["mapped_label"] == "yes" for r in mapped)),
            "mapped_no": int(sum(r["mapped_label"] == "no" for r in mapped)),
        }

    unmapped = [r for r in rows if r["mapped_label"] is None]
    return {
        "cap_hit": _half([r for r in rows if r["hit_token_cap"]]),
        "completed": _half([r for r in rows if not r["hit_token_cap"]]),
        "gt_yes": int(sum(r["gt"] == "yes" for r in rows)),
        "gt_no": int(sum(r["gt"] == "no" for r in rows)),
        "n_unmapped_with_standalone_yes_no": int(
            sum(_standalone_yes_no(r["generated_text"]) for r in unmapped)
        ),
    }


def _load_rows(path: Path, max_new_tokens: int, floor: float) -> list[dict]:
    """Rows of a committed per_case.json, checked against the flags they carry.

    Every stored label and flag is recomputed from the row itself before anything is
    scored, so a re-score cannot quietly summarise rows the current rule would not produce.
    """
    rows = json.loads(path.read_text())
    for r in rows:
        if frozen_rule(r["generated_text"]) != r["mapped_label"]:
            raise SystemExit(f"{r['case_id']}: stored mapped_label does not reproduce under frozen_rule")
        if r["hit_token_cap"] != (r["n_new_tokens"] >= max_new_tokens):
            raise SystemExit(
                f"{r['case_id']}: hit_token_cap disagrees with n_new_tokens >= {max_new_tokens}"
            )
        if r["abstained"] != (r["p_ans"] < floor):
            raise SystemExit(f"{r['case_id']}: abstained disagrees with p_ans < {floor}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument("--pairs", default="/data/PROJECTS/modalens/data/slake/pairs_full.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="maximum generated tokens; 96 is the cap used by the complete rerun",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--per-case",
        default=None,
        help="re-score this committed per_case.json instead of generating; no model is loaded",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")

    if args.per_case is None:
        rows = _generate_rows(args)
    else:
        rows = _load_rows(Path(args.per_case), args.max_new_tokens, args.floor)
        print(f"S36 open-ended: re-scoring {len(rows)} committed rows from {args.per_case}", flush=True)
    summary = summarize(rows, args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    if args.per_case is None:
        per_case = out.parent / "per_case.json"
        per_case.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        json.dumps(
            {
                "accuracy_mapped": summary["accuracy_mapped"],
                "accuracy_answered": summary["accuracy_answered"],
                "abstention_rate": summary["abstention_rate"],
                "unmapped_rate": summary["unmapped_rate"],
                "agreement_with_greedy": summary["agreement_with_greedy"],
                "selection_by_token_cap": summary["selection_by_token_cap"],
                "matrix_row": summary["matrix_row"],
            },
            indent=2,
        )
    )
    print(f"wrote {out}")
    if args.per_case is None:
        print(f"wrote {per_case}")


def _generate_rows(args) -> list[dict]:
    """Free-generate every case in the store's order and return the per-case rows."""
    store = ReadoutStore.load(args.store)
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    if args.limit > 0:
        ordered = ordered[: args.limit]
    n = len(ordered)

    labels = list(store.answer_labels) if store.answer_labels is not None else LABELS
    cached = [
        labels[int(final_answer(store.concordant[i], as_logits=True))] for i in range(n)
    ]

    print(f"S36 open-ended: n={n} floor={args.floor} loading MedGemma...", flush=True)
    model, proc = _load_model(args.model, args.revision, args.device)
    answer_ids = _answer_ids(proc)

    rows = []
    for i, p in enumerate(ordered):
        image = Image.open(p["concordant_image_id"]).convert("RGB")
        inputs = proc.apply_chat_template(
            messages_for(image, p["report"]),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        text, p_ans, greedy, n_new_tokens, hit_token_cap = _generate(
            model, proc, inputs, answer_ids, args.max_new_tokens
        )
        mapped = frozen_rule(text)
        rows.append(
            {
                "case_id": p["case_id"],
                "gt": str(p["label"]).lower(),
                "cached_concordant": cached[i],
                "generated_text": text,
                "mapped_label": mapped,
                "p_ans": round(p_ans, 6),
                "abstained": bool(p_ans < args.floor),
                "greedy_label": greedy,
                "greedy_agrees_cache": greedy == cached[i],
                "n_new_tokens": n_new_tokens,
                "hit_token_cap": hit_token_cap,
            }
        )
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n}", flush=True)
    return rows


def summarize(rows: list[dict], args) -> dict:
    """The committed summary, a pure function of the rows and the run arguments."""
    n = len(rows)
    answered = [r for r in rows if r["mapped_label"] is not None and not r["abstained"]]
    mapped_rows = [r for r in rows if r["mapped_label"] is not None]
    acc = _rate(
        np.array([r["mapped_label"] == r["gt"] for r in answered], dtype=float)
    )
    acc_mapped = _rate(
        np.array([r["mapped_label"] == r["gt"] for r in mapped_rows], dtype=float)
    )
    abstain = _rate(np.array([r["abstained"] for r in rows], dtype=float))
    unmapped = _rate(
        np.array([r["mapped_label"] is None for r in rows], dtype=float)
    )
    agree = _rate(
        np.array(
            [r["mapped_label"] == r["greedy_label"] for r in mapped_rows], dtype=float
        )
    )
    greedy_acc = _rate(
        np.array([r["greedy_label"] == r["gt"] for r in rows], dtype=float)
    )
    cache_agree = float(np.mean([r["greedy_agrees_cache"] for r in rows]))
    contra_n = sum(
        r["mapped_label"] is not None and r["abstained"] for r in rows
    )
    hit_cap = _rate(np.array([r["hit_token_cap"] for r in rows], dtype=float))
    split = _cap_split(rows)
    cap, done = split["cap_hit"], split["completed"]
    note = (
        f"Primary is keyword-mapped accuracy on the {len(mapped_rows)}/{n} generations the "
        "frozen rule could map; the pos-0 floor abstains everyone under free prose. Mapping "
        f"is selected on the token cap: {cap['n']}/{n} generations hit "
        f"max_new_tokens={args.max_new_tokens}, and the unmapped rate is "
        f"{cap['unmapped_rate']['rate']:.3f} among cap-hit rows against "
        f"{done['unmapped_rate']['rate']:.3f} among completed rows (mapped/unmapped: cap-hit "
        f"{cap['n_mapped']}/{cap['n_unmapped']}, completed {done['n_mapped']}/{done['n_unmapped']}). "
        f"Inside the mapped subset, accuracy is {cap['accuracy_mapped']['rate']:.3f} on cap-hit "
        f"rows against {done['accuracy_mapped']['rate']:.3f} on completed rows, so this cell is "
        "a mixture and is not comparable to lanes scored on a whole cohort."
    )

    summary = {
        "issue": 287,
        "exp": "EXP-S36",
        "task": "SLAKE open-ended generation (mirrors #269 / EXP-M63)",
        "applies": "Yes",
        "model": args.model,
        "revision": args.revision,
        "n": n,
        "floor": args.floor,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "frozen_rule": "leading yes | leading no/not | 'not' anywhere | else UNMAPPED",
        "source_store": str(args.store),
        "source_pairs": str(args.pairs),
        "primary_metric": "accuracy_mapped",
        "n_mapped": len(mapped_rows),
        "accuracy_mapped": acc_mapped,
        "n_answered": len(answered),
        "accuracy_answered": acc,
        "n_mapped_but_abstained_by_floor": contra_n,
        "abstention_rate": abstain,
        "unmapped_rate": unmapped,
        "n_hit_token_cap": sum(r["hit_token_cap"] for r in rows),
        "hit_token_cap_rate": hit_cap,
        "agreement_with_greedy": agree,
        "greedy_accuracy": greedy_acc,
        "greedy_agrees_with_cache": cache_agree,
        "selection_by_token_cap": split,
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S36 open-ended generation",
            "mimic_counterpart": "#269 / EXP-M63",
            "n": n,
            "accuracy_mapped": acc_mapped["rate"],
            "accuracy_mapped_ci95": acc_mapped["ci95"],
            "n_mapped": len(mapped_rows),
            "abstention_rate_pos0_floor": abstain["rate"],
            "unmapped_rate": unmapped["rate"],
            "agreement_with_greedy": agree["rate"],
            "hit_token_cap_rate": hit_cap["rate"],
            "n_mapped_cap_hit": cap["n_mapped"],
            "accuracy_mapped_cap_hit": cap["accuracy_mapped"]["rate"],
            "accuracy_mapped_cap_hit_ci95": cap["accuracy_mapped"]["ci95"],
            "n_mapped_completed": done["n_mapped"],
            "accuracy_mapped_completed": done["accuracy_mapped"]["rate"],
            "accuracy_mapped_completed_ci95": done["accuracy_mapped"]["ci95"],
            "comparable_to_full_cohort_lanes": False,
            "primary_metric": "accuracy_mapped",
            "status": "completed",
            "note": note,
        },
        "notes": [
            "Frozen keyword rule matches VQA-RAD #269 / OmniMed #297 (never tuned on SLAKE).",
            "Position-0 yes/no floor (0.5) is unusable for free prose (always abstains); diagnostic only.",
            "Primary matrix cell = accuracy_mapped (keyword rule), not floor-gated accuracy_answered.",
            "Greedy constrained readout taken from generate() scores[0] (no second forward).",
            "A row hitting max_new_tokens is flagged as a cap-hit diagnostic; cap-hit rows are not silently treated as complete prose.",
            "Mapping is conditional on the token cap (selection_by_token_cap): accuracy_mapped mixes a cap-hit half and a completed half that differ in accuracy, and is not comparable to lanes scored on a whole cohort.",
            "The frozen rule reads the leading token and 'not' anywhere, so longer cap-hit text maps to 'no' more often (mapped_yes/mapped_no per half against gt_yes/gt_no); n_unmapped_with_standalone_yes_no counts unmapped texts carrying a verbal yes/no the rule cannot read. Diagnostic only; the rule stays frozen.",
        ],
    }
    return summary


if __name__ == "__main__":
    main()
