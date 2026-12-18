#!/usr/bin/env python3
"""EXP-S37 (#288): SLAKE clinical consequence via condition_accuracy (mirrors #270).

Scores concordant preds against the pair label and discordant preds against the
SLAKE-annotated answer for the *swapped* image + same question (looked up from
train/val/test JSON). Groups by content_type / location / modality.

CPU-only from cached final-token logits::

    python scripts/run_slake_exp_s37_condition_accuracy.py \\
      --store /data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz \\
      --pairs /data/PROJECTS/modalens/data/slake/pairs_full.json \\
      --raw /data/PROJECTS/modalens/data/slake \\
      --out results/slake/<run_id>/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.eval import condition_accuracy
from modalens.schema import Pair
from modalens.stats import bootstrap_ci
from modalens.trajectory import final_answer, label_image_ignoring


def _norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", str(q).strip().lower())


def _img_stem(path: str) -> str:
    p = Path(path)
    for part in reversed(p.parts):
        if part.startswith("xmlab"):
            return part
    return p.stem


def _load_slake_meta(raw_root: Path) -> dict[tuple[str, str], dict]:
    """Map (norm_question, img_stem) -> metadata row (English CLOSED preferred)."""
    out: dict[tuple[str, str], dict] = {}
    for split in ("train.json", "validation.json", "test.json"):
        path = raw_root / split
        if not path.is_file():
            continue
        rows = json.loads(path.read_text())
        for row in rows:
            if str(row.get("q_lang", "")).lower() not in {"en", "english"}:
                continue
            key = (_norm_q(row["question"]), _img_stem(str(row["img_name"])))
            prev = out.get(key)
            if prev is None or (
                str(prev.get("answer_type")).upper() != "CLOSED"
                and str(row.get("answer_type")).upper() == "CLOSED"
            ):
                out[key] = row
    return out


def _pred_labels(store: ReadoutStore) -> tuple[list[str], list[str]]:
    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    con = [
        labels[int(final_answer(store.concordant[i], as_logits=True))]
        for i in range(len(store.case_ids))
    ]
    dis = [
        labels[int(final_answer(store.discordant[i], as_logits=True))]
        for i in range(len(store.case_ids))
    ]
    return con, dis


def _rate_ci(hits: np.ndarray) -> list[float] | None:
    if hits.size == 0:
        return None
    ci = bootstrap_ci(hits.astype(float), np.mean, n_boot=10000, seed=0)
    return [float(ci.low), float(ci.high)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument("--pairs", default="/data/PROJECTS/modalens/data/slake/pairs_full.json")
    ap.add_argument("--raw", default="/data/PROJECTS/modalens/data/slake")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    raw_pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [raw_pairs[cid] for cid in store.case_ids]
    meta = _load_slake_meta(Path(args.raw))

    pairs: list[Pair] = []
    meta_rows: list[dict] = []
    n_discordant_gt = 0
    for p in ordered:
        q = p.get("report") or p.get("question") or ""
        con_stem = _img_stem(p["concordant_image_id"])
        dis_stem = _img_stem(p["discordant_image_id"])
        con_row = meta.get((_norm_q(q), con_stem))
        dis_row = meta.get((_norm_q(q), dis_stem))
        answer = (p.get("answer") or p.get("label") or (con_row or {}).get("answer"))
        discordant_answer = (dis_row or {}).get("answer")
        if discordant_answer is not None:
            n_discordant_gt += 1
        pairs.append(
            Pair(
                case_id=p["case_id"],
                report=q,
                concordant_image_id=p["concordant_image_id"],
                discordant_image_id=p["discordant_image_id"],
                swap_source=str(p.get("swap_source") or "unknown"),
                label=p.get("label"),
                question=q,
                answer=str(answer).lower() if answer is not None else None,
                discordant_answer=(
                    str(discordant_answer).lower() if discordant_answer is not None else None
                ),
            )
        )
        meta_rows.append(con_row or {})

    con_pred, dis_pred = _pred_labels(store)
    overall = condition_accuracy(pairs, con_pred, dis_pred)

    ignoring = np.array(
        [
            label_image_ignoring(store.concordant[i], store.discordant[i])
            for i in range(len(store.case_ids))
        ],
        dtype=bool,
    )

    con_hit = np.array(
        [
            int(str(cp).lower() == str(pair.answer).lower())
            for pair, cp in zip(pairs, con_pred)
            if pair.answer is not None
        ],
        dtype=float,
    )
    dis_hit = np.array(
        [
            int(str(dp).lower() == str(pair.discordant_answer).lower())
            for pair, dp in zip(pairs, dis_pred)
            if pair.discordant_answer is not None
        ],
        dtype=float,
    )

    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(meta_rows):
        groups["content_type"][str(row.get("content_type") or "UNKNOWN")].append(i)
        groups["body_part_location"][str(row.get("location") or "UNKNOWN")].append(i)
        groups["modality"][str(row.get("modality") or "UNKNOWN")].append(i)

    by_category: dict[str, dict] = {}
    for axis, cats in groups.items():
        axis_out = {}
        for cat, idxs in sorted(cats.items(), key=lambda kv: -len(kv[1])):
            idx = np.asarray(idxs, dtype=int)
            ca = condition_accuracy(
                [pairs[j] for j in idx],
                [con_pred[j] for j in idx],
                [dis_pred[j] for j in idx],
            )
            axis_out[cat] = {
                "n": len(idx),
                "concordant_accuracy": ca.concordant,
                "discordant_accuracy": ca.discordant,
                "n_concordant": ca.n_concordant,
                "n_discordant": ca.n_discordant,
                "image_ignoring_rate": float(ignoring[idx].mean()),
                "n_grounded": int((~ignoring[idx]).sum()),
            }
        by_category[axis] = axis_out

    # Split by grounded vs ignoring for the matrix narrative
    def _subset(mask: np.ndarray) -> dict:
        idx = np.flatnonzero(mask)
        ca = condition_accuracy(
            [pairs[j] for j in idx],
            [con_pred[j] for j in idx],
            [dis_pred[j] for j in idx],
        )
        return {
            "n": int(mask.sum()),
            "concordant_accuracy": ca.concordant,
            "discordant_accuracy": ca.discordant,
            "n_concordant": ca.n_concordant,
            "n_discordant": ca.n_discordant,
        }

    summary = {
        "issue": 288,
        "exp": "EXP-S37",
        "task": "SLAKE condition_accuracy by category (Adapted from MIMIC tiers #270)",
        "applies": "Adapted",
        "adaptation": (
            "MIMIC groups CheXpert findings into actionability tiers. SLAKE groups by "
            "content_type / location / modality. Discordant GT looked up from SLAKE JSON "
            "for (question, discordant image)."
        ),
        "source_store": str(args.store),
        "n_cases": len(pairs),
        "n_with_discordant_gt": n_discordant_gt,
        "overall": {
            "concordant_accuracy": overall.concordant,
            "discordant_accuracy": overall.discordant,
            "n_concordant": overall.n_concordant,
            "n_discordant": overall.n_discordant,
            "concordant_accuracy_ci95": _rate_ci(con_hit),
            "discordant_accuracy_ci95": _rate_ci(dis_hit),
            "image_ignoring_rate": float(ignoring.mean()),
            "n_grounded": int((~ignoring).sum()),
        },
        "grounded_subset": _subset(~ignoring),
        "ignoring_subset": _subset(ignoring),
        "by_category": by_category,
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S37 clinical consequence (Adapted)",
            "mimic_counterpart": "#270 / EXP-M64",
            "n": len(pairs),
            "concordant_accuracy": overall.concordant,
            "discordant_accuracy": overall.discordant,
            "n_discordant_gt": n_discordant_gt,
            "status": "Adapted — category groups, not CheXpert tiers",
        },
        "notes": [
            "Discordant arm scored against SLAKE answer on the swapped image, not concordant label.",
            "CPU-only from cached final-token logits.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"overall con={overall.concordant} dis={overall.discordant} "
        f"n={overall.n_concordant}/{overall.n_discordant} "
        f"discordant_gt={n_discordant_gt}/{len(pairs)}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
