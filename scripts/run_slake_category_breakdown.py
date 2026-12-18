#!/usr/bin/env python3
"""SLAKE per-category grounding breakdown (#185 / MIMIC EXP-M21 #79).

Join the full-pool logit ReadoutStore to SLAKE row metadata (content_type, location,
modality) via (normalized question, image stem), then report flip rate, concordant
accuracy, and median commitment layer per category.

CPU-only on cached readouts — no new GPU run.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment


def _norm_q(q: str) -> str:
    q = str(q).strip().lower()
    q = re.sub(r"\s+", " ", q)
    return q.rstrip(" ?.").strip()


def _img_stem(path: str) -> str:
    """xmlabNNN from .../imgs/xmlabNNN/source.jpg or img_name."""
    p = Path(path)
    if p.name == "source.jpg":
        return p.parent.name
    # img_name like xmlab0/source.jpg
    parts = str(path).replace("\\", "/").split("/")
    for part in parts:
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
            # prefer CLOSED yes/no rows when colliding
            prev = out.get(key)
            if prev is None or (
                str(prev.get("answer_type")).upper() != "CLOSED"
                and str(row.get("answer_type")).upper() == "CLOSED"
            ):
                out[key] = row
    return out


def _cell(
    mask: np.ndarray,
    flip: np.ndarray,
    conc_ok: np.ndarray,
    trajs: list,
    seed: int,
) -> dict:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n": 0}
    f = flip[idx].astype(float)
    a = conc_ok[idx].astype(float)
    # Commitment among image-ignoring cases that actually diverged.
    # Never-diverged cases carry commitment_layer==0 (not a depth) — use the
    # shared partition helper so they do not drag the median to 0.
    ign_trajs = [trajs[i] for i in idx if not flip[i]]
    part = partition_commitment(ign_trajs)
    f_ci = bootstrap_ci(f, n_boot=5000, seed=seed)
    a_ci = bootstrap_ci(a, n_boot=5000, seed=seed)
    return {
        "n": int(idx.size),
        "flip_rate": float(f.mean()),
        "flip_rate_ci": [f_ci.low, f_ci.high],
        "concordant_accuracy": float(a.mean()),
        "concordant_accuracy_ci": [a_ci.low, a_ci.high],
        "image_ignoring_rate": float(1.0 - f.mean()),
        "n_ignoring": len(ign_trajs),
        "n_ignoring_never_diverged": len(part.never_diverged),
        "n_ignoring_with_commitment": int(part.layers.size),
        "never_diverged_rate_ignoring": float(part.never_diverged_rate),
        "median_commitment_layer_ignoring": part.median,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--store",
        default="/data/PROJECTS/modalens/runs/20260724T094047Z-slake-full-logit-seed0/slake_full.npz",
    )
    ap.add_argument("--pairs", default="/data/PROJECTS/modalens/data/slake/pairs_full.json")
    ap.add_argument("--raw", default="/data/PROJECTS/modalens/data/slake")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    store = ReadoutStore.load(args.store)
    pairs = {p["case_id"]: p for p in json.loads(Path(args.pairs).read_text())}
    ordered = [pairs[cid] for cid in store.case_ids]
    meta = _load_slake_meta(Path(args.raw))
    n = len(store.case_ids)
    labels = list(store.answer_labels) if store.answer_labels is not None else ["yes", "no"]
    lab = {name: i for i, name in enumerate(labels)}

    flip = np.zeros(n, dtype=bool)
    conc_ok = np.zeros(n, dtype=bool)
    trajs = []
    content_type = []
    location = []
    modality = []
    answer_type = []
    matched = 0

    for i, p in enumerate(ordered):
        traj = analyze_case(
            str(store.case_ids[i]),
            store.concordant[i],
            store.discordant[i],
            threshold=args.threshold,
        )
        trajs.append(traj)
        flip[i] = not traj.image_ignoring
        pred = int(store.concordant[i, -1].argmax())
        gold = lab[str(p["label"]).lower()]
        conc_ok[i] = pred == gold

        key = (_norm_q(p["report"]), _img_stem(p["concordant_image_id"]))
        row = meta.get(key)
        if row is None:
            # try discordant image's study for metadata of the question
            key2 = (_norm_q(p["report"]), _img_stem(p["discordant_image_id"]))
            row = meta.get(key2)
        if row is None:
            content_type.append("UNKNOWN")
            location.append("UNKNOWN")
            modality.append("UNKNOWN")
            answer_type.append("UNKNOWN")
        else:
            matched += 1
            content_type.append(str(row.get("content_type") or "UNKNOWN"))
            location.append(str(row.get("location") or "UNKNOWN"))
            modality.append(str(row.get("modality") or "UNKNOWN"))
            answer_type.append(str(row.get("answer_type") or "UNKNOWN"))

    content_type = np.array(content_type, dtype=object)
    location = np.array(location, dtype=object)
    modality = np.array(modality, dtype=object)
    answer_type = np.array(answer_type, dtype=object)

    def breakdown(values: np.ndarray, seed_off: int) -> dict:
        out = {}
        for cat in sorted(set(values.tolist())):
            out[cat] = _cell(values == cat, flip, conc_ok, trajs, args.seed + seed_off)
        # rank by flip rate (most grounded first), skip empty
        ranked = sorted(
            ((k, v) for k, v in out.items() if v.get("n", 0) > 0),
            key=lambda kv: kv[1]["flip_rate"],
            reverse=True,
        )
        return {
            "by_category": out,
            "ranked_most_to_least_flip": [k for k, _ in ranked],
        }

    summary = {
        "issue": 185,
        "task": "SLAKE per-category grounding breakdown",
        "source_store": str(args.store),
        "n_cases": n,
        "n_meta_matched": matched,
        "overall": _cell(np.ones(n, dtype=bool), flip, conc_ok, trajs, args.seed),
        "answer_type": breakdown(answer_type, 10),
        "content_type": breakdown(content_type, 20),
        "body_part_location": breakdown(location, 30),
        "modality": breakdown(modality, 40),
        "notes": [
            "All image-decisive pilot cases are English CLOSED yes/no, so answer_type is near-constant.",
            "body_part uses SLAKE `location` field; content_type uses SLAKE `content_type`.",
            "Flip = final concordant answer != discordant answer (logit-lens store).",
            (
                "Median commitment layer uses partition_commitment over image-ignoring cases "
                "(excludes never-diverged layer-0 sentinels; still-apart mapped to n_layers)."
            ),
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"matched {matched}/{n}")
    for axis in ("content_type", "body_part_location", "modality"):
        print(f"\n=== {axis} (most → least flip) ===")
        for cat in summary[axis]["ranked_most_to_least_flip"]:
            c = summary[axis]["by_category"][cat]
            if c["n"] < 4:
                continue
            print(
                f"  {cat:20s} n={c['n']:3d} flip={c['flip_rate']:.3f} "
                f"acc={c['concordant_accuracy']:.3f} "
                f"medL={c['median_commitment_layer_ignoring']}"
            )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
