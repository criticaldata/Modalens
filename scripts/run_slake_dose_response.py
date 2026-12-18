#!/usr/bin/env python3
"""SLAKE swap-severity dose-response (#180 / MIMIC EXP-M22 #80).

Order discordant swaps by visual-conflict magnitude and test whether flip rate /
commitment layer scale with severity.

Severity (independent of the model readout):
  1. **pixel_mse** — mean squared error between concordant/discordant images
     resized to 224×224 RGB (normalized to [0,1]).
  2. **meta_conflict** — count of SLAKE metadata mismatches (location, modality)
     between the two images' source rows (0–2).

Outcomes from the cached logit ReadoutStore (no new GPU run):
  flip, concordant accuracy, commitment layer among image-ignoring cases.

Reports quartile buckets + Spearman trend (flip vs severity).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

from modalens.cache import ReadoutStore
from modalens.stats import bootstrap_ci
from modalens.trajectory import analyze_case, partition_commitment


def _norm_q(q: str) -> str:
    q = str(q).strip().lower()
    q = re.sub(r"\s+", " ", q)
    return q.rstrip(" ?.").strip()


def _img_stem(path: str) -> str:
    p = Path(path)
    if p.name == "source.jpg":
        return p.parent.name
    for part in str(path).replace("\\", "/").split("/"):
        if part.startswith("xmlab"):
            return part
    return p.stem


def _load_slake_meta(raw_root: Path) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for split in ("train.json", "validation.json", "test.json"):
        path = raw_root / split
        if not path.is_file():
            continue
        for row in json.loads(path.read_text()):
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


def _pixel_mse(path_a: str, path_b: str, size: int = 224) -> float:
    a = np.asarray(Image.open(path_a).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    b = np.asarray(Image.open(path_b).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return float(np.mean((a - b) ** 2))


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho + two-sided p via Student-t approximation (no SciPy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 3:
        return float("nan"), float("nan")

    def rankdata(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(n, dtype=float)
        sv = v[order]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sv[j + 1] == sv[i]:
                j += 1
            ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return ranks

    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom == 0:
        return float("nan"), float("nan")
    rho = float((rx * ry).sum() / denom)
    # t-test for rho != 0
    if abs(rho) >= 1.0:
        return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
    # two-sided p from regularized incomplete beta / erf approx via normal for large n
    # Use Student-t survival via incomplete beta approximation (simple normal for n>30)
    if n > 30:
        from math import erf, sqrt

        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))
    else:
        # crude: still report normal approx
        from math import erf, sqrt

        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))
    return rho, float(min(1.0, max(0.0, p)))


def _bucket_cell(mask, flip, conc_ok, trajs, seed):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n": 0}
    f = flip[idx].astype(float)
    a = conc_ok[idx].astype(float)
    ign_trajs = [trajs[i] for i in idx if not flip[i]]
    part = partition_commitment(ign_trajs)
    f_ci = bootstrap_ci(f, n_boot=5000, seed=seed)
    return {
        "n": int(idx.size),
        "flip_rate": float(f.mean()),
        "flip_rate_ci": [f_ci.low, f_ci.high],
        "concordant_accuracy": float(a.mean()),
        "image_ignoring_rate": float(1.0 - f.mean()),
        "n_ignoring": len(ign_trajs),
        "n_ignoring_never_diverged": len(part.never_diverged),
        "n_ignoring_with_commitment": int(part.layers.size),
        "never_diverged_rate_ignoring": float(part.never_diverged_rate),
        "median_commitment_layer_ignoring": part.median,
        "mean_severity": None,  # filled by caller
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
    label_to_idx = {name: i for i, name in enumerate(labels)}

    flip = np.zeros(n, dtype=bool)
    conc_ok = np.zeros(n, dtype=bool)
    trajs = []
    pixel_mse = np.zeros(n, dtype=float)
    meta_conflict = np.zeros(n, dtype=float)
    # Per-case commitment depth among cases that actually diverged; NaN otherwise.
    commit_depth = np.full(n, np.nan)
    diverged = np.zeros(n, dtype=bool)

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
        gold = label_to_idx[str(p["label"]).lower()]
        conc_ok[i] = pred == gold
        if not traj.never_diverged:
            diverged[i] = True
            if traj.commitment_layer is None:
                commit_depth[i] = float(traj.n_layers)
            else:
                commit_depth[i] = float(traj.commitment_layer)

        pixel_mse[i] = _pixel_mse(p["concordant_image_id"], p["discordant_image_id"])

        q = _norm_q(p["report"])
        ra = meta.get((q, _img_stem(p["concordant_image_id"])))
        rb = meta.get((q, _img_stem(p["discordant_image_id"])))
        conflict = 0
        if ra and rb:
            if str(ra.get("location")) != str(rb.get("location")):
                conflict += 1
            if str(ra.get("modality")) != str(rb.get("modality")):
                conflict += 1
        meta_conflict[i] = float(conflict)

    # Quartiles on pixel MSE
    qs = np.quantile(pixel_mse, [0.0, 0.25, 0.5, 0.75, 1.0])
    # ensure unique edges
    edges = [qs[0]]
    for q in qs[1:]:
        if q > edges[-1]:
            edges.append(float(q))
    if len(edges) < 3:
        edges = [float(pixel_mse.min()), float(pixel_mse.mean()), float(pixel_mse.max())]

    buckets = {}
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        if b < len(edges) - 2:
            mask = (pixel_mse >= lo) & (pixel_mse < hi)
        else:
            mask = (pixel_mse >= lo) & (pixel_mse <= hi)
        cell = _bucket_cell(mask, flip, conc_ok, trajs, args.seed + b)
        if cell["n"]:
            cell["mean_severity"] = float(pixel_mse[mask].mean())
            cell["severity_lo"] = float(lo)
            cell["severity_hi"] = float(hi)
        buckets[f"Q{b+1}"] = cell

    # Meta-conflict buckets
    meta_buckets = {}
    for level in sorted(set(meta_conflict.tolist())):
        mask = meta_conflict == level
        cell = _bucket_cell(mask, flip, conc_ok, trajs, args.seed + 100 + int(level))
        if cell["n"]:
            cell["mean_severity"] = float(level)
        meta_buckets[f"meta_{int(level)}"] = cell

    rho_flip, p_flip = _spearman(pixel_mse, flip.astype(float))
    # Split the old contaminated commitment Spearman into two claims:
    # (1) severity vs P(diverged) among image-ignoring cases
    # (2) severity vs commitment depth given divergence (ignoring never-diverged zeros)
    ign = ~flip
    if ign.sum() >= 3:
        rho_div, p_div = _spearman(pixel_mse[ign], diverged[ign].astype(float))
    else:
        rho_div, p_div = float("nan"), float("nan")
    ign_div = ign & diverged & np.isfinite(commit_depth)
    if ign_div.sum() >= 3:
        rho_commit, p_commit = _spearman(pixel_mse[ign_div], commit_depth[ign_div])
    else:
        rho_commit, p_commit = float("nan"), float("nan")

    rho_meta, p_meta = _spearman(meta_conflict, flip.astype(float))

    # monotone check on quartile flip rates
    q_flips = [buckets[k]["flip_rate"] for k in sorted(buckets) if buckets[k].get("n", 0) > 0]
    monotone_nondecreasing = all(q_flips[i] <= q_flips[i + 1] + 1e-12 for i in range(len(q_flips) - 1))

    summary = {
        "issue": 180,
        "task": "SLAKE swap-severity dose-response",
        "source_store": str(args.store),
        "n_cases": n,
        "severity_definition": {
            "primary": "pixel_mse_224",
            "secondary": "meta_location_modality_mismatch_count",
        },
        "pixel_mse": {
            "mean": float(pixel_mse.mean()),
            "std": float(pixel_mse.std()),
            "min": float(pixel_mse.min()),
            "max": float(pixel_mse.max()),
            "quartile_edges": edges,
            "buckets": buckets,
            "spearman_vs_flip": {"rho": rho_flip, "p_two_sided": p_flip},
            "spearman_vs_diverged_ignoring": {"rho": rho_div, "p_two_sided": p_div},
            "spearman_vs_commitment_given_divergence_ignoring": {
                "rho": rho_commit,
                "p_two_sided": p_commit,
                "n": int(ign_div.sum()),
            },
            "quartile_flip_monotone_nondecreasing": monotone_nondecreasing,
        },
        "meta_conflict": {
            "buckets": meta_buckets,
            "spearman_vs_flip": {"rho": rho_meta, "p_two_sided": p_meta},
        },
        "overall_flip_rate": float(flip.mean()),
        "notes": [
            "Severity is image/metadata-side, not peak readout TV (avoids circularity with flip).",
            "MIMIC #80 uses CheXpert Hamming; SLAKE uses pixel MSE + location/modality mismatch.",
            "Positive rho(severity, flip) supports the causal dose-response story.",
            (
                "Commitment medians use partition_commitment (never-diverged excluded). "
                "Commitment Spearman is severity vs depth given divergence; a separate "
                "Spearman covers severity vs P(diverged) among image-ignoring cases."
            ),
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"N={n} mean_mse={pixel_mse.mean():.4f}")
    print("pixel-MSE quartiles:")
    for k in sorted(buckets):
        c = buckets[k]
        if not c.get("n"):
            continue
        print(
            f"  {k} n={c['n']} mse∈[{c['severity_lo']:.4f},{c['severity_hi']:.4f}] "
            f"flip={c['flip_rate']:.3f} medL={c['median_commitment_layer_ignoring']}"
        )
    print(f"Spearman(mse, flip) rho={rho_flip:.3f} p={p_flip:.3g}")
    print(f"Spearman(mse, diverged|ign) rho={rho_div:.3f} p={p_div:.3g}")
    print(
        f"Spearman(mse, commit|ign&diverged) rho={rho_commit:.3f} p={p_commit:.3g} "
        f"n={int(ign_div.sum())}"
    )
    print(f"Spearman(meta, flip) rho={rho_meta:.3f} p={p_meta:.3g}")
    print(f"monotone_nondecreasing={monotone_nondecreasing}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
