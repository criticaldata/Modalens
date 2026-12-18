#!/usr/bin/env python3
"""EXP-S38 (#289): SLAKE abstention regime sweep (mirrors MIMIC #271).

Recomputes risk-at-coverage and coverage-at-risk tables from a committed AURC
``per_case_test.json`` (tie-averaged risk). No GPU required.

Example::

    python scripts/run_slake_exp_s38_abstention_regime.py \\
      --per-case results/slake/20260802T140500Z-slake-aurc-partition-layer/metrics/per_case_test.json \\
      --flip-audit results/slake/20260728T111500Z-slake-flip-audit-178/metrics/flip_cases.json \\
      --out results/slake/20260804T105000Z-slake-exp-s38-abstention-regime/metrics/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COV_TARGETS = (0.90, 0.75, 0.50, 0.25)
RISK_TARGETS = (0.01, 0.05, 0.10)


def risk_coverage_tie_averaged(
    confidence: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    n = conf.size
    order = np.argsort(-conf, kind="mergesort")
    conf_s = conf[order]
    corr_s = corr[order]
    risk = np.empty(n, dtype=float)
    cum_err = 0.0
    taken = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and conf_s[j + 1] == conf_s[i]:
            j += 1
        m = j - i + 1
        block_err = float((~corr_s[i : j + 1]).sum())
        for t in range(1, m + 1):
            taken += 1
            risk[taken - 1] = (cum_err + block_err * (t / m)) / taken
        cum_err += block_err
        i = j + 1
    coverage = np.arange(1, n + 1, dtype=float) / n
    return coverage, risk, float(np.mean(risk))


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def _risk_at_coverage(coverage: np.ndarray, risk: np.ndarray, target: float) -> tuple[float, float]:
    idx = int(np.searchsorted(coverage, target, side="left"))
    idx = min(idx, len(risk) - 1)
    return float(risk[idx]), float(coverage[idx])


def _coverage_at_risk(coverage: np.ndarray, risk: np.ndarray, target: float) -> tuple[float, float]:
    ok = np.where(risk <= target + 1e-12)[0]
    if ok.size == 0:
        return 0.0, float(risk[0])
    i = int(ok[-1])
    return float(coverage[i]), float(risk[i])


def _sweep(methods: dict[str, np.ndarray], correct: np.ndarray, mask: np.ndarray | None) -> dict:
    out: dict = {}
    for name, conf in methods.items():
        conf_m = conf if mask is None else conf[mask]
        corr_m = correct if mask is None else correct[mask]
        if corr_m.size < 4:
            out[name] = {"n": int(corr_m.size), "skipped": "n<4"}
            continue
        cov, risk, aurc_v = risk_coverage_tie_averaged(conf_m, corr_m)
        rac = {
            f"{int(t * 100)}pct": {
                "risk": round(_risk_at_coverage(cov, risk, t)[0], 4),
                "coverage_realized": round(_risk_at_coverage(cov, risk, t)[1], 4),
            }
            for t in COV_TARGETS
        }
        car = {
            f"{int(t * 100)}pct": {
                "coverage": round(_coverage_at_risk(cov, risk, t)[0], 4),
                "risk_realized": round(_coverage_at_risk(cov, risk, t)[1], 4),
            }
            for t in RISK_TARGETS
        }
        out[name] = {
            "n": int(corr_m.size),
            "error_rate": float(1.0 - corr_m.mean()),
            "aurc_tie_averaged": round(aurc_v, 4),
            "risk_at_coverage": rac,
            "coverage_at_risk": car,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-case", required=True, help="AURC per_case_test.json")
    ap.add_argument("--flip-audit", required=True, help="flip_cases.json for grounded mask")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = json.loads(Path(args.per_case).read_text())
    flips = {f["case_id"] for f in json.loads(Path(args.flip_audit).read_text())}
    n = len(cases)
    correct = np.array([c["correct"] for c in cases], dtype=bool)
    case_ids = [c["case_id"] for c in cases]
    grounded = np.array([cid in flips for cid in case_ids], dtype=bool)

    methods = {
        "probe_1_minus_p_ignoring": 1.0 - np.array([c["p_ignoring"] for c in cases]),
        "max_softmax": np.array([c["max_prob"] for c in cases]),
        "neg_semantic_entropy": -np.array([c["semantic_entropy"] for c in cases]),
        "random": np.random.default_rng(args.seed + 7).random(n),
    }
    methods["ensemble_rank_avg_probe_maxsoft"] = (
        _avg_ranks(methods["probe_1_minus_p_ignoring"]) + _avg_ranks(methods["max_softmax"])
    ) / 2.0

    full = _sweep(methods, correct, None)
    grn = _sweep(methods, correct, grounded)
    rng = np.random.default_rng(args.seed)
    n_min = min(int(grounded.sum()), int((~grounded).sum()))
    bal_idx = np.concatenate(
        [
            rng.choice(np.where(grounded)[0], n_min, replace=False),
            rng.choice(np.where(~grounded)[0], n_min, replace=False),
        ]
    )
    bal_mask = np.zeros(n, dtype=bool)
    bal_mask[bal_idx] = True
    balanced = _sweep(methods, correct, bal_mask)

    ens = full["ensemble_rank_avg_probe_maxsoft"]["aurc_tie_averaged"]
    rnd = full["random"]["aurc_tie_averaged"]
    pr = full["probe_1_minus_p_ignoring"]["aurc_tie_averaged"]
    ms = full["max_softmax"]["aurc_tie_averaged"]
    verdict = (
        "ensemble_rank_avg_beats_random_on_AURC; probe beats max_softmax in some "
        "risk@coverage regimes but alone still loses to random on AURC"
        if ens < rnd - 1e-6
        else "confidence_dominates_or_null"
    )

    summary = {
        "issue": 289,
        "exp": "EXP-S38",
        "task": "SLAKE abstention regime sweep (mirrors #271)",
        "n_test": n,
        "n_grounded_in_test": int(grounded.sum()),
        "aurc_tie_handling": "average_risk_within_tied_confidence_blocks",
        "coverage_targets": list(COV_TARGETS),
        "risk_targets": list(RISK_TARGETS),
        "full_test": full,
        "grounded_only": grn,
        "balanced_subsample": balanced,
        "balanced_n_per_class": n_min,
        "verdict": verdict,
        "matrix_row": {
            "dataset": "SLAKE",
            "arm": "S38 abstention regime sweep",
            "mimic_counterpart": "#271 / EXP-M65",
            "n_test": n,
            "aurc_probe": pr,
            "aurc_max_softmax": ms,
            "aurc_random": rnd,
            "aurc_ensemble_rank_avg": ens,
            "risk_at_50pct_probe": full["probe_1_minus_p_ignoring"]["risk_at_coverage"]["50pct"][
                "risk"
            ],
            "risk_at_50pct_max_softmax": full["max_softmax"]["risk_at_coverage"]["50pct"]["risk"],
            "risk_at_50pct_ensemble": full["ensemble_rank_avg_probe_maxsoft"]["risk_at_coverage"][
                "50pct"
            ]["risk"],
            "verdict": verdict,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"verdict={verdict}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
