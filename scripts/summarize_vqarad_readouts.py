#!/usr/bin/env python3
"""Summarize a VQA-RAD ReadoutStore and optionally compare to a baseline summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modalens.cache import ReadoutStore


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def summarize(store: ReadoutStore, pairs: list[dict] | None = None) -> dict:
    labels = list(store.answer_labels or ["yes", "no"])
    label_to_idx = {label: i for i, label in enumerate(labels)}
    conc = store.concordant  # (N, L, A)
    disc = store.discordant
    n, _n_layers, _ = conc.shape
    conc_pred = conc[:, -1, :].argmax(axis=-1)
    disc_pred = disc[:, -1, :].argmax(axis=-1)
    flips = int(np.sum(conc_pred != disc_pred))

    conc_p = _softmax(conc[:, -1, :], axis=-1)
    disc_p = _softmax(disc[:, -1, :], axis=-1)
    tv = 0.5 * np.abs(conc_p - disc_p).sum(axis=-1)

    conc_all = _softmax(conc, axis=-1)
    disc_all = _softmax(disc, axis=-1)
    tv_layers = 0.5 * np.abs(conc_all - disc_all).sum(axis=-1)  # (N, L)
    peak = tv_layers.argmax(axis=-1)

    summary = {
        "cases": n,
        "readout_shape": list(conc.shape),
        "residual_shape": None
        if store.all_layer_residual is None
        else list(store.all_layer_residual.shape),
        "readout_method": store.readout_method,
        "model": store.model_name,
        "model_revision": store.model_revision,
        "answer_labels": labels,
        "prediction_flip_rate": flips / n,
        "n_flips": flips,
        "mean_final_tv_divergence": float(tv.mean()),
        "median_final_tv_divergence": float(np.median(tv)),
        "mean_peak_divergence_layer": float(peak.mean()),
        "label_to_idx": label_to_idx,
    }

    if pairs is not None:
        if len(pairs) != n:
            raise ValueError(f"pairs length {len(pairs)} != store cases {n}")
        # Discordant expected answer is the opposite binary label for our VQA-RAD pairs.
        yes, no = label_to_idx["yes"], label_to_idx["no"]
        conc_true = np.array([label_to_idx[str(p["label"]).lower()] for p in pairs])
        disc_true = np.array([no if t == yes else yes for t in conc_true])
        summary["concordant_accuracy"] = float(np.mean(conc_pred == conc_true))
        summary["discordant_accuracy"] = float(np.mean(disc_pred == disc_true))
        flipped = conc_pred != disc_pred
        summary["flipped_correct_both"] = int(
            np.sum(flipped & (conc_pred == conc_true) & (disc_pred == disc_true))
        )
        summary["flipped_wrong_both"] = int(
            np.sum(flipped & (conc_pred != conc_true) & (disc_pred != disc_true))
        )
        summary["no_flip"] = int(np.sum(~flipped))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=None)
    parser.add_argument("--baseline-summary", type=Path, default=None)
    args = parser.parse_args()

    store = ReadoutStore.load(args.store)
    pairs = json.loads(args.pairs.read_text()) if args.pairs is not None else None
    summary = summarize(store, pairs=pairs)
    if args.baseline_summary is not None:
        baseline = json.loads(args.baseline_summary.read_text())
        summary["baseline_comparison"] = {
            "baseline_readout_method": baseline.get("readout_method"),
            "baseline_prediction_flip_rate": baseline.get("prediction_flip_rate"),
            "tuned_prediction_flip_rate": summary["prediction_flip_rate"],
            "baseline_concordant_accuracy": baseline.get("concordant_accuracy"),
            "tuned_concordant_accuracy": summary.get("concordant_accuracy"),
            "baseline_discordant_accuracy": baseline.get("discordant_accuracy"),
            "tuned_discordant_accuracy": summary.get("discordant_accuracy"),
            "baseline_mean_final_tv_divergence": baseline.get("mean_final_tv_divergence"),
            "tuned_mean_final_tv_divergence": summary["mean_final_tv_divergence"],
            "baseline_mean_peak_divergence_layer": baseline.get("mean_peak_divergence_layer"),
            "tuned_mean_peak_divergence_layer": summary["mean_peak_divergence_layer"],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
