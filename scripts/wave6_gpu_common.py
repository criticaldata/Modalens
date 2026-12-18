#!/usr/bin/env python3
"""Shared helpers for Wave 6 GPU hardening scripts (RFC-8259 JSON, bootstrap CIs, run records)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scripts.check_run_records import schema_errors
from scripts.run_second_family import assert_no_raw_mimic_ids

ROOT = Path(__file__).resolve().parents[1]

BAD_NODES = "node3101,node3300,node4301,node4500,node4602,node5201,node5702-c1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats to strict RFC-8259 values."""
    if obj is None or isinstance(obj, (bool, str)):
        if isinstance(obj, str):
            return obj.replace("\u2014", " - ")
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return str(obj)


def write_strict_json(path: Path, payload: Any, *, context: str, check_mimic: bool = True) -> None:
    clean = sanitize_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    if "\u2014" in text:
        raise ValueError(f"Em dash leaked into {context}")
    if check_mimic:
        assert_no_raw_mimic_ids(text, context=context)
    # Double-check RFC-8259 round-trip with strict parse_constant
    def _reject(c: str):
        raise ValueError(f"Non-RFC-8259 constant {c!r} in {context}")

    json.loads(text, parse_constant=_reject)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def scrub_text(text: str) -> str:
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    return re.sub(r"\b[ps]?\d{5,}\b", "[NUM]", text).strip()


def boot_cluster_mean(
    vals: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    vals = np.asarray(vals, dtype=np.float64)
    clusters = np.asarray(clusters)
    mask = np.isfinite(vals)
    vals = vals[mask]
    clusters = clusters[mask]
    n = int(vals.size)
    if n == 0:
        return {"point": None, "ci95_low": None, "ci95_high": None, "n": 0, "n_clusters": 0}
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = int(uniq.size)
    c_sum = np.bincount(inv, weights=vals, minlength=n_c)
    c_cnt = np.bincount(inv, minlength=n_c).astype(np.float64)
    pt = float(vals.mean())
    if n_c < 2:
        return {"point": pt, "ci95_low": pt, "ci95_high": pt, "n": n, "n_clusters": n_c}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    bs_sum = c_sum[idx].sum(axis=1)
    bs_cnt = c_cnt[idx].sum(axis=1)
    bs = bs_sum / np.maximum(bs_cnt, 1.0)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "point": pt,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n": n,
        "n_clusters": n_c,
    }


def boot_cluster_bal_acc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cl = np.asarray(clusters)
    valid = (yt >= 0) & (yp >= 0)
    yt, yp, cl = yt[valid], yp[valid], cl[valid]
    n = int(yt.size)
    if n == 0:
        return {"point": None, "ci95_low": None, "ci95_high": None, "n": 0, "n_clusters": 0}

    def _ba(t: np.ndarray, p: np.ndarray) -> float | None:
        pos = t == 1
        neg = t == 0
        if not pos.any() or not neg.any():
            return None
        return 0.5 * (float((p[pos] == 1).mean()) + float((p[neg] == 0).mean()))

    pt = _ba(yt, yp)
    uniq, inv = np.unique(cl, return_inverse=True)
    n_c = int(uniq.size)
    if pt is None or n_c < 2:
        return {"point": pt, "ci95_low": pt, "ci95_high": pt, "n": n, "n_clusters": n_c}

    tp_c = np.bincount(inv, weights=((yt == 1) & (yp == 1)).astype(np.float64), minlength=n_c)
    p_c = np.bincount(inv, weights=(yt == 1).astype(np.float64), minlength=n_c)
    tn_c = np.bincount(inv, weights=((yt == 0) & (yp == 0)).astype(np.float64), minlength=n_c)
    n_c_arr = np.bincount(inv, weights=(yt == 0).astype(np.float64), minlength=n_c)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    tp_b = tp_c[idx].sum(axis=1)
    p_b = p_c[idx].sum(axis=1)
    tn_b = tn_c[idx].sum(axis=1)
    n_b = n_c_arr[idx].sum(axis=1)
    ok = (p_b > 0) & (n_b > 0)
    if not ok.any():
        return {"point": pt, "ci95_low": pt, "ci95_high": pt, "n": n, "n_clusters": n_c}
    bs = 0.5 * (tp_b[ok] / p_b[ok] + tn_b[ok] / n_b[ok])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "point": float(pt),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n": n,
        "n_clusters": n_c,
    }


def git_head() -> tuple[str, str]:
    full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return full, full[:8]


def write_schema_valid_record(
    *,
    dataset_subdir: str,
    slug: str,
    task: str,
    command: list[str],
    model_name: str,
    model_revision: str,
    readout: str,
    prompt_version: str,
    answer_labels: list[str],
    dataset_name: str,
    dataset_source: str,
    manifest_sha256: str,
    pairs_sha256: str,
    n_cases: int,
    seed: int,
    split_policy: str,
    hardware_note: str,
    summary_payload: dict[str, Any],
    tables_tex: str,
    top_metrics: dict[str, Any],
    limitations: list[str],
    input_files: list[Path] | None = None,
    started_at: datetime | None = None,
) -> Path:
    now = datetime.now(timezone.utc)
    started = started_at or now
    commit_full, commit_short = git_head()
    ts = now.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{ts}-{slug}-{commit_short}-seed{seed}"
    rec_dir = ROOT / "results" / dataset_subdir / run_id
    metrics_dir = rec_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_path = metrics_dir / "summary.json"
    write_strict_json(summary_path, summary_payload, context=f"{run_id}:summary.json")

    tex_clean = tables_tex.replace("\u2014", " - ").replace("\u2013", "-")
    assert_no_raw_mimic_ids(tex_clean, context=f"{run_id}:tables.tex")
    tex_path = metrics_dir / "tables.tex"
    tex_path.write_text(tex_clean, encoding="utf-8")

    # inputs.sha256
    in_lines = []
    for p in input_files or []:
        if p.is_file():
            rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name
            in_lines.append(f"{sha256_file(p)}  {rel}")
    inputs_path = rec_dir / "inputs.sha256"
    inputs_path.write_text("\n".join(in_lines) + ("\n" if in_lines else ""), encoding="utf-8")

    # environment.txt
    env_lines = [
        f"timestamp_utc: {now.strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"git_commit: {commit_full}",
        f"python: {sys.version.split()[0]}",
        f"hardware: {hardware_note}",
    ]
    for mod in ("torch", "transformers", "peft", "numpy", "scipy"):
        try:
            m = __import__(mod)
            env_lines.append(f"{mod}: {getattr(m, '__version__', 'unknown')}")
        except ImportError:
            continue
    env_path = rec_dir / "environment.txt"
    env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    artifacts = []
    for name, rel_path in [
        ("summary.json", "metrics/summary.json"),
        ("tables.tex", "metrics/tables.tex"),
        ("inputs.sha256", "inputs.sha256"),
        ("environment.txt", "environment.txt"),
    ]:
        ap = rec_dir / rel_path
        artifacts.append(
            {
                "name": name,
                "path": rel_path,
                "sha256": sha256_file(ap),
                "size_bytes": ap.stat().st_size,
                "committed": True,
            }
        )

    run_doc = sanitize_json(
        {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": task,
            "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "finished_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": commit_full,
            "command": command,
            "model": {"name": model_name, "revision": model_revision},
            "method": {
                "readout": readout,
                "prompt_version": prompt_version,
                "answer_labels": answer_labels,
            },
            "dataset": {
                "name": dataset_name,
                "source": dataset_source,
                "manifest_sha256": manifest_sha256,
                "pairs_sha256": pairs_sha256,
                "n_cases": int(n_cases),
                "seed": int(seed),
                "split_policy": split_policy,
            },
            "environment": {
                "hardware": hardware_note,
                "gpu_ids": [0],
                "capture_file": "environment.txt",
                "capture_sha256": sha256_file(env_path),
            },
            "artifacts": artifacts,
            "metrics": top_metrics,
            "limitations": limitations,
        }
    )

    errs = schema_errors(run_doc)
    if errs:
        raise ValueError(f"Schema validation failed for {run_id}: {errs}")

    run_path = rec_dir / "run.json"
    write_strict_json(run_path, run_doc, context=f"{run_id}:run.json")
    print(f"[wave6] Wrote schema-valid record: {rec_dir}", flush=True)
    return rec_dir
