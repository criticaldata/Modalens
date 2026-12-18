#!/usr/bin/env python3
"""Primary estimate on the 13 finding-specific questions, from the instructed all-14 per-trial file (CPU only).

The composite No Finding question asks about any acute cardiopulmonary finding while its target counts
support devices and fracture, and on its own it carries a report effect twice the size of the rest. The
primary estimate therefore excludes it. This script recuts the committed per-trial outputs of the
instructed all-14 run (``20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0``) into three question
sets, the 13 finding-specific questions, the composite alone and all 14, under the three readouts
(lowercase first token, token family, generated answer): flip rate with and without the report, the
paired difference and the ratio, with 95% patient-clustered percentile intervals (2,000 draws, seed 0).
No model is run.

    python scripts/summarize_primary_13q.py --out-dir results/mimic-cxr/<run> --write-record
"""
from __future__ import annotations
import argparse, csv, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_cohort_sensitivity import sha256_file
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "mimic-cxr" / "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0"
READOUTS = {"readout": "lowercase first token", "family": "token family", "generated": "generated answer"}
SETS = {"real13": "13 finding-specific questions", "composite": "composite question alone", "all14": "all 14 questions"}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True); ap.add_argument("--write-record", action="store_true")
    a = ap.parse_args(); started = datetime.now(timezone.utc)
    src = SRC / "metrics" / "per_trial.csv"; rows = list(csv.DictReader(src.open()))
    pat = np.array([r["patient"] for r in rows]); find = np.array([r["finding"] for r in rows])
    uniq, inv = np.unique(pat, return_inverse=True); n = len(uniq)
    rng = np.random.default_rng(a.seed); W = np.empty((a.n_boot, n))
    for b in range(a.n_boot): W[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    masks = {"real13": find != "No Finding", "composite": find == "No Finding", "all14": np.ones(len(rows), bool)}
    def rate(mask, v):
        num = np.bincount(inv, weights=(v & mask).astype(float), minlength=n); den = np.bincount(inv, weights=mask.astype(float), minlength=n)
        return float((v & mask).sum() / mask.sum()), (W @ num) / (W @ den)
    out = {"source_record": SRC.name, "n_boot": a.n_boot, "seed": a.seed, "n_patients": int(n), "sets": {}}
    for s, m in masks.items():
        out["sets"][s] = {"label": SETS[s], "n_trials": int(m.sum()), "readouts": {}}
        for r, lab in READOUTS.items():
            fp = np.array([x[f"full_concordant_{r}"] != x[f"full_discordant_{r}"] for x in rows])
            fa = np.array([x[f"image_only_concordant_{r}"] != x[f"image_only_discordant_{r}"] for x in rows])
            pp, bp = rate(m, fp); pa, ba = rate(m, fa); d = ba - bp
            with np.errstate(divide="ignore", invalid="ignore"): rr = ba / bp
            out["sets"][s]["readouts"][r] = {
                "label": lab, "n_flips_present": int((fp & m).sum()), "n_flips_absent": int((fa & m).sum()),
                "flip_present": {"point": pp, "low": float(np.percentile(bp, 2.5)), "high": float(np.percentile(bp, 97.5))},
                "flip_absent": {"point": pa, "low": float(np.percentile(ba, 2.5)), "high": float(np.percentile(ba, 97.5))},
                "difference": {"point": pa - pp, "low": float(np.percentile(d, 2.5)), "high": float(np.percentile(d, 97.5))},
                "ratio": {"point": pa / pp if pp else float("nan"), "low": float(np.nanpercentile(rr, 2.5)), "high": float(np.nanpercentile(rr, 97.5))}}
    od = a.out_dir; (od / "metrics").mkdir(parents=True, exist_ok=True)
    (od / "metrics" / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    tex = []
    for s in ("real13", "composite", "all14"):
        tex.append(f"% {SETS[s]}, {out['sets'][s]['n_trials']} trials: Readout & present & absent & difference & ratio")
        for r in READOUTS:
            e = out["sets"][s]["readouts"][r]; f = lambda k: f"{100*e[k]['point']:.2f}\\% [{100*e[k]['low']:.2f}, {100*e[k]['high']:.2f}]"
            tex.append(f"{e['label'].capitalize()} & {f('flip_present')} & {f('flip_absent')} & ${100*e['difference']['point']:+.1f}$ [{100*e['difference']['low']:.1f}, {100*e['difference']['high']:.1f}] & {e['ratio']['point']:.1f} \\\\")
        tex.append("")
    (od / "metrics" / "tables.tex").write_text("\n".join(tex) + "\n"); print("\n".join(tex))
    if not a.write_record: return
    from runrecord import schema_errors
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-primary-13q-{commit[:8]}-seed{a.seed}"
    final = od.parent / run_id; od.rename(final); od = final
    (od / "inputs.sha256").write_text(f"{sha256_file(src)}  {src}\n")
    task = ("Primary estimate recut on the 13 finding-specific questions from the instructed all-14 per-trial outputs, MedGemma-27B, "
            "3,199 cases, 293 patients: flip rate with and without the report, paired difference and ratio under the lowercase, "
            "token-family and generated-answer readouts, for the 13 questions (41,587 trials), the composite alone (3,199) and all 14 "
            "(44,786), 95% patient-clustered percentile bootstrap, 2,000 draws, seed 0. CPU only.")
    env = ["# generated by scripts/summarize_primary_13q.py --write-record", f"# {task}", "# MIT ORCD login node, CPU only", f"Python {sys.version.split()[0]}", f"numpy=={np.__version__}"]
    (od / "environment.txt").write_text("\n".join(env) + "\n")
    ref = json.loads((SRC / "run.json").read_text())
    arts = [{"name": Path(rel).name, "path": rel, "sha256": sha256_file(od / rel), "size_bytes": (od / rel).stat().st_size, "committed": True}
            for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")]
    metrics = {"n_patients": int(n), "n_boot": a.n_boot, "seed": a.seed}
    for s, v in out["sets"].items():
        metrics[f"{s}_n_trials"] = v["n_trials"]
        for r, e in v["readouts"].items():
            for k in ("flip_present", "flip_absent", "difference", "ratio"):
                metrics[f"{s}_{r}_{k}"] = e[k]["point"]; metrics[f"{s}_{r}_{k}_ci95_low"] = e[k]["low"]; metrics[f"{s}_{r}_{k}_ci95_high"] = e[k]["high"]
    rec = {"schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
           "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_commit": commit, "command": [f"python scripts/summarize_primary_13q.py --n-boot {a.n_boot} --seed {a.seed} --out-dir results/mimic-cxr/{run_id} --write-record"],
           "model": ref["model"], "method": ref["method"], "dataset": ref["dataset"],
           "environment": {"hardware": "MIT ORCD login node, CPU only, no SLURM allocation", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(od / "environment.txt")},
           "artifacts": arts, "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))},
           "limitations": ["CPU recut of the committed instructed all-14 record's per_trial.csv; no model was run. Flip counts are exact; only the intervals depend on the bootstrap draws.",
                           "The 13-question set became the primary estimate on 2026-09-17 after two external reviews; the composite question's wording does not match its target and it carries a report effect twice the size of the finding-specific questions, so it is reported as a robustness check.",
                           "The model, method and dataset blocks are copied from the source record."]}
    errs = schema_errors(rec)
    if errs: raise SystemExit("record not schema-valid:\n  " + "\n  ".join(errs))
    (od / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    names = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text("\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in names) + "\n")
    print("record", od, "0 schema errors")
if __name__ == "__main__": main()
