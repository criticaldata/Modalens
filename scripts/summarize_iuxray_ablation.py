#!/usr/bin/env python3
"""Report effect on IU X-Ray (NLM Open-i), the second paired image-report dataset (CPU only).

Reads the four driver outputs of ``slurm/75-iuxray-report-ablation.sh`` under
``$WORK/iuxray-ablation``: ``full_concordant.json``, ``full_discordant.json``,
``image_only_concordant.json``, ``image_only_discordant.json``. Each holds one row per trial, a
trial being one report's frontal image and one of the 13 finding-specific questions, with the
two-family logit readout, the token-family readout and the greedy generated answer under
"Answer with exactly Yes or No.".

Per readout: flip rate with the report (full concordant against full discordant) and without it
(image_only concordant against image_only discordant), the paired difference and ratio, and the
same per finding. Intervals are 95% percentile bootstraps over 2,000 draws that resample REPORTS
(the Open-i uid), since IU X-Ray has no patient identifier linking reports; a report contributes
13 trials, so this is the analogue of the paper's patient-clustered draw. No accuracy is scored:
IU carries no CheXpert labels, and the pairs file leaves ``answer`` empty.

    python scripts/summarize_iuxray_ablation.py --dir $WORK/iuxray-ablation \
        --out-dir results/iu-xray/<run> --slurm-jobs <id> --write-record
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_asked_finding_rescoring import PatientBoot, ROOT, WORK, ratio, stat, thousands  # noqa: E402
from summarize_cohort_sensitivity import flatten, sha256_file  # noqa: E402

READOUTS = {"readout": "lowercase first token", "family": "token family", "generated": "generated answer"}
CELLS = {"full_concordant": ("full", "concordant"), "full_discordant": ("full", "discordant"),
         "image_only_concordant": ("image_only", "concordant"), "image_only_discordant": ("image_only", "discordant")}


def load(d: Path):
    rows = {}
    ids = None
    inputs = []
    for cell, (arm, _) in CELLS.items():
        p = d / f"{cell}.json"
        inputs.append(p)
        payload = json.loads(p.read_text())
        per = payload["per_case"]
        cids = [r["case_id"] for r in per]
        if ids is None:
            ids = cids
        elif cids != ids:
            raise SystemExit(f"{p}: case order differs")
        rows[cell] = {
            "readout": np.array([r[arm] for r in per], dtype=object),
            "family": np.array([("yes" if r[f"{arm}_gen"]["p_yes_family"] >= r[f"{arm}_gen"]["p_no_family"] else "no") for r in per], dtype=object),
            "generated": np.array([r[f"{arm}_gen"]["gen_answer"] for r in per], dtype=object),
        }
        rows[cell]["meta"] = {"model": payload.get("model"), "revision": payload.get("revision"),
                              "answer_instruction": payload.get("answer_instruction"), "n": len(per)}
    uid = np.array([c.split("__")[0] for c in ids])
    finding = np.array([c.split("__")[1] for c in ids])
    return rows, ids, uid, finding, inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=WORK / "iuxray-ablation")
    ap.add_argument("--pairs", type=Path, default=WORK / "iu-xray" / "pairs" / "iuxray.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slurm-jobs", default="unknown")
    ap.add_argument("--hardware", default="NVIDIA H200 on mit_normal_gpu, one GPU, MIT ORCD")
    ap.add_argument("--license", default="", help="the collection's terms of use, as found with the data")
    ap.add_argument("--write-record", action="store_true")
    a = ap.parse_args()
    started = datetime.now(timezone.utc)
    rows, ids, uid, finding, inputs = load(a.dir)
    inputs.append(a.pairs)
    boot = PatientBoot(uid, a.n_boot, a.seed)
    n = len(ids)
    out = {"config": {"n_trials": n, "n_reports": int(len(np.unique(uid))), "n_findings": int(len(np.unique(finding))),
                      "n_boot": a.n_boot, "seed": a.seed, "cluster_unit": "Open-i report uid",
                      "units": {c: rows[c]["meta"] for c in CELLS}}, "readouts": {}, "per_finding": {}}
    unscore = {}
    for r in READOUTS:
        fp = rows["full_concordant"][r] != rows["full_discordant"][r]
        fa = rows["image_only_concordant"][r] != rows["image_only_discordant"][r]
        allm = np.ones(n, bool)
        pp, bp = ratio(boot, fp & allm, allm); pa, ba = ratio(boot, fa & allm, allm)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["readouts"][r] = {"label": READOUTS[r], "flip_present": stat(pp, bp), "flip_absent": stat(pa, ba),
                                  "difference": stat(pa - pp, ba - bp), "ratio": stat(pa / pp if pp else float("nan"), ba / bp),
                                  "n_flips_present": int(fp.sum()), "n_flips_absent": int(fa.sum())}
        if r == "generated":
            for c in CELLS:
                unscore[c] = int(sum(v not in ("yes", "no") for v in rows[c][r]))
            yes = {c: float(np.mean(rows[c][r] == "yes")) for c in CELLS}
            out["yes_rate_generated"] = yes
        out["per_finding"][r] = {}
        for f in sorted(set(finding)):
            m = finding == f
            pp, bp = ratio(boot, fp & m, m); pa, ba = ratio(boot, fa & m, m)
            out["per_finding"][r][f] = {"n": int(m.sum()), "flip_present": stat(pp, bp), "flip_absent": stat(pa, ba), "difference": stat(pa - pp, ba - bp)}
    out["unscoreable_generated"] = unscore
    g = out["readouts"]["generated"]
    out["headline"] = (f"IU X-Ray, MedGemma-27B, 13 finding-specific questions, {n} trials over {out['config']['n_reports']} reports: "
                       f"generated answer flips on {100*g['flip_present']['point']:.2f}% of substitutions with the report and "
                       f"{100*g['flip_absent']['point']:.2f}% without, a paired difference of {100*g['difference']['point']:.1f} points "
                       f"[{100*g['difference']['low']:.1f}, {100*g['difference']['high']:.1f}].")
    out["verdict"] = "The report effect replicates on IU X-Ray" if g["difference"]["low"] > 0 else "The report effect does not separate from zero on IU X-Ray"
    od = a.out_dir; (od / "metrics").mkdir(parents=True, exist_ok=True)
    (od / "metrics" / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    tex = ["% IU X-Ray report effect: Readout & Report present & Report absent & Difference & Ratio"]
    for r in READOUTS:
        e = out["readouts"][r]; f = lambda k: f"{100*e[k]['point']:.2f}\\% [{100*e[k]['low']:.2f}, {100*e[k]['high']:.2f}]"
        tex.append(f"{READOUTS[r].capitalize()} & {f('flip_present')} & {f('flip_absent')} & ${100*e['difference']['point']:+.1f}$ [{100*e['difference']['low']:.1f}, {100*e['difference']['high']:.1f}] & {e['ratio']['point']:.1f} \\\\")
    tex.append(""); tex.append("% per finding, generated answer: Finding & Report present & Report absent & Difference")
    for f_, e in out["per_finding"]["generated"].items():
        tex.append(f"{f_.replace('_', ' ').capitalize()} & {100*e['flip_present']['point']:.2f}\\% & {100*e['flip_absent']['point']:.2f}\\% & ${100*e['difference']['point']:+.1f}$ [{100*e['difference']['low']:.1f}, {100*e['difference']['high']:.1f}] \\\\")
    (od / "metrics" / "tables.tex").write_text("\n".join(tex) + "\n")
    print(out["headline"]); print("verdict:", out["verdict"]); print("\n".join(tex))
    if not a.write_record:
        return
    from runrecord import schema_errors
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-iuxray-report-ablation-{commit[:8]}-seed{a.seed}"
    final = od.parent / run_id; od.rename(final); od = final
    (od / "inputs.sha256").write_text("".join(f"{sha256_file(p)}  {p}\n" for p in inputs))
    task = ("Report effect on a second paired image-report dataset, the Indiana University chest X-ray collection (NLM Open-i): "
            "MedGemma-27B, arms full and image_only on the report's own frontal image and on a frontal image from a different "
            "report, the 13 finding-specific questions with 'Answer with exactly Yes or No.', greedy 8-token generation beside the "
            "two-family logit readout; flip rate with and without the report under three readouts, paired difference and ratio, "
            "per finding, 95% percentile bootstrap over 2,000 draws resampling reports. No labels and no accuracy.")
    env = ["# generated by scripts/summarize_iuxray_ablation.py --write-record", f"# {task}", f"# {a.hardware}", f"Python {sys.version.split()[0]}", f"numpy=={np.__version__}"]
    (od / "environment.txt").write_text("\n".join(env) + "\n")
    arts = [{"name": Path(rel).name, "path": rel, "sha256": sha256_file(od / rel), "size_bytes": (od / rel).stat().st_size, "committed": True}
            for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")]
    metrics = {"headline": out["headline"], "verdict": out["verdict"], "n_trials": n, "n_reports": out["config"]["n_reports"], "n_boot": a.n_boot, "seed": a.seed}
    for r, e in out["readouts"].items():
        for k in ("flip_present", "flip_absent", "difference", "ratio"):
            flatten(e[k], f"{r}_{k}", metrics)
    for c, v in unscore.items():
        metrics[f"unscoreable_generated_{c}"] = v
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}
    m = rows["full_concordant"]["meta"]
    rec = {"schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
           "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_commit": commit,
           "command": [f"sbatch slurm/75-iuxray-report-ablation.sh   # job {a.slurm_jobs}",
                       f"python scripts/summarize_iuxray_ablation.py --dir $WORK/iuxray-ablation --n-boot {a.n_boot} --seed {a.seed} --out-dir results/iu-xray/{run_id} --write-record"],
           "model": {"name": m.get("model") or "google/medgemma-27b-it", "revision": m.get("revision") or "unknown"},
           "method": {"readout": "forced_choice_argmax", "lens_checkpoint": None, "lens_checkpoint_sha256": None,
                      "prompt_version": ("image + 'Report: <findings and impression>\\n\\nQuestion: Does this chest X-ray show <finding>? "
                                         "Answer with exactly Yes or No.' (arm full) or image + 'Question: ...' (arm image_only); greedy 8 tokens"),
                      "answer_labels": ["yes", "no"]},
           "dataset": {"name": "iu-xray",
                       "source": ("Indiana University chest X-ray collection via NLM Open-i (NLMCXR_png.tgz, NLMCXR_reports.tgz), "
                                  "downloaded 2026-09-18 to $WORK/iu-xray; pairs $WORK/iu-xray/pairs/iuxray.json built by "
                                  "scripts/build_iuxray_pairs.py. Terms as found with the data: " + (a.license or "see the collection page")),
                       "manifest_sha256": sha256_file(a.pairs), "pairs_sha256": sha256_file(a.pairs),
                       "n_cases": out["config"]["n_reports"], "seed": a.seed,
                       "split_policy": ("every report with a frontal image and a non-empty findings-plus-impression text, capped as stated in the "
                                        "pairs file; the substitute is a frontal image from a different report chosen uniformly with seed 0 "
                                        "(the paper's random swap tier; IU has no same-patient longitudinal studies); no labels")},
           "environment": {"hardware": a.hardware, "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(od / "environment.txt")},
           "artifacts": arts, "metrics": metrics,
           "limitations": [
               "No CheXpert or other finding labels exist for IU X-Ray in this run, so no accuracy, balanced accuracy or label-changed split is scored; the flip rate does not need labels.",
               "Every substitute comes from a different report and, with no patient identifier in Open-i, almost certainly a different patient: this is the paper's random swap tier, the tier on which MIMIC-CXR flip rates are highest, so the absolute rates are not comparable to the MIMIC headline; the report effect (absent minus present) is the comparable quantity.",
               "Frontal images were selected by the Open-i filename convention (the first image of each report, suffix -1001) and checked by aspect ratio; laterals were excluded. A misclassified lateral would lower image sensitivity, not raise the report effect.",
               "The bootstrap resamples reports, the only grouping available; a patient with several reports would be split across draws.",
               "started_at and finished_at are the wall-clock window of this summarizer; the GPU passes ran under the SLURM job named in command.",
           ]}
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("record not schema-valid:\n  " + "\n  ".join(errs))
    (od / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    names = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text("\n".join(f"{sha256_file(od / nm)}  {nm}" for nm in names) + "\n")
    print("record", od, "0 schema errors")


if __name__ == "__main__":
    main()
