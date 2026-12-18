#!/usr/bin/env python3
"""Cross-model prespecified set, rescored on the asked finding's own label (review 9, item 6).

``analyze_family_prespecified.py`` takes the substitute study's label from the pairs record's
``discordant_answer``, the coarse flag that tracks the substitute's whole positive set; every other
label-changed count in the paper uses the asked finding's own CheXpert value on both studies. On the
six prespecified findings the coarse flag changes on 9,531 trials and the asked finding's label on
6,610, which is why Table 13 could report more changes on six findings than Appendix G on thirteen.
This wrapper reruns the same analysis with ``sub`` replaced by the asked finding's substitute label,
joined from the manifests through ``summarize_asked_finding_rescoring.load_labels``, and leaves the
original script untouched so the committed coarse-flag records stay reproducible. Flip rates and the
original-image balanced accuracy do not depend on the substitute label and must not move.

    python scripts/analyze_family_prespecified_asked.py --out-dir results/mimic-cxr/<run> --write-record
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_family_prespecified as base
from summarize_asked_finding_rescoring import FINDINGS as FULL, ROOT, WORK as W0, load_labels
from summarize_cohort_sensitivity import sha256_file

def asked_labels(split="test", limit=3199):
    t, ids, inputs = load_labels(split, limit)
    slug_of = {k: slug for k, (slug, _) in enumerate(FULL)}
    lab = {}
    for k, pair, yc, yd in zip(t["finding"], t["pair"], t["y_c"], t["y_d"]):
        lab[(slug_of[int(k)], ids[int(pair)])] = ("yes" if yc else "no", "yes" if yd else "no")
    return lab, inputs

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(base.MODELS)); ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--write-record", action="store_true")
    a = ap.parse_args(); started = datetime.now(timezone.utc)
    lab, inputs = asked_labels()
    missing = [f for f in base.FINDINGS if not any(k[0] == f for k in lab)]
    if missing: raise SystemExit(f"findings not in the label table: {missing}")
    orig_load = base.load_model
    def load_asked(slug):
        rows = orig_load(slug)
        for (f, cid), d in rows.items():
            yc, yd = lab[(f, cid)]
            if d["src"] != yc: raise SystemExit(f"{slug} {f} {cid}: pairs answer {d['src']} disagrees with the asked label {yc}")
            d["sub_coarse"] = d["sub"]; d["sub"] = yd
        return rows
    base.load_model = load_asked
    out = {}
    for slug in a.models:
        r = base.analyse(slug, a.n_boot, a.seed); r["label_definition"] = "asked finding's own CheXpert value on the source and the substitute study, yes iff 1.0"
        out[slug] = r
        for p in (base.WORK / slug).glob("*/cell_*.json"): inputs.append(p)
        print(f"{r['model']}: n={r['n_trials']} label-changed={r['n_label_changed']} | sub balanced {r['image_only_substitute_balanced']:.3f} "
              f"[{r['image_only_substitute_balanced_ci95'][0]:.3f}, {r['image_only_substitute_balanced_ci95'][1]:.3f}] | follows sub label: no report "
              f"{100*r['changed_pairs_follow_substitute_label_no_report']:.2f}% with report {100*r['changed_pairs_follow_substitute_label_with_report']:.2f}% | "
              f"flip {100*r['flip_present']:.2f}/{100*r['flip_absent']:.2f} effect {100*r['report_effect']:+.1f}")
    od = a.out_dir; (od / "metrics").mkdir(parents=True, exist_ok=True)
    (od / "metrics" / "family_prespecified_asked.json").write_text(json.dumps(out, indent=1) + "\n")
    if not a.write_record: return
    from runrecord import schema_errors
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-family-prespecified-askedlabel-{commit[:8]}-seed{a.seed}"
    final = od.parent / run_id; od.rename(final); od = final
    seen = set(); uniq = [p for p in inputs if not (p in seen or seen.add(p))]
    (od / "inputs.sha256").write_text("".join(f"{sha256_file(p)}  {p}\n" for p in uniq))
    task = ("Cross-model prespecified six-finding set (Qwen3.5-9B, Qwen3.5-27B, LLaVA-NeXT on Mistral-7B; 19,194 trials per model, "
            "293 patients) rescored on the asked finding's own CheXpert label for the substitute study instead of the pairs record's coarse "
            "discordant_answer flag: label-changed count, image-only balanced accuracy on the substitute image, and the share of "
            "label-changed pairs whose answer follows the substitute's label, with and without the report. Flip rates and the "
            "original-image balanced accuracy are unchanged by construction and are recomputed as a check.")
    env = [f"# generated by scripts/analyze_family_prespecified_asked.py --write-record", f"# {task}", "# MIT ORCD login node, CPU only", f"Python {sys.version.split()[0]}"]
    for n in ("numpy", "jsonschema"):
        try: env.append(f"{n}=={__import__(n).__version__}")
        except Exception: env.append(f"# {n} unavailable")
    (od / "environment.txt").write_text("\n".join(env) + "\n")
    arts = [{"name": Path(rel).name, "path": rel, "sha256": sha256_file(od / rel), "size_bytes": (od / rel).stat().st_size, "committed": True}
            for rel in ("metrics/family_prespecified_asked.json", "inputs.sha256", "environment.txt")]
    metrics = {"n_trials": out[a.models[0]]["n_trials"], "n_patients": out[a.models[0]]["n_patients"], "n_label_changed_asked": out[a.models[0]]["n_label_changed"], "n_boot": a.n_boot, "seed": a.seed}
    for slug, r in out.items():
        k = slug.replace("-", "_")
        for key in ("flip_present", "flip_absent", "report_effect", "image_only_original_balanced", "image_only_substitute_balanced",
                    "changed_pairs_follow_substitute_label_no_report", "changed_pairs_follow_substitute_label_with_report"):
            metrics[f"{k}_{key}"] = r[key]; metrics[f"{k}_{key}_ci95_low"], metrics[f"{k}_{key}_ci95_high"] = r[f"{key}_ci95"]
    ref = json.loads((ROOT / "results" / "mimic-cxr" / "20260909T011348Z-mimic-familyprespecqwen359b-df12aa68-seed0" / "run.json").read_text())
    rec = {"schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
           "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_commit": commit, "command": ["python scripts/analyze_family_prespecified_asked.py --n-boot %d --seed %d --out-dir results/mimic-cxr/%s --write-record" % (a.n_boot, a.seed, run_id)],
           "model": ref["model"], "method": ref["method"], "dataset": dict(ref["dataset"], split_policy=ref["dataset"].get("split_policy", "") + " Substitute label: the asked finding's own CheXpert value, joined from the per-finding manifests."),
           "environment": {"hardware": "MIT ORCD login node, CPU only, no SLURM allocation", "gpu_ids": [], "capture_file": "environment.txt", "capture_sha256": sha256_file(od / "environment.txt")},
           "artifacts": arts, "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))},
           "limitations": ["CPU rescoring of the three committed prespecified-set records' per-case outputs; no model was run. The only change is the substitute study's label: the asked finding's CheXpert value instead of the pairs record's coarse discordant_answer flag, which over-counts label changes (9,531 against 6,610 on these six findings).",
                           "The schema carries one model block; it is copied from the Qwen3.5-9B record. All three models are keyed by slug in metrics.",
                           "All intervals share the same 2,000 patient-resampled draws (seed 0)."]}
    errs = schema_errors(rec)
    if errs: raise SystemExit("record not schema-valid:\n  " + "\n  ".join(errs))
    (od / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    names = ("environment.txt", "inputs.sha256", "metrics/family_prespecified_asked.json", "run.json")
    (od / "checksums.sha256").write_text("\n".join(f"{sha256_file(od / n)}  {n}" for n in names) + "\n")
    print("record", od, "0 schema errors")
if __name__ == "__main__": main()
