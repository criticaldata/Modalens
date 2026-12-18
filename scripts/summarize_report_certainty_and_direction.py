#!/usr/bin/env python3
"""Report certainty and direction of disagreement on the MIMIC-CXR all-14 image swap (CPU only).

The eighth review (clinical, 2026-09-17) asked two questions the paper's tables do not answer.

1. Does the image matter more when the report hedges? The paper reads a CheXpert uncertain
   value as negative and varies that policy only for the label-changed contrast. Here every
   one of the 44,786 all-14 trials is grouped by the raw CheXpert status of the ASKED finding
   in the report the model reads (the source study): certain positive (1.0), certain negative
   (0.0), hedged (-1.0, the labeler's uncertain class: "cannot be excluded", "possible", "may
   represent"), or not mentioned (blank). Per group, model and condition: the flip rate, the
   report effect (absent minus present), the share answered yes on each image, the share of
   trials whose answer with the report equals the answer without it (anchoring), and the
   agreement with the substitute study's label. The contrast the clinician predicted, hedged
   with the report against the report-absent condition, is reported as a paired difference.
2. When the two labels disagree, which way? The 9,347 label-changed trials split by direction:
   report positive with the substitute study negative (the finding resolved), against report
   negative with the substitute study positive (a finding the report omits, where a silent
   answer is a miss). Per direction, model and condition: the flip rate, the share answered yes
   on the substitute, the share that follows the substitute study's label (the answer a reader
   of the image would give) and the share that follows the report, with the correctness
   transitions. The omitted-finding direction is split further by the report's status on that
   finding (negative, hedged, not mentioned), the resolved direction by the substitute study's.

Everything is read from the cached stores behind the committed all-14 records through
``scripts/summarize_asked_finding_rescoring.py`` (labels, predictions, patient bootstrap), so
the pooled flip rates and the label-changed transition table are recomputed and compared with
that record before anything is written. No model is run. Labels stay report-derived: the
"image" side of every direction is the substitute study's own report label, so this measures
whether the model's answer moves with the image, not whether the image label is right.

Usage::

    python scripts/summarize_report_certainty_and_direction.py \
        --out-dir results/mimic-cxr/<run> --write-record
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize_asked_finding_rescoring import (  # noqa: E402
    CONDITIONS, FINDINGS, MODELS, NO_FINDING_INDEX, ROOT, WORK, PatientBoot, load_labels,
    load_predictions, ratio, stat, thousands,
)
from summarize_cohort_sensitivity import flatten, sha256_file  # noqa: E402

RESCORING_RECORD = "20260905T235737Z-mimic-cxr-asked-finding-rescoring-38b117a6-seed0"
QSETS = {"all14": "all 14 questions",
         "real13": "the 13 finding-specific questions, the composite No Finding question excluded"}
STATUS_GROUPS = {
    "certain_positive": ("pos",),
    "certain_negative": ("neg",),
    "certain": ("pos", "neg"),
    "hedged": ("unc",),
    "not_mentioned": ("blank",),
}
STATUS_LABEL = {"certain_positive": "Certain, positive", "certain_negative": "Certain, negative",
                "certain": "Certain (either)", "hedged": "Hedged (CheXpert uncertain)",
                "not_mentioned": "Not mentioned"}
DIRECTIONS = {
    "report_positive_image_negative": (True, False),
    "report_negative_image_positive": (False, True),
}
DIRECTION_LABEL = {"report_positive_image_negative": "Report positive, substitute negative (resolved)",
                   "report_negative_image_positive": "Report negative, substitute positive (omitted)"}
RAW_STATUS_LABEL = {"neg": "certain negative", "unc": "hedged", "blank": "not mentioned",
                    "pos": "certain positive"}
COND_LABEL = {"present": "present", "absent": "absent"}
MEASURES = ("flip_rate", "yes_on_original", "yes_on_substitute", "follows_substitute_label",
            "follows_report_label_on_substitute", "correct_on_original")


# ----------------------------------------------------------------------------- scoring

def block(t: dict, pred: dict, mask: np.ndarray, boot: PatientBoot) -> dict:
    """Every statistic for one model on the trials in ``mask``, both conditions, with the
    paired report effects and the anchoring shares."""
    out: dict = {"n": int(mask.sum()), "conditions": {}}
    vecs: dict = {}
    if out["n"] == 0:
        return out
    for cond in CONDITIONS:
        pc, pd_ = pred[f"pc_yes_{cond}"], pred[f"pd_yes_{cond}"]
        ok_c, ok_d = pc == t["y_c"], pd_ == t["y_d"]
        indicators = {
            "flip_rate": pc != pd_,
            "yes_on_original": pc,
            "yes_on_substitute": pd_,
            "follows_substitute_label": ok_d,
            "follows_report_label_on_substitute": pd_ == t["y_c"],
            "correct_on_original": ok_c,
        }
        d: dict = {}
        for name, ind in indicators.items():
            p, v = ratio(boot, ind & mask, mask)
            d[name] = stat(p, v)
            vecs[(cond, name)] = v
        d["transitions"] = {
            "correct_to_correct": int((mask & ok_c & ok_d).sum()),
            "correct_to_wrong": int((mask & ok_c & ~ok_d).sum()),
            "wrong_to_correct": int((mask & ~ok_c & ok_d).sum()),
            "wrong_to_wrong": int((mask & ~ok_c & ~ok_d).sum()),
            "total": int(mask.sum()),
        }
        out["conditions"][cond] = d
    for side, key in (("original", "pc"), ("substitute", "pd")):
        same = pred[f"{key}_yes_present"] == pred[f"{key}_yes_absent"]
        p, v = ratio(boot, same & mask, mask)
        out[f"same_answer_with_and_without_report_{side}"] = stat(p, v)
    for name in ("flip_rate", "follows_substitute_label", "yes_on_substitute", "yes_on_original"):
        pa = out["conditions"]["absent"][name]["point"]
        pp = out["conditions"]["present"][name]["point"]
        va, vp = vecs[("absent", name)], vecs[("present", name)]
        out[f"report_effect_{name}_absent_minus_present"] = stat(pa - pp, va - vp)
    pa, pp = out["conditions"]["absent"]["flip_rate"]["point"], out["conditions"]["present"]["flip_rate"]["point"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["report_effect_flip_ratio_absent_over_present"] = stat(
            pa / pp if pp else float("nan"), vecs[("absent", "flip_rate")] / vecs[("present", "flip_rate")])
    out["_vecs"] = vecs
    return out


def strip_vecs(d):
    if isinstance(d, dict):
        return {k: strip_vecs(v) for k, v in d.items() if k != "_vecs"}
    if isinstance(d, list):
        return [strip_vecs(v) for v in d]
    return d


def contrast(a: dict, b: dict, cond_a: str, cond_b: str, name: str) -> dict:
    """``a[cond_a][name] - b[cond_b][name]`` as a paired patient-bootstrap statistic."""
    pa = a["conditions"][cond_a][name]["point"]
    pb = b["conditions"][cond_b][name]["point"]
    return stat(pa - pb, a["_vecs"][(cond_a, name)] - b["_vecs"][(cond_b, name)])


def certainty_analysis(t: dict, pred: dict, qmask: np.ndarray, boot: PatientBoot) -> dict:
    groups: dict = {}
    for g, statuses in STATUS_GROUPS.items():
        gm = qmask & np.isin(t["status_src"], statuses)
        groups[g] = block(t, pred, gm, boot)
    contrasts: dict = {}
    if groups["hedged"]["n"] and groups["certain"]["n"]:
        h, c, nm = groups["hedged"], groups["certain"], groups["not_mentioned"]
        contrasts["hedged_minus_certain_flip_rate_report_present"] = contrast(h, c, "present", "present", "flip_rate")
        contrasts["hedged_minus_certain_flip_rate_report_absent"] = contrast(h, c, "absent", "absent", "flip_rate")
        contrasts["hedged_present_minus_hedged_absent_flip_rate"] = contrast(h, h, "present", "absent", "flip_rate")
        contrasts["hedged_present_minus_certain_absent_flip_rate"] = contrast(h, c, "present", "absent", "flip_rate")
        contrasts["hedged_yes_on_original_present_minus_absent"] = contrast(h, h, "present", "absent", "yes_on_original")
        contrasts["hedged_follows_substitute_label_present_minus_absent"] = contrast(
            h, h, "present", "absent", "follows_substitute_label")
        contrasts["hedged_minus_not_mentioned_flip_rate_report_present"] = contrast(h, nm, "present", "present", "flip_rate")
        contrasts["not_mentioned_minus_certain_flip_rate_report_present"] = contrast(nm, c, "present", "present", "flip_rate")
    return {"groups": groups, "contrasts": contrasts}


def direction_analysis(t: dict, pred: dict, qmask: np.ndarray, boot: PatientBoot) -> dict:
    changed = t["y_c"] != t["y_d"]
    out: dict = {"n_label_changed": int((qmask & changed).sum()), "directions": {}, "by_report_status": {},
                 "by_substitute_status": {}, "contrasts": {}}
    for d, (yc, yd) in DIRECTIONS.items():
        dm = qmask & (t["y_c"] == yc) & (t["y_d"] == yd)
        out["directions"][d] = block(t, pred, dm, boot)
    omitted = qmask & ~t["y_c"] & t["y_d"]
    for s in ("neg", "unc", "blank"):
        out["by_report_status"][s] = block(t, pred, omitted & (t["status_src"] == s), boot)
    resolved = qmask & t["y_c"] & ~t["y_d"]
    for s in ("neg", "unc", "blank"):
        out["by_substitute_status"][s] = block(t, pred, resolved & (t["status_sub"] == s), boot)
    r, o = out["directions"]["report_positive_image_negative"], out["directions"]["report_negative_image_positive"]
    if r["n"] and o["n"]:
        out["contrasts"]["omitted_minus_resolved_flip_rate_report_present"] = contrast(o, r, "present", "present", "flip_rate")
        out["contrasts"]["omitted_minus_resolved_follows_substitute_label_report_present"] = contrast(
            o, r, "present", "present", "follows_substitute_label")
        out["contrasts"]["omitted_minus_resolved_follows_substitute_label_report_absent"] = contrast(
            o, r, "absent", "absent", "follows_substitute_label")
    return out


# ----------------------------------------------------------------------------- checks

def reproduction_checks(models: dict, n_pairs: int) -> list[dict]:
    """Pooled flip rates and the label-changed transition rows must equal the committed
    asked-finding rescoring record; the directions must partition the label-changed trials."""
    ref_p = ROOT / "results" / "mimic-cxr" / RESCORING_RECORD / "metrics" / "summary.json"
    ref = json.loads(ref_p.read_text())
    checks = []
    for m in MODELS:
        for cond in CONDITIONS:
            for q in QSETS:
                rec = ref["models"][m]["conditions"][cond][q]
                ours = models[m][q]["pooled"]["conditions"][cond]
                checks.append({"check": f"{m} {cond} {q} pooled flip rate equals the rescoring record",
                               "record": rec["stats"]["flip_rate_all"]["point"],
                               "ours": ours["flip_rate"]["point"],
                               "passed": abs(rec["stats"]["flip_rate_all"]["point"] - ours["flip_rate"]["point"]) < 1e-9})
                dirs = models[m][q]["direction"]["directions"]
                for key in ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong", "total"):
                    summed = sum(dirs[d]["conditions"][cond]["transitions"][key] for d in DIRECTIONS)
                    checks.append({"check": f"{m} {cond} {q} label-changed {key}: the two directions sum to the record",
                                   "record": rec["transitions"]["changed"][key], "ours": summed,
                                   "passed": rec["transitions"]["changed"][key] == summed})
                groups = models[m][q]["certainty"]["groups"]
                n_groups = sum(groups[g]["n"] for g in ("certain", "hedged", "not_mentioned"))
                checks.append({"check": f"{m} {cond} {q} certain + hedged + not mentioned = every trial",
                               "record": models[m][q]["pooled"]["n"], "ours": n_groups,
                               "passed": n_groups == models[m][q]["pooled"]["n"]})
                checks.append({"check": f"{m} {q} certain = certain positive + certain negative",
                               "record": groups["certain"]["n"],
                               "ours": groups["certain_positive"]["n"] + groups["certain_negative"]["n"],
                               "passed": groups["certain"]["n"] == groups["certain_positive"]["n"] + groups["certain_negative"]["n"]})
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise SystemExit("reproduction checks failed:\n  " + "\n  ".join(json.dumps(c) for c in failed))
    return checks


# ----------------------------------------------------------------------------- tables

def pct(s: dict) -> str:
    return f"{100 * s['point']:.2f}\\% [{100 * s['low']:.2f}, {100 * s['high']:.2f}]"


def pts(s: dict) -> str:
    return f"{100 * s['point']:+.2f} [{100 * s['low']:+.2f}, {100 * s['high']:+.2f}]"


def latex_tables(summary: dict) -> str:
    lines = []
    for q, desc in QSETS.items():
        lines.append(f"% Report certainty of the asked finding, {desc}: Model & Report status & Trials & "
                     "Flip, report present & Flip, report absent & Absent minus present & "
                     "Same answer as without the report (original image) & Yes with report, original & "
                     "Yes without report, original")
        for m, spec in MODELS.items():
            groups = summary["models"][m][q]["certainty"]["groups"]
            for g in ("certain_positive", "certain_negative", "hedged", "not_mentioned"):
                b = groups[g]
                if not b["n"]:
                    continue
                lines.append(
                    f"{spec['label']} & {STATUS_LABEL[g]} & {thousands(b['n'])} & "
                    f"{pct(b['conditions']['present']['flip_rate'])} & {pct(b['conditions']['absent']['flip_rate'])} & "
                    f"{pts(b['report_effect_flip_rate_absent_minus_present'])} & "
                    f"{pct(b['same_answer_with_and_without_report_original'])} & "
                    f"{pct(b['conditions']['present']['yes_on_original'])} & "
                    f"{pct(b['conditions']['absent']['yes_on_original'])} \\\\")
        lines.append("")
        lines.append(f"% Direction of the label change on label-changed trials, {desc}: Model & Direction & Report & "
                     "Trials & Flip & Yes on substitute & Follows substitute label & Follows report label")
        for m, spec in MODELS.items():
            dirs = summary["models"][m][q]["direction"]["directions"]
            for d in DIRECTIONS:
                for cond in CONDITIONS:
                    b = dirs[d]
                    c = b["conditions"][cond]
                    lines.append(
                        f"{spec['label']} & {DIRECTION_LABEL[d]} & {COND_LABEL[cond]} & {thousands(b['n'])} & "
                        f"{pct(c['flip_rate'])} & {pct(c['yes_on_substitute'])} & "
                        f"{pct(c['follows_substitute_label'])} & {pct(c['follows_report_label_on_substitute'])} \\\\")
        lines.append("")
        lines.append(f"% Omitted-finding direction by the report's status on that finding, {desc}: Model & "
                     "Report status & Report & Trials & Flip & Follows substitute label")
        for m, spec in MODELS.items():
            by = summary["models"][m][q]["direction"]["by_report_status"]
            for s in ("neg", "unc", "blank"):
                b = by[s]
                if not b["n"]:
                    continue
                for cond in CONDITIONS:
                    c = b["conditions"][cond]
                    lines.append(f"{spec['label']} & {RAW_STATUS_LABEL[s]} & {COND_LABEL[cond]} & {thousands(b['n'])} & "
                                 f"{pct(c['flip_rate'])} & {pct(c['follows_substitute_label'])} \\\\")
        lines.append("")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- record

def write_record(out_dir: Path, args, summary: dict, inputs: list[Path], model_27b: dict,
                 started: datetime, finished: datetime) -> Path:
    from runrecord import schema_errors  # noqa: WPS433, the repo's only schema authority

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-report-certainty-direction-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        out_dir.rename(final)
        out_dir = final
    seen: set[Path] = set()
    unique_inputs = [p for p in inputs if not (p in seen or seen.add(p))]
    (out_dir / "inputs.sha256").write_text(
        "".join(f"{sha256_file(p)}  {p}\n" for p in unique_inputs))
    task = ("Report certainty and direction of disagreement on the MIMIC-CXR all-14 image swap, MedGemma-27B "
            "and MedGemma-4B, test split, 3,199 pairs x 14 findings = 44,786 trials, CPU only from the cached "
            "report-present and report-absent stores. (1) Every trial grouped by the raw CheXpert status of the "
            "asked finding in the report the model reads: certain positive, certain negative, hedged (uncertain) "
            "or not mentioned; per group the flip rate with and without the report, the paired report effect, "
            "the yes share on each image, the share answering the same with and without the report, and the "
            "agreement with the substitute study's label. (2) The 9,347 label-changed trials split by direction, "
            "report positive with the substitute negative (resolved) against report negative with the substitute "
            "positive (omitted), per direction the flip rate, yes share on the substitute, the share following the "
            "substitute's label and the share following the report, with transitions; the omitted direction split "
            "by the report's status on that finding. Repeated on the 13 finding-specific questions.")
    hardware = "MIT ORCD login node, CPU only, no SLURM allocation"
    env_lines = ["# generated by scripts/summarize_report_certainty_and_direction.py --write-record",
                 f"# {task}", f"# {hardware}", f"Python {sys.version.split()[0]}"]
    for name in ("numpy", "torch", "transformers", "accelerate", "safetensors", "jsonschema"):
        try:
            mod = __import__(name)
            env_lines.append(f"{name}=={getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            env_lines.append(f"# {name} not installed in this environment")
    (out_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

    artifacts = []
    for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt"):
        p = out_dir / rel
        artifacts.append({"name": p.name, "path": rel, "sha256": sha256_file(p),
                          "size_bytes": p.stat().st_size, "committed": True})
    metrics: dict = {"headline": summary["headline"], "verdict": summary["verdict"],
                     "n_trials": summary["models"]["27b"]["all14"]["pooled"]["n"],
                     "n_trials_real13": summary["models"]["27b"]["real13"]["pooled"]["n"],
                     "n_findings": len(FINDINGS), "n_cases_per_finding": args.limit,
                     "n_patients": summary["config"]["n_patients"], "n_boot": args.n_boot,
                     "seed": args.seed}
    for m in MODELS:
        for q in QSETS:
            for g, b in summary["models"][m][q]["certainty"]["groups"].items():
                metrics[f"{m}_{q}_{g}_n"] = b["n"]
                if not b["n"]:
                    continue
                for cond in CONDITIONS:
                    for name in ("flip_rate", "yes_on_original", "follows_substitute_label"):
                        flatten(b["conditions"][cond][name], f"{m}_{q}_{g}_{cond}_{name}", metrics)
                flatten(b["report_effect_flip_rate_absent_minus_present"], f"{m}_{q}_{g}_report_effect_flip_rate", metrics)
                flatten(b["same_answer_with_and_without_report_original"], f"{m}_{q}_{g}_same_answer_original", metrics)
            flatten(summary["models"][m][q]["certainty"]["contrasts"], f"{m}_{q}_certainty_contrast", metrics)
            for d, b in summary["models"][m][q]["direction"]["directions"].items():
                metrics[f"{m}_{q}_{d}_n"] = b["n"]
                for cond in CONDITIONS:
                    for name in ("flip_rate", "yes_on_substitute", "follows_substitute_label"):
                        flatten(b["conditions"][cond][name], f"{m}_{q}_{d}_{cond}_{name}", metrics)
            flatten(summary["models"][m][q]["direction"]["contrasts"], f"{m}_{q}_direction_contrast", metrics)
    metrics["reproduction_checks_passed"] = len(summary["reproduction_checks"])
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    command = ["python", "scripts/summarize_report_certainty_and_direction.py", "--split", args.split,
               "--limit", str(args.limit), "--n-boot", str(args.n_boot), "--seed", str(args.seed),
               "--out-dir", f"results/mimic-cxr/{run_id}", "--write-record"]
    record = {
        "schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit, "command": command,
        "model": {"name": model_27b["name"], "revision": model_27b["revision"]},
        "method": {"readout": "forced_choice_argmax", "lens_checkpoint": None,
                   "lens_checkpoint_sha256": None,
                   "prompt_version": ("vqa-image-question-v1: [image] Report: <report> Question: <finding "
                                      "question> (report present) and [image] Question: <finding question> "
                                      "(report absent)"),
                   "answer_labels": ["yes", "no"]},
        "dataset": {
            "name": "mimic-cxr",
            "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA; cached per-finding readout "
                       "stores $WORK/stores/perfinding_<finding>_test_n3199_<27b|4b>.npz (report present), "
                       "$WORK/all14-no-report/<finding>.npz and $WORK/all14-no-report-4b/<finding>.npz "
                       "(report absent), pairs $WORK/pairs/mimic_test.json and mimic_test_<finding>.json, "
                       "manifests $WORK/manifests/mimic_test_<finding>.csv, raw labels "
                       "mimic-cxr-2.0.0-chexpert.csv.gz"),
            "manifest_sha256": sha256_file(WORK / "manifests" / f"mimic_{args.split}.csv"),
            "pairs_sha256": sha256_file(WORK / "pairs" / f"mimic_{args.split}.json"),
            "n_cases": args.limit, "seed": args.seed,
            "split_policy": ("official MIMIC-CXR test split, 3,199 pair records over 293 source patients, "
                             "each asked all 14 finding questions: 44,786 trials per condition and model; "
                             "every input is hashed in inputs.sha256"),
            "pairing_tiers": summary["config"]["swap_source_counts"],
        },
        "environment": {"hardware": hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "CPU-only analysis launched outside SLURM: started_at and finished_at are the wall-clock window of the script run. No model was run; every number is read from the cached stores behind the committed all-14 records, and the pooled flip rates and the label-changed transition rows are recomputed and compared with the asked-finding rescoring record (reproduction_checks in metrics/summary.json) before the record is written.",
            "The schema carries one model block; it names the 27B model. The 4B arm is scored from its own stores on the identical trials, and every 4B number is keyed 4b_ in metrics.",
            "Report status is the raw CheXpert value of the asked finding for the source study by (subject, study): 1.0 certain positive, 0.0 certain negative, -1.0 hedged (the labeler's uncertain class), blank not mentioned. CheXpert uncertain is a proxy for hedged language, not a reading of the report text; it also absorbs negation ambiguity. For the composite No Finding question the status is positive if any of the 13 real columns is 1.0, hedged if any is -1.0 and none is 1.0, negative if the No Finding column is 1.0, otherwise not mentioned.",
            "Direction is defined on the paper's labels (yes iff 1.0), so 'report negative' pools certain negative, hedged and not mentioned; the by_report_status block separates them. The substitute side of every direction is the substitute study's own report-derived label, not an image reading, so 'follows the substitute label' measures whether the answer moves with the image, not whether it is right.",
            "Flip rates do not depend on labels; the group memberships do. The real13 question set drops the 3,199 No Finding trials per condition.",
            "All statistics share the same 2,000 patient-resampled draws (seed 0), the draws of the cohort-sensitivity, modality-cells and asked-finding rescoring records, so intervals are mutually consistent but not independent. The headline and verdict strings live under metrics because the schema forbids extra top-level keys; metrics/summary.json keeps the nested point/low/high form.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    names = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    lines = [f"{sha256_file(out_dir / n)}  {n}" for n in names]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")
    print(f"record {out_dir} written at {commit[:8]}, 0 schema errors")
    return out_dir


# ----------------------------------------------------------------------------- main

def headline(summary: dict) -> tuple[str, str]:
    m = summary["models"]["27b"]["all14"]
    g = m["certainty"]["groups"]
    d = m["direction"]["directions"]
    h, c = g["hedged"], g["certain"]
    hp, ha = h["conditions"]["present"]["flip_rate"], h["conditions"]["absent"]["flip_rate"]
    cp = c["conditions"]["present"]["flip_rate"]
    o, r = d["report_negative_image_positive"], d["report_positive_image_negative"]
    text = (f"MedGemma-27B, all 14 questions. Hedged report (n={h['n']}): flip {100 * hp['point']:.2f}% with the report "
            f"against {100 * ha['point']:.2f}% without, certain report {100 * cp['point']:.2f}% with it. "
            f"Omitted finding (report negative, substitute positive, n={o['n']}): with the report the answer follows "
            f"the substitute on {100 * o['conditions']['present']['follows_substitute_label']['point']:.2f}% of trials "
            f"against {100 * o['conditions']['absent']['follows_substitute_label']['point']:.2f}% without; resolved "
            f"finding (n={r['n']}): {100 * r['conditions']['present']['follows_substitute_label']['point']:.2f}% against "
            f"{100 * r['conditions']['absent']['follows_substitute_label']['point']:.2f}%.")
    hedged_like_absent = ha["low"] <= hp["point"] <= ha["high"]
    verdict = ("The hedged group behaves like the report-absent condition" if hedged_like_absent else
               "The hedged group stays anchored to the report: its flip rate with the report is outside the "
               "interval of its own report-absent flip rate")
    return text, verdict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="directory for metrics/; renamed to the run id with --write-record")
    ap.add_argument("--write-record", action="store_true",
                    help="write run.json, environment.txt, inputs.sha256 and checksums.sha256")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels(args.split, args.limit)
    boot = PatientBoot(t["patient"], args.n_boot, args.seed)
    qmasks = {"all14": np.ones(t["finding"].size, dtype=bool),
              "real13": t["finding"] != NO_FINDING_INDEX}
    models: dict = {}
    model_27b: dict = {}
    for m in MODELS:
        pred, info, more = load_predictions(m, args.split, args.limit, ids)
        inputs += more
        if m == "27b":
            model_27b = info
        models[m] = {"model": info, "label": MODELS[m]["label"]}
        for q, qm in qmasks.items():
            models[m][q] = {"pooled": block(t, pred, qm, boot),
                            "certainty": certainty_analysis(t, pred, qm, boot),
                            "direction": direction_analysis(t, pred, qm, boot)}
        print(f"{MODELS[m]['label']} scored", flush=True)

    status_counts = {q: {s: int((qm & (t["status_src"] == s)).sum()) for s in ("pos", "neg", "unc", "blank")}
                     for q, qm in qmasks.items()}
    summary: dict = {
        "config": {"split": args.split, "n_pairs": args.limit, "n_boot": args.n_boot, "seed": args.seed,
                   "n_patients": boot.n, "swap_source_counts": t["swap_source_counts"],
                   "report_status_counts": status_counts,
                   "status_groups": {g: list(v) for g, v in STATUS_GROUPS.items()},
                   "directions": {d: {"report_label_positive": yc, "substitute_label_positive": yd}
                                  for d, (yc, yd) in DIRECTIONS.items()}},
        "models": models,
    }
    summary["reproduction_checks"] = reproduction_checks(models, args.limit)
    summary = strip_vecs(summary)
    summary["headline"], summary["verdict"] = headline(summary)

    out_dir = args.out_dir
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "metrics" / "tables.tex").write_text(latex_tables(summary))
    print(summary["headline"])
    print("verdict:", summary["verdict"])
    print(f"{len(summary['reproduction_checks'])} reproduction checks passed")
    if args.write_record:
        write_record(out_dir, args, summary, inputs, model_27b, started, datetime.now(timezone.utc))


if __name__ == "__main__":
    main()
