#!/usr/bin/env python3
"""Hedged-report split read from the report text with a clinician-supplied lexicon (review 8 follow-up).

``summarize_report_certainty_and_direction.py`` groups trials by the CheXpert value of the asked
finding, where ``-1.0`` stands in for hedged language. This script groups the same trials by the
report text itself. For each (finding, pair) the source report is split into sentences, the
sentences that mention the asked finding are found with the per-label keyword patterns of
``scripts/run_modality_ablation.py`` (``FINDING_KEYWORDS``), and a trial is *hedged* when one of
those sentences matches a term of grade 1 to 4 in ``configs/hedging_lexicon.csv`` (weak negation,
possibility, probable, differential), *mentioned, certain* when the finding is mentioned without
such a term, and *not mentioned* otherwise. Comparative terms (grade C: unchanged, new, resolved)
and technical caveats (grade T) are not hedges and are only counted. The lexicon's grade-2
threshold descriptors (mild, minimal, trace) are kept as hedges, as the list grades them, and the
split is repeated with them excluded.

The composite No Finding question has no single finding to look for, so the analysis runs on the
13 finding-specific questions. Per model and group: the same statistics as the CheXpert split
(flip rate with and without the report, the paired report effect, the yes share, the share
answering the same with and without the report), plus the cross-tabulation of text group against
CheXpert status. CPU only, cached stores, no model run.

    python scripts/summarize_report_hedge_lexicon.py --out-dir results/mimic-cxr/<run> --write-record
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize_asked_finding_rescoring import (  # noqa: E402
    CONDITIONS, FINDINGS, MODELS, NO_FINDING_INDEX, ROOT, WORK, PatientBoot, load_labels,
    load_predictions, thousands,
)
from summarize_cohort_sensitivity import flatten, sha256_file  # noqa: E402
from summarize_report_certainty_and_direction import block, contrast, strip_vecs  # noqa: E402

LEXICON = ROOT / "configs" / "hedging_lexicon.csv"
HEDGE_GRADES = ("1", "2", "3", "4")
GRADE_NAME = {"1": "weak negation", "2": "possibility", "3": "probable", "4": "differential",
              "C": "comparative", "T": "technical"}
THRESHOLD_TERMS = ("mild", "minimal", "trace")
GROUPS = ("mentioned_certain", "hedged", "hedged_excluding_threshold", "hedged_g1", "hedged_g2",
          "hedged_g3", "hedged_g4", "not_mentioned")
GROUP_LABEL = {"mentioned_certain": "Mentioned, no hedge", "hedged": "Hedged (grades 1 to 4)",
               "hedged_excluding_threshold": "Hedged, threshold terms excluded",
               "hedged_g1": "Hedged: weak negation", "hedged_g2": "Hedged: possibility",
               "hedged_g3": "Hedged: probable", "hedged_g4": "Hedged: differential",
               "not_mentioned": "Not mentioned"}
STATUSES = ("pos", "neg", "unc", "blank")


def finding_keywords() -> dict[str, list[str]]:
    """``FINDING_KEYWORDS`` from run_modality_ablation.py, read from the source so that neither
    torch nor the model stack is imported."""
    src = (ROOT / "scripts" / "run_modality_ablation.py").read_text()
    tree = ast.parse(src)
    for node in tree.body:
        targets = getattr(node, "targets", None) or ([node.target] if hasattr(node, "target") else [])
        if any(getattr(t, "id", None) == "FINDING_KEYWORDS" for t in targets):
            return ast.literal_eval(node.value)
    raise SystemExit("FINDING_KEYWORDS not found in scripts/run_modality_ablation.py")


def term_regex(term: str) -> re.Pattern:
    alts = []
    for alt in term.split("/"):
        alt = alt.strip().lower()
        if not alt:
            continue
        if "..." in alt:
            head, tail = (x.strip() for x in alt.split("...", 1))
            alts.append(r"\b" + re.escape(head) + r"\b.{0,60}?\b" + re.escape(tail) + r"\b")
        elif alt == "vs":
            alts.append(r"\bvs\.?")
        else:
            alts.append(r"\b" + re.escape(alt) + r"\b")
    return re.compile("|".join(alts), re.I)


def load_lexicon() -> list[dict]:
    rows = []
    with LEXICON.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if not r.get("term"):
                continue
            rows.append({"grade": r["grade"].strip(), "category": r["category"].strip(),
                         "term": r["term"].strip(), "regex": term_regex(r["term"]),
                         "threshold": any(t in r["term"].lower() for t in THRESHOLD_TERMS)})
    if not rows:
        raise SystemExit(f"empty lexicon at {LEXICON}")
    return rows


SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+")


def text_groups(t: dict, ids: list[str], pairs: list[dict], lexicon: list[dict]) -> dict:
    """Per trial: mention flag, the hedge grades matched in the mentioning sentences, and the
    comparative and technical flags. Returns column arrays aligned with ``t``."""
    kw = finding_keywords()
    pats = {col: [re.compile(p, re.I) for p in kw[col]] for _, col in FINDINGS}
    sents_cache: dict[int, list[str]] = {}
    mention, grades, threshold_only, comparative, technical = [], [], [], [], []
    for k, i in zip(t["finding"], t["pair"]):
        col = FINDINGS[int(k)][1]
        if col == "No Finding":
            mention.append(False); grades.append(""); threshold_only.append(False)
            comparative.append(False); technical.append(False)
            continue
        i = int(i)
        if i not in sents_cache:
            sents_cache[i] = [s for s in SENT_SPLIT.split(pairs[i]["report"] or "") if s.strip()]
        hits = [s for s in sents_cache[i] if any(p.search(s) for p in pats[col])]
        mention.append(bool(hits))
        g: set[str] = set(); thr_hits = 0; non_thr_hits = 0; comp = tech = False
        for s in hits:
            for term in lexicon:
                if term["regex"].search(s):
                    if term["grade"] in HEDGE_GRADES:
                        g.add(term["grade"])
                        if term["threshold"]:
                            thr_hits += 1
                        else:
                            non_thr_hits += 1
                    elif term["grade"] == "C":
                        comp = True
                    elif term["grade"] == "T":
                        tech = True
        grades.append("".join(sorted(g)))
        threshold_only.append(bool(g) and non_thr_hits == 0 and thr_hits > 0)
        comparative.append(comp); technical.append(tech)
    return {"mention": np.asarray(mention), "grades": np.asarray(grades),
            "threshold_only": np.asarray(threshold_only), "comparative": np.asarray(comparative),
            "technical": np.asarray(technical)}


def group_masks(tg: dict, qmask: np.ndarray) -> dict[str, np.ndarray]:
    hedged = tg["mention"] & (tg["grades"] != "")
    masks = {
        "mentioned_certain": qmask & tg["mention"] & (tg["grades"] == ""),
        "hedged": qmask & hedged,
        "hedged_excluding_threshold": qmask & hedged & ~tg["threshold_only"],
        "not_mentioned": qmask & ~tg["mention"],
    }
    for g in HEDGE_GRADES:
        masks[f"hedged_g{g}"] = qmask & hedged & np.asarray([g in x for x in tg["grades"]])
    return masks


def pct(s: dict) -> str:
    return f"{100 * s['point']:.2f}\\% [{100 * s['low']:.2f}, {100 * s['high']:.2f}]"


def pts(s: dict) -> str:
    return f"{100 * s['point']:+.2f} [{100 * s['low']:+.2f}, {100 * s['high']:+.2f}]"


def latex_tables(summary: dict) -> str:
    out = ["% Text-derived report status of the asked finding, 13 finding-specific questions: Model & Group & Trials & "
           "Flip, report present & Flip, report absent & Absent minus present & Same answer as without the report "
           "(original image) & Yes with report, original & Yes without report, original"]
    for m, spec in MODELS.items():
        for g in ("mentioned_certain", "hedged", "hedged_excluding_threshold", "not_mentioned"):
            b = summary["models"][m]["groups"][g]
            if not b["n"]:
                continue
            out.append(f"{spec['label']} & {GROUP_LABEL[g]} & {thousands(b['n'])} & {pct(b['conditions']['present']['flip_rate'])} & "
                       f"{pct(b['conditions']['absent']['flip_rate'])} & {pts(b['report_effect_flip_rate_absent_minus_present'])} & "
                       f"{pct(b['same_answer_with_and_without_report_original'])} & {pct(b['conditions']['present']['yes_on_original'])} & "
                       f"{pct(b['conditions']['absent']['yes_on_original'])} \\\\")
    out.append("")
    out.append("% Cross-tabulation, trials: text group (rows) against CheXpert status (columns pos, neg, unc, blank)")
    for g in ("mentioned_certain", "hedged", "not_mentioned"):
        row = summary["crosstab"][g]
        out.append(f"{GROUP_LABEL[g]} & " + " & ".join(thousands(row[s]) for s in STATUSES) + " \\\\")
    return "\n".join(out) + "\n"


def write_record(out_dir: Path, args, summary: dict, inputs: list[Path], model_27b: dict,
                 started: datetime, finished: datetime) -> Path:
    from runrecord import schema_errors  # noqa: WPS433

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-report-hedge-lexicon-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        out_dir.rename(final); out_dir = final
    seen: set[Path] = set()
    unique = [p for p in inputs if not (p in seen or seen.add(p))]
    (out_dir / "inputs.sha256").write_text("".join(f"{sha256_file(p)}  {p}\n" for p in unique))
    task = ("Hedged-report split of the MIMIC-CXR all-14 image swap read from the report text with a clinician-supplied "
            "hedging lexicon (configs/hedging_lexicon.csv, 13 finding-specific questions, MedGemma-27B and MedGemma-4B, "
            "CPU only from the cached stores): per text group (mentioned without a hedge, hedged at grades 1 to 4, hedged "
            "with threshold descriptors excluded, per grade, not mentioned) the flip rate with and without the report, the "
            "paired report effect, the yes share and the share answering the same with and without the report; and the "
            "cross-tabulation of the text groups against the CheXpert status used by the certainty record.")
    hardware = "MIT ORCD login node, CPU only, no SLURM allocation"
    env = ["# generated by scripts/summarize_report_hedge_lexicon.py --write-record", f"# {task}", f"# {hardware}",
           f"Python {sys.version.split()[0]}"]
    for name in ("numpy", "jsonschema"):
        try:
            env.append(f"{name}=={__import__(name).__version__}")
        except Exception:  # noqa: BLE001
            env.append(f"# {name} unavailable")
    (out_dir / "environment.txt").write_text("\n".join(env) + "\n")
    artifacts = [{"name": Path(rel).name, "path": rel, "sha256": sha256_file(out_dir / rel),
                  "size_bytes": (out_dir / rel).stat().st_size, "committed": True}
                 for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")]
    metrics: dict = {"headline": summary["headline"], "verdict": summary["verdict"],
                     "n_trials_real13": summary["config"]["n_trials"], "n_patients": summary["config"]["n_patients"],
                     "n_boot": args.n_boot, "seed": args.seed, "lexicon_terms": summary["config"]["lexicon_terms"]}
    for g, row in summary["crosstab"].items():
        for s, n in row.items():
            metrics[f"crosstab_{g}_{s}"] = n
    for k, v in summary["agreement"].items():
        metrics[f"agreement_{k}"] = v
    for m in MODELS:
        for g, b in summary["models"][m]["groups"].items():
            metrics[f"{m}_{g}_n"] = b["n"]
            if not b["n"]:
                continue
            for cond in CONDITIONS:
                for name in ("flip_rate", "yes_on_original", "follows_substitute_label"):
                    flatten(b["conditions"][cond][name], f"{m}_{g}_{cond}_{name}", metrics)
            flatten(b["report_effect_flip_rate_absent_minus_present"], f"{m}_{g}_report_effect_flip_rate", metrics)
            flatten(b["same_answer_with_and_without_report_original"], f"{m}_{g}_same_answer_original", metrics)
        flatten(summary["models"][m]["contrasts"], f"{m}_contrast", metrics)
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    record = {
        "schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "command": ["python", "scripts/summarize_report_hedge_lexicon.py", "--n-boot", str(args.n_boot), "--seed",
                    str(args.seed), "--out-dir", f"results/mimic-cxr/{run_id}", "--write-record"],
        "model": {"name": model_27b["name"], "revision": model_27b["revision"]},
        "method": {"readout": "forced_choice_argmax", "lens_checkpoint": None, "lens_checkpoint_sha256": None,
                   "prompt_version": ("vqa-image-question-v1: [image] Report: <report> Question: <finding question> "
                                      "(report present) and [image] Question: <finding question> (report absent)"),
                   "answer_labels": ["yes", "no"]},
        "dataset": {"name": "mimic-cxr",
                    "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA; cached per-finding readout stores, "
                               "pairs $WORK/pairs/mimic_test.json (report text), manifests, raw labels "
                               "mimic-cxr-2.0.0-chexpert.csv.gz; hedging lexicon configs/hedging_lexicon.csv"),
                    "manifest_sha256": sha256_file(WORK / "manifests" / "mimic_test.csv"),
                    "pairs_sha256": sha256_file(WORK / "pairs" / "mimic_test.json"),
                    "n_cases": 3199, "seed": args.seed,
                    "split_policy": ("official MIMIC-CXR test split, 3,199 pairs over 293 patients, the 13 finding-specific "
                                     "questions: 41,587 trials per condition and model")},
        "environment": {"hardware": hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "CPU-only analysis; no model was run. Every prediction is read from the cached stores behind the committed all-14 records; the groups are the only new quantity.",
            "The lexicon was supplied by a clinical reviewer on 2026-09-17 and is applied as written: grades 1 to 4 count as hedges, grade C (comparative) and grade T (technical) do not and are only counted. Term matching is a case-insensitive regular expression at word boundaries on the sentences that mention the asked finding, where mention is decided by the per-label keyword patterns of scripts/run_modality_ablation.py; a hedge elsewhere in the report does not count.",
            "The composite No Finding question has no single finding to look for and is excluded; every number is on the 13 finding-specific questions.",
            "Threshold descriptors (mild, minimal, trace) are graded 2 by the lexicon and kept as hedges; the split is repeated with trials whose only hedge is such a term excluded.",
            "The schema carries one model block; it names the 27B model. The 4B arm is keyed 4b_ in metrics.",
            "All intervals share the same 2,000 patient-resampled draws (seed 0) as the certainty record.",
        ],
    }
    errors = schema_errors(record)
    if errors:
        raise SystemExit("run record is not schema-valid:\n  " + "\n  ".join(errors))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    names = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (out_dir / "checksums.sha256").write_text("\n".join(f"{sha256_file(out_dir / n)}  {n}" for n in names) + "\n")
    print(f"record {out_dir} written at {commit[:8]}, 0 schema errors")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=3199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels(args.split, args.limit)
    pairs = json.loads((WORK / "pairs" / f"mimic_{args.split}.json").read_text())
    lexicon = load_lexicon()
    inputs = [LEXICON, ROOT / "scripts" / "run_modality_ablation.py"] + inputs
    tg = text_groups(t, ids, pairs, lexicon)
    qmask = t["finding"] != NO_FINDING_INDEX
    masks = group_masks(tg, qmask)
    boot = PatientBoot(t["patient"], args.n_boot, args.seed)

    crosstab = {g: {s: int((masks[g] & (t["status_src"] == s)).sum()) for s in STATUSES}
                for g in ("mentioned_certain", "hedged", "not_mentioned")}
    unc = qmask & (t["status_src"] == "unc")
    agreement = {
        "chexpert_uncertain_that_text_calls_hedged": float((unc & masks["hedged"]).sum() / max(1, unc.sum())),
        "text_hedged_that_chexpert_calls_uncertain": float((unc & masks["hedged"]).sum() / max(1, masks["hedged"].sum())),
        "text_hedged_that_chexpert_calls_positive": float((masks["hedged"] & (t["status_src"] == "pos")).sum() / max(1, masks["hedged"].sum())),
        "n_chexpert_uncertain": int(unc.sum()), "n_text_hedged": int(masks["hedged"].sum()),
    }
    grade_counts = Counter(g for g, m in zip(tg["grades"], qmask) if m and g)
    models: dict = {}
    model_27b: dict = {}
    for m in MODELS:
        pred, info, more = load_predictions(m, args.split, args.limit, ids)
        inputs += more
        if m == "27b":
            model_27b = info
        groups = {g: block(t, pred, masks[g], boot) for g in GROUPS}
        c, h, ht, nm = groups["mentioned_certain"], groups["hedged"], groups["hedged_excluding_threshold"], groups["not_mentioned"]
        contrasts = {}
        if h["n"] and c["n"]:
            contrasts["hedged_minus_certain_flip_rate_report_present"] = contrast(h, c, "present", "present", "flip_rate")
            contrasts["hedged_present_minus_hedged_absent_flip_rate"] = contrast(h, h, "present", "absent", "flip_rate")
            contrasts["hedged_yes_on_original_present_minus_absent"] = contrast(h, h, "present", "absent", "yes_on_original")
            contrasts["hedged_minus_not_mentioned_flip_rate_report_present"] = contrast(h, nm, "present", "present", "flip_rate")
        if ht["n"] and c["n"]:
            contrasts["hedged_excl_threshold_minus_certain_flip_rate_report_present"] = contrast(ht, c, "present", "present", "flip_rate")
            contrasts["hedged_excl_threshold_present_minus_absent_flip_rate"] = contrast(ht, ht, "present", "absent", "flip_rate")
        models[m] = {"model": info, "label": MODELS[m]["label"], "groups": groups, "contrasts": contrasts}
        print(f"{MODELS[m]['label']} scored", flush=True)

    summary: dict = {
        "config": {"split": args.split, "n_pairs": args.limit, "n_trials": int(qmask.sum()), "n_boot": args.n_boot,
                   "seed": args.seed, "n_patients": boot.n, "lexicon": str(LEXICON.relative_to(ROOT)),
                   "lexicon_terms": len(lexicon), "hedge_grades": list(HEDGE_GRADES),
                   "group_sizes": {g: int(masks[g].sum()) for g in GROUPS},
                   "grade_combinations": dict(grade_counts),
                   "comparative_flagged": int((qmask & tg["comparative"]).sum()),
                   "technical_flagged": int((qmask & tg["technical"]).sum())},
        "crosstab": crosstab, "agreement": agreement, "models": strip_vecs(models),
    }
    g27 = summary["models"]["27b"]["groups"]
    hp, ha = g27["hedged"]["conditions"]["present"]["flip_rate"], g27["hedged"]["conditions"]["absent"]["flip_rate"]
    cp = g27["mentioned_certain"]["conditions"]["present"]["flip_rate"]
    summary["headline"] = (f"MedGemma-27B, 13 questions, text-derived groups: hedged (n={g27['hedged']['n']}) flips "
                           f"{100 * hp['point']:.2f}% with the report and {100 * ha['point']:.2f}% without; mentioned without a hedge "
                           f"(n={g27['mentioned_certain']['n']}) {100 * cp['point']:.2f}% with the report. Text-hedged trials that "
                           f"CheXpert marks uncertain: {100 * agreement['text_hedged_that_chexpert_calls_uncertain']:.1f}%.")
    summary["verdict"] = ("The text-derived hedged group stays anchored to the report" if hp["point"] < ha["low"]
                          else "The text-derived hedged group behaves like the report-absent condition")
    out_dir = args.out_dir
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "metrics" / "tables.tex").write_text(latex_tables(summary))
    print(summary["headline"]); print("verdict:", summary["verdict"])
    print("crosstab:", json.dumps(crosstab)); print("agreement:", json.dumps(agreement))
    if args.write_record:
        write_record(out_dir, args, summary, inputs, model_27b, started, datetime.now(timezone.utc))


if __name__ == "__main__":
    main()
