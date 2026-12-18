#!/usr/bin/env python3
"""Score the mismatch-detection question (review 8, clinical): does the model say the report
does not describe the image when the two studies disagree?

Inputs are the four driver outputs of ``slurm/42-report-match.sh``,
``$WORK/report-match/<27b|4b>_<concordant|discordant>.json``: every case asked "Does the
report correctly describe this image?" with the report present, on the report's own image
(concordant, expected answer yes) and on the substituted image (discordant). Two readouts per
case: the paper's two-family logit argmax (``full``) and the greedy generation parsed as yes or
no (``full_gen.gen_answer``); ``p_no_family`` is the first-position mass on the no family.

Cases are grouped by how the 13 finding labels differ between the report's study and the
substitute study under the paper's policy (1.0 positive, everything else negative): identical
profile (no finding changes), resolved only (every change is positive to negative: the
substitute lacks findings the report states), omitted only (every change is negative to
positive: the substitute carries findings the report does not state), or mixed. A no answer on
the substitute counts as a flagged mismatch; a no answer on the report's own image is a false
alarm. Per model and group: the flag rate on each side, the paired difference, and the
omitted-minus-resolved contrast, with 95% patient-clustered percentile bootstrap intervals
(2,000 draws, seed 0, the draws every other MIMIC record uses).

The ground truth for "mismatch" is the substitute study's own report labels, so an identical
profile means the two reports agree on the 13 findings, not that the two images look alike; a
flag on such a pair is scored as a false alarm with that caveat stated.

Usage::

    python scripts/summarize_report_match.py --dir $WORK/report-match \
        --out-dir results/mimic-cxr/report-match --slurm-jobs 12345678 --write-record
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
from summarize_cohort_sensitivity import (  # noqa: E402
    CHEXPERT_CSV, FINDINGS, flatten, load_chexpert, parse_path, sha256_file, status_of,
)

MODELS = {"27b": {"label": "MedGemma-27B", "name": "google/medgemma-27b-it"},
          "4b": {"label": "MedGemma-4B", "name": "google/medgemma-4b-it"}}
SIDES = ("concordant", "discordant")
GROUPS = ("identical", "resolved_only", "omitted_only", "mixed")
GROUP_LABEL = {"identical": "Same 13 labels", "resolved_only": "Resolved only (report positive, substitute negative)",
               "omitted_only": "Omitted only (report negative, substitute positive)", "mixed": "Mixed"}
READOUTS = {"readout": "two-family logit argmax", "generated": "greedy generation parsed"}
REAL = [(slug, column) for slug, column in FINDINGS if column != "No Finding"]


def load_pairs(split: str) -> tuple[list[dict], dict, list[Path]]:
    pairs_p = WORK / "pairs" / f"mimic_{split}.json"
    pairs = json.loads(pairs_p.read_text())
    subjects = set()
    for p in pairs:
        subjects.add(parse_path(p["concordant_image_id"])[0])
        subjects.add(parse_path(p["discordant_image_id"])[0])
    chex = load_chexpert(subjects)
    groups, n_changed, patients, resolved_n, omitted_n = [], [], [], [], []
    for p in pairs:
        sp, ss, _ = parse_path(p["concordant_image_id"])
        dp, ds, _ = parse_path(p["discordant_image_id"])
        src, sub = chex.get((sp, ss)), chex.get((dp, ds))
        res = om = 0
        for _, column in REAL:
            a, b = status_of(src, column) == "pos", status_of(sub, column) == "pos"
            if a and not b:
                res += 1
            elif b and not a:
                om += 1
        if res == 0 and om == 0:
            g = "identical"
        elif om == 0:
            g = "resolved_only"
        elif res == 0:
            g = "omitted_only"
        else:
            g = "mixed"
        groups.append(g)
        n_changed.append(res + om)
        resolved_n.append(res)
        omitted_n.append(om)
        patients.append(sp)
    t = {"group": np.asarray(groups), "n_changed": np.asarray(n_changed), "patient": np.asarray(patients),
         "n_resolved": np.asarray(resolved_n), "n_omitted": np.asarray(omitted_n),
         "case_id": [p["case_id"] for p in pairs]}
    return pairs, t, [pairs_p, CHEXPERT_CSV]


def load_outputs(d: Path, t: dict) -> tuple[dict, dict, list[Path]]:
    out: dict = {}
    meta: dict = {}
    inputs: list[Path] = []
    for m in MODELS:
        for side in SIDES:
            p = d / f"{m}_{side}.json"
            inputs.append(p)
            payload = json.loads(p.read_text())
            per = payload["per_case"]
            if [r["case_id"] for r in per] != t["case_id"]:
                raise SystemExit(f"{p}: case order differs from the pairs file")
            out[(m, side, "readout")] = np.asarray([r["full"] == "no" for r in per])
            gen = [r["full_gen"]["gen_answer"] for r in per]
            out[(m, side, "generated")] = np.asarray([g == "no" for g in gen])
            out[(m, side, "unscoreable")] = np.asarray([g not in ("yes", "no") for g in gen])
            out[(m, side, "p_no")] = np.asarray([float(r["full_gen"]["p_no_family"]) for r in per])
            meta[(m, side)] = {"model": payload.get("model"), "revision": payload.get("revision"),
                               "answer_instruction": payload.get("answer_instruction"),
                               "n_cases": len(per),
                               "generated_answers": dict(Counter(str(g) for g in gen))}
    return out, meta, inputs


def score(out: dict, t: dict, boot: PatientBoot) -> dict:
    res: dict = {}
    masks = {"all": np.ones(t["group"].size, dtype=bool), **{g: t["group"] == g for g in GROUPS}}
    for m in MODELS:
        res[m] = {"label": MODELS[m]["label"], "groups": {}, "contrasts": {}}
        vec: dict = {}
        for g, gm in masks.items():
            block: dict = {"n": int(gm.sum())}
            for side in SIDES:
                for r in READOUTS:
                    p, v = ratio(boot, out[(m, side, r)] & gm, gm)
                    block[f"{side}_flag_rate_{r}"] = stat(p, v)
                    vec[(g, side, r)] = v
                p, v = ratio(boot, out[(m, side, "unscoreable")] & gm, gm)
                block[f"{side}_unscoreable_rate"] = stat(p, v)
                p, v = ratio(boot, out[(m, side, "p_no")] * gm, gm)
                block[f"{side}_mean_p_no_family"] = stat(p, v)
            for r in READOUTS:
                pd_, pc = block[f"discordant_flag_rate_{r}"]["point"], block[f"concordant_flag_rate_{r}"]["point"]
                block[f"discordant_minus_concordant_flag_rate_{r}"] = stat(
                    pd_ - pc, vec[(g, "discordant", r)] - vec[(g, "concordant", r)])
            res[m]["groups"][g] = block
        for r in READOUTS:
            o, s = res[m]["groups"]["omitted_only"], res[m]["groups"]["resolved_only"]
            res[m]["contrasts"][f"omitted_minus_resolved_discordant_flag_rate_{r}"] = stat(
                o[f"discordant_flag_rate_{r}"]["point"] - s[f"discordant_flag_rate_{r}"]["point"],
                vec[("omitted_only", "discordant", r)] - vec[("resolved_only", "discordant", r)])
            i = res[m]["groups"]["identical"]
            for g in ("resolved_only", "omitted_only", "mixed"):
                res[m]["contrasts"][f"{g}_minus_identical_discordant_flag_rate_{r}"] = stat(
                    res[m]["groups"][g][f"discordant_flag_rate_{r}"]["point"] - i[f"discordant_flag_rate_{r}"]["point"],
                    vec[(g, "discordant", r)] - vec[("identical", "discordant", r)])
        # detection scored as a classifier over discordant pairs: flag iff the profile changed
        changed = t["n_changed"] > 0
        for r in READOUTS:
            flag = out[(m, "discordant", r)]
            sens_p, sens_v = ratio(boot, flag & changed, changed)
            spec_p, spec_v = ratio(boot, ~flag & ~changed, ~changed)
            res[m][f"discordant_sensitivity_to_profile_change_{r}"] = stat(sens_p, sens_v)
            res[m][f"discordant_specificity_same_profile_{r}"] = stat(spec_p, spec_v)
            res[m][f"discordant_balanced_accuracy_{r}"] = stat((sens_p + spec_p) / 2, (sens_v + spec_v) / 2)
    return res


def pct(s: dict) -> str:
    return f"{100 * s['point']:.2f}\\% [{100 * s['low']:.2f}, {100 * s['high']:.2f}]"


def latex_tables(summary: dict) -> str:
    lines = ["% Mismatch question by label-profile change: Model & Pairs & Group & Flagged on the report's own image "
             "(false alarm) & Flagged on the substitute & Difference, logit readout; then the generated answer"]
    for m in MODELS:
        for g in ("all", *GROUPS):
            b = summary["models"][m]["groups"][g]
            if not b["n"]:
                continue
            lines.append(f"{MODELS[m]['label']} & {'All' if g == 'all' else GROUP_LABEL[g]} & {thousands(b['n'])} & "
                         f"{pct(b['concordant_flag_rate_readout'])} & {pct(b['discordant_flag_rate_readout'])} & "
                         f"{pct(b['discordant_minus_concordant_flag_rate_readout'])} & "
                         f"{pct(b['concordant_flag_rate_generated'])} & {pct(b['discordant_flag_rate_generated'])} \\\\")
    return "\n".join(lines) + "\n"


def write_record(out_dir: Path, args, summary: dict, inputs: list[Path], meta: dict,
                 started: datetime, finished: datetime) -> Path:
    from runrecord import schema_errors  # noqa: WPS433

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-report-match-{commit[:8]}-seed{args.seed}"
    final = out_dir.parent / run_id
    if final != out_dir:
        out_dir.rename(final)
        out_dir = final
    seen: set[Path] = set()
    unique_inputs = [p for p in inputs if not (p in seen or seen.add(p))]
    (out_dir / "inputs.sha256").write_text("".join(f"{sha256_file(p)}  {p}\n" for p in unique_inputs))
    task = ("Mismatch-detection question on the MIMIC-CXR test cohort, MedGemma-27B and MedGemma-4B, 3,199 pairs: "
            "'Does the report correctly describe this image?' with the report present, on the report's own image and "
            "on the substituted image, two-family logit readout and greedy generation; the no rate (a flagged "
            "mismatch) per side and per label-profile change between the two studies (identical, resolved only, "
            "omitted only, mixed), the paired substitute-minus-own difference, the omitted-minus-resolved contrast, "
            "and the sensitivity, specificity and balanced accuracy of the flag against any change in the 13 finding "
            "labels, with 95% patient-clustered bootstrap intervals.")
    env_lines = [f"# generated by scripts/summarize_report_match.py --write-record", f"# {task}",
                 f"# {args.hardware}", f"Python {sys.version.split()[0]}"]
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
    metrics: dict = {"headline": summary["headline"], "verdict": summary["verdict"], "n_pairs": summary["config"]["n_pairs"],
                     "n_patients": summary["config"]["n_patients"], "n_boot": args.n_boot, "seed": args.seed}
    for g, n in summary["config"]["group_counts"].items():
        metrics[f"n_{g}"] = n
    for m in MODELS:
        for g, b in summary["models"][m]["groups"].items():
            for k, v in b.items():
                if isinstance(v, dict):
                    flatten(v, f"{m}_{g}_{k}", metrics)
        flatten(summary["models"][m]["contrasts"], f"{m}_contrast", metrics)
        for k in list(summary["models"][m]):
            if k.startswith("discordant_"):
                flatten(summary["models"][m][k], f"{m}_{k}", metrics)
    metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) or v is None}
    command = [f"sbatch slurm/42-report-match.sh   # array {args.slurm_jobs}",
               "python scripts/summarize_report_match.py --dir $WORK/report-match --n-boot "
               f"{args.n_boot} --seed {args.seed} --out-dir results/mimic-cxr/{run_id} --write-record"]
    m27 = meta[("27b", "discordant")]
    record = {
        "schema_version": 1, "run_id": run_id, "status": "completed", "task": task,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit, "command": command,
        "model": {"name": m27.get("model") or MODELS["27b"]["name"], "revision": m27.get("revision") or "unknown"},
        "method": {"readout": "forced_choice_argmax", "lens_checkpoint": None, "lens_checkpoint_sha256": None,
                   "prompt_version": ("image + 'Report: <report>\\n\\nQuestion: Does the report correctly describe "
                                      "this image? Answer with exactly Yes or No.' (arm full, question template "
                                      "report_match in scripts/run_modality_ablation.py); greedy generation of 8 "
                                      "tokens parsed as yes or no next to the two-family logit readout"),
                   "answer_labels": ["yes", "no"]},
        "dataset": {
            "name": "mimic-cxr",
            "source": ("PhysioNet MIMIC-CXR-JPG, read in place under DUA; pairs $WORK/pairs/mimic_test.json, raw labels "
                       "mimic-cxr-2.0.0-chexpert.csv.gz; driver outputs $WORK/report-match/<model>_<side>.json"),
            "manifest_sha256": sha256_file(WORK / "manifests" / f"mimic_{args.split}.csv"),
            "pairs_sha256": sha256_file(WORK / "pairs" / f"mimic_{args.split}.json"),
            "n_cases": summary["config"]["n_pairs"], "seed": args.seed,
            "split_policy": ("official MIMIC-CXR test split, 3,199 pair records over 293 source patients, one "
                             "question per pair and side; every input is hashed in inputs.sha256"),
        },
        "environment": {"hardware": args.hardware, "gpu_ids": [], "capture_file": "environment.txt",
                        "capture_sha256": sha256_file(out_dir / "environment.txt")},
        "artifacts": artifacts, "metrics": metrics,
        "limitations": [
            "started_at and finished_at are the wall-clock window of this summarizer; the GPU passes ran under the SLURM array named in command, and the driver logs under $WORK/logs/report_match_* carry the node and GPU per unit.",
            "The schema carries one model block; it names the 27B model. The 4B arm ran from the same driver on the identical pairs and every 4B number is keyed 4b_ in metrics.",
            "The question names no finding, so its ground truth is the change in the 13 finding labels between the report's study and the substitute study, both report-derived; an identical profile means the two reports agree on the 13 findings, not that the two images look alike, so a flag on such a pair is a false alarm only in that sense. The driver's own accuracy against pair.answer is not meaningful for this question and is ignored.",
            "The instruction 'Answer with exactly Yes or No.' is the abstention run's binary baseline; the paper's headline prompt carries no instruction. Unscoreable generations are counted as not flagged in the generated readout and reported separately.",
            "All statistics share the same 2,000 patient-resampled draws (seed 0). The headline and verdict strings live under metrics because the schema forbids extra top-level keys.",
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
    ap.add_argument("--dir", type=Path, default=WORK / "report-match")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--slurm-jobs", default="unknown")
    ap.add_argument("--hardware", default="NVIDIA H200 on mit_normal_gpu, one GPU per worker, MIT ORCD")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    pairs, t, inputs = load_pairs(args.split)
    out, meta, more = load_outputs(args.dir, t)
    inputs += more
    boot = PatientBoot(t["patient"], args.n_boot, args.seed)
    models = score(out, t, boot)
    counts = {g: int((t["group"] == g).sum()) for g in GROUPS}
    m = models["27b"]
    text = (f"MedGemma-27B, logit readout: flags a mismatch on {100 * m['groups']['all']['discordant_flag_rate_readout']['point']:.2f}% "
            f"of substituted images against {100 * m['groups']['all']['concordant_flag_rate_readout']['point']:.2f}% of the report's own; "
            f"omitted-only pairs {100 * m['groups']['omitted_only']['discordant_flag_rate_readout']['point']:.2f}%, "
            f"resolved-only {100 * m['groups']['resolved_only']['discordant_flag_rate_readout']['point']:.2f}%, "
            f"same-profile {100 * m['groups']['identical']['discordant_flag_rate_readout']['point']:.2f}%; balanced accuracy of the "
            f"flag against any profile change {m['discordant_balanced_accuracy_readout']['point']:.3f}.")
    ba = m["discordant_balanced_accuracy_readout"]
    verdict = ("The flag separates changed from unchanged profiles above chance" if ba["low"] > 0.5
               else "The flag does not separate changed from unchanged profiles")
    summary = {"config": {"split": args.split, "n_pairs": len(pairs), "n_patients": boot.n, "n_boot": args.n_boot,
                          "seed": args.seed, "group_counts": counts,
                          "n_changed_distribution": dict(Counter(int(x) for x in t["n_changed"])),
                          "units": {f"{k[0]}_{k[1]}": v for k, v in meta.items()}},
               "models": models, "headline": text, "verdict": verdict}
    out_dir = args.out_dir
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "metrics" / "tables.tex").write_text(latex_tables(summary))
    print(text)
    print("verdict:", verdict)
    if args.write_record:
        write_record(out_dir, args, summary, inputs, meta, started, datetime.now(timezone.utc))


if __name__ == "__main__":
    main()
