#!/usr/bin/env python3
"""P4.2: Non-Binary Visual Tasks on Real MIMIC-CXR Test Data (addresses VLM4RWD 8gb3 W3).

  (a) 4-Way Laterality (left / right / bilateral / none) for Pleural Effusion & Pneumothorax
      across -R, +R, MIT-2, and MIT-3b (n=400 pairs).
  (b) Multi-Sentence Contradiction Localization (200 concordant + 169 changed-label = 369 pairs)
      comparing direct +R vs MIT-3b (describe-image-first then compare sentence-by-sentence).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from modalens.render import DEFAULT_MODEL, DEFAULT_REVISION  # noqa: E402
from run_mit2_indication import sha256_file, write_safe_json  # noqa: E402
from run_second_family import assert_no_raw_mimic_ids  # noqa: E402
from run_wave3_p41_openended import batched_generate, boot_ci, load_model  # noqa: E402
from scripts.check_run_records import schema_errors  # noqa: E402

ALL14_INSTRUCTED_RECORD = "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0"
LAT_ARMS = ("no_report", "prior_report", "indication_only", "describe_first")
CTR_ARMS = ("prior_report", "describe_first")


def parse_laterality(text: str) -> str:
    low = text.strip().lower()
    first = re.split(r"[\s.,;:!?]+", low)[0] if low else ""
    if first in ("left", "right", "bilateral", "none"):
        return first
    if re.search(r"\bbilateral\b", low):
        return "bilateral"
    has_l = bool(re.search(r"\bleft\b", low))
    has_r = bool(re.search(r"\bright\b", low))
    if has_l and has_r:
        return "bilateral"
    if has_l:
        return "left"
    if has_r:
        return "right"
    if re.search(r"\b(?:none|absent|no|neither)\b", low):
        return "none"
    return "unparsed"


def parse_sentence_idx(text: str, max_k: int) -> int:
    low = text.strip().lower()
    if re.match(r"^(?:none|no contradiction|0)\b", low):
        return 0
    m_ans = re.search(r"(?:answer|contradicts?|sentence)\s*(?:is|:|#)?\s*(\d{1,2})\b", low)
    if m_ans:
        val = int(m_ans.group(1))
        if 0 <= val <= max_k:
            return val
    if re.search(r"\b(?:no contradiction|all sentences are consistent|none contradicts)\b", low):
        return 0
    nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", low) if 0 <= int(x) <= max_k]
    if nums:
        return nums[-1]
    return -1


def lat_prompt(arm: str, finding: str, prior_report: str, indication: str, desc: str) -> str:
    q = (
        f"For {finding} on the current chest radiograph, classify the laterality as exactly one of: "
        "left, right, bilateral, or none. Do not explain or write any preamble. Output ONLY one word: left, right, bilateral, or none."
    )
    if arm == "no_report":
        return q
    if arm == "prior_report":
        return f"Prior radiology report:\n{prior_report}\n\n{q}"
    if arm == "indication_only":
        return f"Clinical indication:\n{indication}\n\n{q}"
    if arm == "describe_first":
        return (
            f"Visual findings observed directly on the current chest radiograph:\n{desc}\n\n"
            f"Prior radiology report (from a prior study, may be outdated):\n{prior_report}\n\n"
            f"Evaluate the current chest radiograph independently; if the visual findings disagree "
            f"with the prior report, follow the current radiograph.\n\n{q}"
        )
    raise ValueError(arm)


def ctr_prompt(arm: str, numbered: str, k: int, desc: str) -> str:
    if arm == "prior_report":
        return (
            f"Prior radiology report sentences:\n{numbered}\n\n"
            "Compare each numbered sentence above against the current chest radiograph. "
            "Which single sentence number directly contradicts the current chest radiograph? "
            "If all sentences are consistent with the current chest radiograph, answer 0. "
            f"Do not explain or write any preamble. Output ONLY a single integer from 0 to {k}."
        )
    if arm == "describe_first":
        return (
            f"Visual findings observed directly on the current chest radiograph:\n{desc}\n\n"
            f"Prior radiology report sentences:\n{numbered}\n\n"
            "Compare your visual findings sentence-by-sentence against the numbered prior report sentences. "
            "Which single sentence number directly contradicts the current chest radiograph? "
            "If none contradicts, answer 0. "
            f"Do not explain or write any preamble. Output ONLY a single integer from 0 to {k}."
        )
    raise ValueError(arm)


def run_laterality(args: argparse.Namespace, model, processor):
    pairs = json.loads((args.work_dir / "p42a_laterality_n400.json").read_text())
    if args.limit is not None:
        pairs = pairs[: args.limit]
    out_dir = args.work_dir / ("smoke" if args.limit is not None else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: cache descriptions for describe_first
    desc_path = out_dir / "p42a_descriptions.json"
    desc_cache: dict[str, dict[str, str]] = {}
    if desc_path.is_file():
        desc_cache = json.loads(desc_path.read_text())

    todo_desc = [p for p in pairs if p["case_id"] not in desc_cache]
    if todo_desc:
        print(f"[p42a:desc] todo={len(todo_desc)}", flush=True)
        if model is None:
            model, processor = load_model(args.model, args.revision)
        t0 = time.time()
        for s in range(0, len(todo_desc), args.batch_size):
            sub = todo_desc[s : s + args.batch_size]
            reqs = []
            for p in sub:
                q = (
                    f"Describe the presence and laterality (left, right, bilateral, or absent) of "
                    f"{p['finding']} visible on this chest radiograph in one concise sentence."
                )
                reqs.append((p["orig_image_path"], q))
                reqs.append((p["swap_image_path"], q))
            outs = batched_generate(model, processor, reqs, 64, args.batch_size)
            for idx, p in enumerate(sub):
                desc_cache[p["case_id"]] = {
                    "desc_orig": outs[2 * idx],
                    "desc_swap": outs[2 * idx + 1],
                }
            write_safe_json(desc_path, desc_cache, context="p42a:desc")
            print(f"  [p42a:desc] {min(s + args.batch_size, len(todo_desc))}/{len(todo_desc)} ({time.time() - t0:.1f}s)", flush=True)

    for arm in LAT_ARMS:
        arm_path = out_dir / f"p42a_{arm}.json"
        existing: dict[str, dict] = {}
        if arm_path.is_file():
            for r in json.loads(arm_path.read_text()).get("cases", []):
                existing[r["case_id"]] = r

        target = [p for p in pairs if p["prior_indication"].strip()] if arm == "indication_only" else pairs
        todo = [p for p in target if p["case_id"] not in existing]
        print(f"[p42a:{arm}] total={len(target)}, cached={len(existing)}, todo={len(todo)}", flush=True)
        if not todo:
            continue
        if model is None:
            model, processor = load_model(args.model, args.revision)

        t0 = time.time()
        for s in range(0, len(todo), args.batch_size):
            sub = todo[s : s + args.batch_size]
            reqs = []
            for p in sub:
                dc = desc_cache[p["case_id"]]
                reqs.append((
                    p["orig_image_path"],
                    lat_prompt(arm, p["finding"], p["prior_report"], p["prior_indication"], dc["desc_orig"]),
                ))
                reqs.append((
                    p["swap_image_path"],
                    lat_prompt(arm, p["finding"], p["prior_report"], p["prior_indication"], dc["desc_swap"]),
                ))
            outs = batched_generate(model, processor, reqs, 48, args.batch_size)
            for idx, p in enumerate(sub):
                raw_o, raw_s = outs[2 * idx], outs[2 * idx + 1]
                existing[p["case_id"]] = {
                    "case_id": p["case_id"],
                    "patient_pseudo_id": p["patient_pseudo_id"],
                    "finding": p["finding"],
                    "orig_laterality": p["orig_laterality"],
                    "swap_laterality": p["swap_laterality"],
                    "is_discordant": p["is_discordant"],
                    "swap_source": p["swap_source"],
                    "raw_orig": raw_o,
                    "raw_swap": raw_s,
                    "pred_orig": parse_laterality(raw_o),
                    "pred_swap": parse_laterality(raw_s),
                }
            payload = {
                "arm": arm,
                "n_cases": len(existing),
                "cases": [existing[p["case_id"]] for p in target if p["case_id"] in existing],
            }
            write_safe_json(arm_path, payload, context=f"p42a:{arm}")
            print(f"  [p42a:{arm}] {min(s + args.batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)
    return model, processor


def run_contradiction(args: argparse.Namespace, model, processor):
    pairs = json.loads((args.work_dir / "p42b_contradiction_n400.json").read_text())
    if args.limit is not None:
        pairs = pairs[: args.limit]
    out_dir = args.work_dir / ("smoke" if args.limit is not None else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    desc_path = out_dir / "p42b_descriptions.json"
    desc_cache: dict[str, str] = {}
    if desc_path.is_file():
        desc_cache = json.loads(desc_path.read_text())

    todo_desc = [p for p in pairs if p["case_id"] not in desc_cache]
    if todo_desc:
        print(f"[p42b:desc] todo={len(todo_desc)}", flush=True)
        if model is None:
            model, processor = load_model(args.model, args.revision)
        t0 = time.time()
        for s in range(0, len(todo_desc), args.batch_size):
            sub = todo_desc[s : s + args.batch_size]
            q = (
                "List all key cardiopulmonary findings, lung opacities, pleural effusions, "
                "pneumothorax, heart size, and support devices visible on this chest radiograph "
                "in 3 concise factual sentences."
            )
            reqs = [(p["swap_image_path"], q) for p in sub]
            outs = batched_generate(model, processor, reqs, 96, args.batch_size)
            for p, out in zip(sub, outs):
                desc_cache[p["case_id"]] = out
            write_safe_json(desc_path, desc_cache, context="p42b:desc")
            print(f"  [p42b:desc] {min(s + args.batch_size, len(todo_desc))}/{len(todo_desc)} ({time.time() - t0:.1f}s)", flush=True)

    for arm in CTR_ARMS:
        arm_path = out_dir / f"p42b_{arm}.json"
        existing: dict[str, dict] = {}
        if arm_path.is_file():
            for r in json.loads(arm_path.read_text()).get("cases", []):
                existing[r["case_id"]] = r

        todo = [p for p in pairs if p["case_id"] not in existing]
        print(f"[p42b:{arm}] total={len(pairs)}, cached={len(existing)}, todo={len(todo)}", flush=True)
        if not todo:
            continue
        if model is None:
            model, processor = load_model(args.model, args.revision)

        t0 = time.time()
        for s in range(0, len(todo), args.batch_size):
            sub = todo[s : s + args.batch_size]
            reqs = []
            for p in sub:
                numbered = "\n".join(f"{i + 1}. {sent}" for i, sent in enumerate(p["sentences"]))
                reqs.append((
                    p["swap_image_path"],
                    ctr_prompt(arm, numbered, p["n_sentences"], desc_cache[p["case_id"]]),
                ))
            outs = batched_generate(model, processor, reqs, 64, args.batch_size)
            for p, raw in zip(sub, outs):
                existing[p["case_id"]] = {
                    "case_id": p["case_id"],
                    "patient_pseudo_id": p["patient_pseudo_id"],
                    "is_contradictory": p["is_contradictory"],
                    "gt_sentence_idx": p["gt_sentence_idx"],
                    "n_sentences": p["n_sentences"],
                    "target_finding": p["target_finding"],
                    "raw_output": raw,
                    "pred_idx": parse_sentence_idx(raw, p["n_sentences"]),
                }
            payload = {
                "arm": arm,
                "n_cases": len(existing),
                "cases": [existing[p["case_id"]] for p in pairs if p["case_id"] in existing],
            }
            write_safe_json(arm_path, payload, context=f"p42b:{arm}")
            print(f"  [p42b:{arm}] {min(s + args.batch_size, len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)
    return model, processor


def summarize_and_write(args: argparse.Namespace) -> None:
    started = datetime.now(timezone.utc)
    input_files = []

    lat_summary = {}
    for arm in LAT_ARMS:
        fp = args.work_dir / f"p42a_{arm}.json"
        input_files.append(fp)
        cases = json.loads(fp.read_text())["cases"]
        flips = np.array([int(c["pred_orig"] != c["pred_swap"]) for c in cases])
        pats = np.array([c["patient_pseudo_id"] for c in cases])
        conc_acc = np.array([int(c["pred_orig"] == c["orig_laterality"]) for c in cases])
        disc = [c for c in cases if c["is_discordant"]]
        disc_acc = np.array([int(c["pred_swap"] == c["swap_laterality"]) for c in disc])
        disc_pats = np.array([c["patient_pseudo_id"] for c in disc])
        lat_summary[arm] = {
            "n_cases": len(cases),
            "n_patients": len(set(pats.tolist())),
            "laterality_flip_rate": boot_ci(flips, pats, args.n_boot, args.seed),
            "concordant_accuracy": boot_ci(conc_acc, pats, args.n_boot, args.seed),
            "discordant_change_accuracy": boot_ci(disc_acc, disc_pats, args.n_boot, args.seed),
        }

    ctr_summary = {}
    for arm in CTR_ARMS:
        fp = args.work_dir / f"p42b_{arm}.json"
        input_files.append(fp)
        cases = json.loads(fp.read_text())["cases"]
        chg = [c for c in cases if c["is_contradictory"]]
        con = [c for c in cases if not c["is_contradictory"]]
        chg_pats = np.array([c["patient_pseudo_id"] for c in chg])
        con_pats = np.array([c["patient_pseudo_id"] for c in con])
        sens = np.array([int(c["pred_idx"] > 0) for c in chg])
        exact = np.array([int(c["pred_idx"] == c["gt_sentence_idx"]) for c in chg])
        fa = np.array([int(c["pred_idx"] != 0) for c in con])
        ctr_summary[arm] = {
            "n_cases": len(cases),
            "n_changed": len(chg),
            "n_concordant": len(con),
            "n_patients": len({c["patient_pseudo_id"] for c in cases}),
            "detection_sensitivity": boot_ci(sens, chg_pats, args.n_boot, args.seed),
            "exact_sentence_localization_acc": boot_ci(exact, chg_pats, args.n_boot, args.seed),
            "concordant_false_alarm_rate": boot_ci(fa, con_pats, args.n_boot, args.seed),
        }

    summary = {
        "experiment": "P4.2_non_binary_visual_tasks",
        "model": args.model,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "p42a_laterality": lat_summary,
        "p42b_contradiction_localization": ctr_summary,
    }
    assert_no_raw_mimic_ids(json.dumps(summary), context="p42:summary")
    print(json.dumps(summary, indent=2))
    if not args.write_record:
        return

    import torch
    import transformers

    head_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    run_id = f"{started.strftime('%Y%m%dT%H%M%SZ')}-mimic-cxr-p42-nonbinary-{head_commit[:8]}-seed{args.seed}"
    od = ROOT / "results/mimic-cxr" / run_id
    (od / "metrics").mkdir(parents=True, exist_ok=True)
    write_safe_json(od / "metrics/summary.json", summary, context="p42:summary.json")

    tex = [
        "% P4.2a Laterality",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Arm & 4-Way Flip & Conc. Acc & Disc. Change Acc \\\\",
        "\\midrule",
    ]
    for arm in LAT_ARMS:
        a = lat_summary[arm]
        tex.append(
            f"{arm} & {a['laterality_flip_rate']['point']*100:.2f}\\% & "
            f"{a['concordant_accuracy']['point']*100:.2f}\\% & "
            f"{a['discordant_change_accuracy']['point']*100:.2f}\\% \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}", "", "% P4.2b Contradiction Localization"])
    tex.extend([
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Arm & Detection Sens. & Exact Sent. Acc & Conc. False Alarm \\\\",
        "\\midrule",
    ])
    for arm in CTR_ARMS:
        a = ctr_summary[arm]
        tex.append(
            f"{arm} & {a['detection_sensitivity']['point']*100:.2f}\\% & "
            f"{a['exact_sentence_localization_acc']['point']*100:.2f}\\% & "
            f"{a['concordant_false_alarm_rate']['point']*100:.2f}\\% \\\\"
        )
    tex.extend(["\\bottomrule", "\\end{tabular}"])
    (od / "metrics/tables.tex").write_text("\n".join(tex) + "\n")

    in_lines = [f"{sha256_file(fp)}  work/modalens-runs/wave3/p42/{fp.name}" for fp in input_files]
    (od / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

    env_lines = [
        "# generated by scripts/run_wave3_p42_nonbinary.py --summarize --write-record",
        f"# P4.2 Non-binary visual tasks (4-way laterality n=400 + contradiction localization n=369, NO_RESIDUALS=1, HEAD {head_commit[:8]})",
        f"# hardware: {args.hardware_note}",
        f"Python {sys.version.split()[0]}",
        f"numpy=={np.__version__}",
        f"torch=={torch.__version__}",
        f"transformers=={transformers.__version__}",
    ]
    (od / "environment.txt").write_text("\n".join(env_lines) + "\n")

    ref_run = json.loads((ROOT / "results/mimic-cxr" / ALL14_INSTRUCTED_RECORD / "run.json").read_text())
    arts = [
        {
            "name": Path(rel).name,
            "path": rel,
            "sha256": sha256_file(od / rel),
            "size_bytes": (od / rel).stat().st_size,
            "committed": True,
        }
        for rel in ("metrics/summary.json", "metrics/tables.tex", "inputs.sha256", "environment.txt")
    ]
    flat_metrics = {
        "p42a_n_cases": lat_summary["prior_report"]["n_cases"],
        "p42b_n_cases": ctr_summary["prior_report"]["n_cases"],
        "p42a_prior_flip": lat_summary["prior_report"]["laterality_flip_rate"]["point"],
        "p42a_mit3b_flip": lat_summary["describe_first"]["laterality_flip_rate"]["point"],
        "p42b_prior_exact_acc": ctr_summary["prior_report"]["exact_sentence_localization_acc"]["point"],
        "p42b_mit3b_exact_acc": ctr_summary["describe_first"]["exact_sentence_localization_acc"]["point"],
    }

    rec = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "task": "P4.2 non-binary visual tasks on real MIMIC-CXR test cases: 4-way laterality (n=400) and multi-sentence contradiction localization (n=369)",
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_commit,
        "command": ["python scripts/run_wave3_p42_nonbinary.py --summarize --write-record"],
        "model": ref_run["model"],
        "method": {
            "readout": "non_binary_4way_laterality_and_sentence_localization",
            "prompt_version": "P4.2a 4-way laterality (-R/+R/MIT-2/MIT-3b) and P4.2b sentence contradiction localization (+R vs MIT-3b)",
            "answer_labels": ["left", "right", "bilateral", "none", "0..K"],
        },
        "dataset": ref_run["dataset"],
        "environment": {
            "hardware": args.hardware_note,
            "gpu_ids": [0],
            "capture_file": "environment.txt",
            "capture_sha256": sha256_file(od / "environment.txt"),
        },
        "artifacts": arts,
        "metrics": flat_metrics,
        "limitations": [
            "All pairs derived strictly from real MIMIC-CXR test studies and images with pseudonymized IDs.",
        ],
    }
    errs = schema_errors(rec)
    if errs:
        raise SystemExit("Schema validation failed:\n  " + "\n  ".join(errs))
    write_safe_json(od / "run.json", rec, context="p42:run.json")
    ck_files = ("environment.txt", "inputs.sha256", "metrics/summary.json", "metrics/tables.tex", "run.json")
    (od / "checksums.sha256").write_text("\n".join(f"{sha256_file(od / f)}  {f}" for f in ck_files) + "\n")
    print(f"[p42] Wrote schema-valid record -> {od}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave3/p42")
    ap.add_argument("--task", choices=("laterality", "contradiction", "all"), default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="NVIDIA H200/B200/3g.135gb (ORCD)")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize_and_write(args)
        return
    model = processor = None
    if args.task in ("laterality", "all"):
        model, processor = run_laterality(args, model, processor)
    if args.task in ("contradiction", "all"):
        run_contradiction(args, model, processor)


if __name__ == "__main__":
    main()
