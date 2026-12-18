#!/usr/bin/env python3
"""P1.2 (C9, kxhA Q3): Re-aggregate report certainty and directional split on 13q instructed generated-answer records.

Uses the exact R11 primary readout (13 finding-specific questions, explicit Yes/No instruction,
generated-answer readout) from work/modalens-runs/all14-instructed/ (41,587 trials, plus
44,786 all-14 sensitivity). Recomputes:
1. CheXpert certainty stratification (certain, certain_positive, certain_negative, hedged [-1], not_mentioned).
2. Directional split on label-changed pairs (neg->pos omitted vs pos->neg resolved).
3. Clinician-lexicon text-level hedging stratification (configs/hedging_lexicon.csv:
   mentioned_certain, hedged grades 1-4, hedged_excluding_threshold, not_mentioned).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from runrecord import schema_errors  # noqa: E402
from summarize_asked_finding_rescoring import (  # noqa: E402
    FINDINGS,
    NO_FINDING_INDEX,
    PatientBoot,
    load_labels,
)
from summarize_report_certainty_and_direction import (  # noqa: E402
    block,
    certainty_analysis,
    direction_analysis,
    strip_vecs,
)
from summarize_report_hedge_lexicon import (  # noqa: E402
    GROUPS as LEX_GROUPS,
    group_masks,
    load_lexicon,
    text_groups,
)

INSTRUCTED_DIR = ROOT / "work" / "modalens-runs" / "all14-instructed"
PAIRS_PATH = ROOT / "work" / "modalens-runs" / "pairs" / "mimic_test.json"
SRC_RUN_JSON = ROOT / "results" / "mimic-cxr" / "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0" / "run.json"
PRESPEC_COMMIT = "3a198ec3b6927c234f89003a434daa659227d27f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_instructed_predictions(t: dict, ids: list[str]) -> tuple[dict, list[Path], int]:
    n = t["finding"].size
    p_c = np.zeros(n, dtype=bool)
    p_d = np.zeros(n, dtype=bool)
    a_c = np.zeros(n, dtype=bool)
    a_d = np.zeros(n, dtype=bool)
    inputs: list[Path] = []
    n_unscoreable = 0

    id_to_pos = {cid: idx for idx, cid in enumerate(ids)}
    for k, (slug, _label) in enumerate(FINDINGS):
        f_fc = INSTRUCTED_DIR / f"{slug}_full_concordant.json"
        f_fd = INSTRUCTED_DIR / f"{slug}_full_discordant.json"
        f_ic = INSTRUCTED_DIR / f"{slug}_image_only_concordant.json"
        f_id = INSTRUCTED_DIR / f"{slug}_image_only_discordant.json"
        inputs.extend([f_fc, f_fd, f_ic, f_id])

        d_fc = {r["case_id"]: r["full_gen"]["gen_answer"] for r in json.loads(f_fc.read_text())["per_case"]}
        d_fd = {r["case_id"]: r["full_gen"]["gen_answer"] for r in json.loads(f_fd.read_text())["per_case"]}
        d_ic = {r["case_id"]: r["image_only_gen"]["gen_answer"] for r in json.loads(f_ic.read_text())["per_case"]}
        d_id = {r["case_id"]: r["image_only_gen"]["gen_answer"] for r in json.loads(f_id.read_text())["per_case"]}

        mask_k = (t["finding"] == k)
        idxs = np.where(mask_k)[0]
        for idx in idxs:
            cid = ids[int(t["pair"][idx])]
            assert cid in id_to_pos
            v_fc, v_fd, v_ic, v_id = d_fc[cid], d_fd[cid], d_ic[cid], d_id[cid]
            for v in (v_fc, v_fd, v_ic, v_id):
                if v not in ("yes", "no"):
                    n_unscoreable += 1
            p_c[idx] = (v_fc == "yes")
            p_d[idx] = (v_fd == "yes")
            a_c[idx] = (v_ic == "yes")
            a_d[idx] = (v_id == "yes")

    return {
        "pc_yes_present": p_c,
        "pd_yes_present": p_d,
        "pc_yes_absent": a_c,
        "pd_yes_absent": a_d,
    }, inputs, n_unscoreable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)

    t, ids, inputs = load_labels("test", 3199)
    pred, more_inputs, n_unscoreable = load_instructed_predictions(t, ids)
    inputs.extend(more_inputs)
    boot = PatientBoot(t["patient"], args.n_boot, args.seed)

    qm_13q = t["finding"] != NO_FINDING_INDEX
    qm_14q = np.ones(t["finding"].size, dtype=bool)

    # Lexicon text-level hedging on 13q
    pairs_raw = json.loads(PAIRS_PATH.read_text())
    pairs_list = pairs_raw["pairs"] if isinstance(pairs_raw, dict) and "pairs" in pairs_raw else pairs_raw
    inputs.append(PAIRS_PATH)
    lexicon = load_lexicon()
    inputs.append(ROOT / "configs" / "hedging_lexicon.csv")
    tg = text_groups(t, ids, pairs_list, lexicon)
    lex_masks = group_masks(tg, qm_13q)
    lex_groups = {g: block(t, pred, lex_masks[g], boot) for g in LEX_GROUPS}

    summary = {
        "experiment": "P1.2 (C9) Report certainty & directional split on 13q instructed generated-answer readout",
        "prespec_commit": PRESPEC_COMMIT,
        "readout": "generated_answer",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "n_patients": boot.n,
        "n_unscoreable_cells": n_unscoreable,
        "real13": {
            "pooled": block(t, pred, qm_13q, boot),
            "certainty": certainty_analysis(t, pred, qm_13q, boot),
            "direction": direction_analysis(t, pred, qm_13q, boot),
            "lexicon_certainty": lex_groups,
        },
        "all14": {
            "pooled": block(t, pred, qm_14q, boot),
            "certainty": certainty_analysis(t, pred, qm_14q, boot),
            "direction": direction_analysis(t, pred, qm_14q, boot),
        },
    }
    summary = strip_vecs(summary)

    work_out = ROOT / "work" / "modalens-runs" / "mitigation-cpu" / "c9_13q"
    work_out.mkdir(parents=True, exist_ok=True)
    (work_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    c13 = summary["real13"]["certainty"]["groups"]
    d13 = summary["real13"]["direction"]["directions"]
    l13 = summary["real13"]["lexicon_certainty"]
    print(f"C9 13q CheXpert hedged (n={c13['hedged']['n']}): present={100*c13['hedged']['conditions']['present']['flip_rate']['point']:.2f}%, "
          f"absent={100*c13['hedged']['conditions']['absent']['flip_rate']['point']:.2f}%")
    print(f"C9 13q CheXpert certain (n={c13['certain']['n']}): present={100*c13['certain']['conditions']['present']['flip_rate']['point']:.2f}%, "
          f"absent={100*c13['certain']['conditions']['absent']['flip_rate']['point']:.2f}%")
    print(f"C9 13q Lexicon hedged (n={l13['hedged']['n']}): present={100*l13['hedged']['conditions']['present']['flip_rate']['point']:.2f}%, "
          f"absent={100*l13['hedged']['conditions']['absent']['flip_rate']['point']:.2f}%")
    print(f"C9 13q Lexicon certain (n={l13['mentioned_certain']['n']}): present={100*l13['mentioned_certain']['conditions']['present']['flip_rate']['point']:.2f}%, "
          f"absent={100*l13['mentioned_certain']['conditions']['absent']['flip_rate']['point']:.2f}%")
    o13 = d13["report_negative_image_positive"]
    r13 = d13["report_positive_image_negative"]
    print(f"C9 13q neg->pos (n={o13['n']}): follow_sub_present={100*o13['conditions']['present']['follows_substitute_label']['point']:.2f}% vs absent={100*o13['conditions']['absent']['follows_substitute_label']['point']:.2f}%")
    print(f"C9 13q pos->neg (n={r13['n']}): follow_sub_present={100*r13['conditions']['present']['follows_substitute_label']['point']:.2f}% vs absent={100*r13['conditions']['absent']['follows_substitute_label']['point']:.2f}%")

    if args.write_record:
        finished = datetime.now(timezone.utc)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        ts = started.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}-mimic-cxr-c9-13q-certainty-{git_commit[:8]}-seed{args.seed}"
        rec_dir = ROOT / "results" / "mimic-cxr" / run_id
        (rec_dir / "metrics").mkdir(parents=True, exist_ok=True)
        art_path = rec_dir / "metrics" / "summary.json"
        art_path.write_text(json.dumps(summary, indent=2) + "\n")

        env_lines = [
            f"python={sys.version.split()[0]}",
            f"numpy={np.__version__}",
            f"prespec_commit={PRESPEC_COMMIT}",
        ]
        (rec_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")

        in_lines = [f"{sha256_file(p)}  {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name}" for p in sorted(set(inputs)) if p.exists()]
        (rec_dir / "inputs.sha256").write_text("\n".join(in_lines) + "\n")

        src_run = json.loads(SRC_RUN_JSON.read_text())
        artifacts = [{
            "name": "metrics/summary.json",
            "path": str(art_path.relative_to(ROOT)),
            "sha256": sha256_file(art_path),
            "size_bytes": art_path.stat().st_size,
            "committed": True,
        }, {
            "name": "inputs.sha256",
            "path": str((rec_dir / "inputs.sha256").relative_to(ROOT)),
            "sha256": sha256_file(rec_dir / "inputs.sha256"),
            "size_bytes": (rec_dir / "inputs.sha256").stat().st_size,
            "committed": True,
        }]
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "task": "P1.2 (C9): Report certainty and directional split on 13q instructed generated-answer trials",
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "git_commit": git_commit,
            "command": ["python3", "scripts/run_c9_13q_certainty.py", "--write-record"],
            "model": src_run["model"],
            "method": {
                "readout": "generated_answer",
                "lens_checkpoint": None,
                "lens_checkpoint_sha256": None,
                "prompt_version": "all14-instructed-v1",
                "answer_labels": ["yes", "no"],
            },
            "dataset": src_run["dataset"],
            "environment": {
                "hardware": "ORCD CPU",
                "gpu_ids": [],
                "capture_file": "environment.txt",
                "capture_sha256": sha256_file(rec_dir / "environment.txt"),
            },
            "artifacts": artifacts,
            "metrics": {
                "hedged_chexpert_present_flip_13q": c13["hedged"]["conditions"]["present"]["flip_rate"]["point"],
                "hedged_chexpert_absent_flip_13q": c13["hedged"]["conditions"]["absent"]["flip_rate"]["point"],
                "hedged_lexicon_present_flip_13q": l13["hedged"]["conditions"]["present"]["flip_rate"]["point"],
                "neg_to_pos_follows_sub_present_13q": o13["conditions"]["present"]["follows_substitute_label"]["point"],
                "pos_to_neg_follows_sub_present_13q": r13["conditions"]["present"]["follows_substitute_label"]["point"],
            },
            "limitations": [
                "Evaluated on report-derived CheXpert labels; clinical ground-truth validation awaits reader study."
            ],
        }
        errs = schema_errors(record)
        assert not errs, f"Schema errors: {errs}"
        (rec_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        chk_lines = [f"{sha256_file(rec_dir / n)}  {n}" for n in ("run.json", "environment.txt", "inputs.sha256")]
        chk_lines.append(f"{sha256_file(art_path)}  metrics/summary.json")
        (rec_dir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n")
        print(f"Wrote schema-valid record: {rec_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
