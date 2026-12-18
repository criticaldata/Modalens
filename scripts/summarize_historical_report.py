#!/usr/bin/env python3
"""Summarize the explicit historical-report prompt (slurm/41-historical-report.sh).

Inputs: $WORK/historical-report/full_{concordant,discordant}.json written by
scripts/run_modality_ablation.py --report-transform historical_report --generate 8 (arm
`full`, 3,199 test cases, 293 patients). The prefix and the answer instruction the driver
used are read back from the files and repeated in the summary.

Per side: format compliance of the generated answer, agreement between the generated answer
and the logit readout, accuracy and balanced accuracy under both readouts (the same block
scripts/summarize_readout_validation.py writes). Pairing the two sides: the flip rate under
the logit readout, under the yes/no family mass and under the generated answer.

Paired differences of the readout flip rate, per case on the same cases:
  * ``vs_full``            the plain full report, cell B, per-case flips from the
                           modality-order store (final-layer yes/no logits, image_first, 1.41%)
  * ``vs_report_removed``  image + question, cell D, per-case predictions from the cell D
                           record's metrics (10.28%)
and, when $WORK/readout-validation holds them, against the two matched conditions that carry
the same answer instruction and the same generated readout:
  * ``vs_full_instr``        plain report + 'Answer with exactly Yes or No.'
  * ``vs_image_only_instr``  no report + the same instruction
for which the generated and family flip rates are compared as well.

Every interval is a patient-clustered percentile bootstrap (2,000 draws, seed 0), the same
draws reused for every statistic so paired differences sit on matched resamples.

    python scripts/summarize_historical_report.py --dir $WORK/historical-report \
        --out summary.json --per-case per_case.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize_readout_validation import (  # noqa: E402
    ClusterBoot, columns, flips, mean, paired, public, summarize_condition,
)
from summarize_text_controls import (  # noqa: E402
    DEFAULT_CELL_B, DEFAULT_CELL_D, cell_b_flips, cell_d_flips, sha256,
)

DEFAULT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/historical-report")
DEFAULT_READOUT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/readout-validation")
SIDES = ("concordant", "discordant")


def load_pair(d: Path, stem: str) -> tuple[dict, dict, dict[str, str]]:
    fc, fd = d / f"{stem}_concordant.json", d / f"{stem}_discordant.json"
    for p in (fc, fd):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    c, dd = json.loads(fc.read_text()), json.loads(fd.read_text())
    ids_c = [r["case_id"] for r in c["per_case"]]
    ids_d = [r["case_id"] for r in dd["per_case"]]
    if ids_c != ids_d:
        raise SystemExit(f"{stem}: the two sides ran different cases or a different order")
    return c, dd, {str(fc): sha256(fc), str(fd): sha256(fd)}


def reference_flip_block(flip: np.ndarray, ref: np.ndarray, boot: ClusterBoot) -> dict:
    diff = flip - ref
    ci = boot.mean_ci(diff)
    return {
        "reference_flip_rate_on_same_cases": mean(ref),
        "reference_flip_rate_ci95": boot.mean_ci(ref),
        "paired_difference": mean(diff),
        "paired_difference_ci95": ci,
        "significant": not (ci[0] <= 0.0 <= ci[1]),
        "n_cases": int(len(diff)),
    }


def flatten(summary: dict) -> dict:
    flat: dict = {}
    for name, s in summary["conditions"].items():
        for k in ("n_scoreable", "format_compliance", "agreement_all", "agreement_scoreable",
                  "agreement_readout_vs_family", "p_two_families_mean", "top1_in_yes_or_no_family",
                  "accuracy_readout", "balanced_accuracy_readout", "accuracy_family",
                  "balanced_accuracy_family", "accuracy_generated_scoreable",
                  "balanced_accuracy_generated_scoreable", "n_first_step_readout_mismatch"):
            flat[f"{name}_{k}"] = s[k]
            if f"{k}_ci95" in s:
                flat[f"{name}_{k}_ci95_low"], flat[f"{name}_{k}_ci95_high"] = s[f"{k}_ci95"]
    f = summary["flips"]
    for k in ("n_flips_readout", "flip_rate_readout", "n_flips_family", "flip_rate_family",
              "n_both_scoreable", "n_flips_generated", "flip_rate_generated",
              "flip_rate_generated_3way", "flip_indicator_agreement_on_both_scoreable"):
        flat[f"historical_{k}"] = f[k]
        if f"{k}_ci95" in f:
            flat[f"historical_{k}_ci95_low"], flat[f"historical_{k}_ci95_high"] = f[f"{k}_ci95"]
    for name, r in summary["readout_flip_vs_reference"].items():
        flat[f"historical_{name}_reference_flip_rate"] = r["reference_flip_rate_on_same_cases"]
        flat[f"historical_{name}_paired_difference"] = r["paired_difference"]
        flat[f"historical_{name}_paired_difference_ci95_low"] = r["paired_difference_ci95"][0]
        flat[f"historical_{name}_paired_difference_ci95_high"] = r["paired_difference_ci95"][1]
        flat[f"historical_{name}_significant"] = r["significant"]
    for name, p in summary["paired_differences_all_readouts"].items():
        for k in ("readout_difference", "family_difference", "generated_difference",
                  "generated_3way_difference"):
            flat[f"historical_{name}_{k}"] = p[k]
            flat[f"historical_{name}_{k}_ci95_low"], flat[f"historical_{name}_{k}_ci95_high"] = p[f"{k}_ci95"]
        flat[f"historical_{name}_readout_significant"] = p["readout_significant"]
        flat[f"historical_{name}_family_significant"] = p["family_significant"]
        flat[f"historical_{name}_generated_significant"] = p["generated_significant"]
    flat["n_cases"] = summary["n_cases"]
    flat["n_patients"] = summary["n_patients"]
    flat["n_boot"] = summary["n_boot"]
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in flat.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--readout-dir", type=Path, default=DEFAULT_READOUT_DIR,
                    help="readout-validation outputs; the matched instruction conditions are "
                         "optional references and are skipped when absent")
    ap.add_argument("--cell-b-store", type=Path, default=DEFAULT_CELL_B)
    ap.add_argument("--cell-d-metrics", type=Path, default=DEFAULT_CELL_D)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-case", type=Path, default=None,
                    help="CSV of per-case readouts, parsed answers, family masses, top-1 ids and "
                         "the reference flips (no generated text, so it can be committed)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    c, d, files = load_pair(args.dir, "full")
    for side, run in (("concordant", c), ("discordant", d)):
        if run["report_transform"] != "historical_report":
            raise SystemExit(f"{side}: report_transform is {run['report_transform']!r}")
        if run["image_side"] != side:
            raise SystemExit(f"{side}: file carries image_side={run['image_side']!r}")
        if not run.get("generate"):
            raise SystemExit(f"{side}: run has no generation block, was --generate passed?")
    pc0 = c["per_case"]
    ids = [r["case_id"] for r in pc0]
    groups = np.array([r["patient"] for r in pc0])
    truth = np.array([r["answer"] for r in pc0], dtype=object)
    truth_other = np.array([r["discordant_answer"] for r in pc0], dtype=object)
    gen_meta = c["generate"]
    family_ids = set(gen_meta["yes_family_ids"].values()) | set(gen_meta["no_family_ids"].values())
    boot = ClusterBoot(groups, args.n_boot, args.seed)
    print(f"{len(ids)} cases, {boot.n_groups} patients", flush=True)

    cols = {"concordant": columns(c, "full"), "discordant": columns(d, "full")}
    conditions = {}
    for side in SIDES:
        s = summarize_condition(cols[side], truth, truth_other, side, family_ids, boot)
        conditions[f"historical_{side}"] = s
        print(f"historical_{side:11s} compliance={s['format_compliance']:.4f} "
              f"agree={s['agreement_scoreable']:.4f} acc_r={s['accuracy_readout']:.4f} "
              f"BA_r={s['balanced_accuracy_readout']:.4f} BA_g={s['balanced_accuracy_generated_scoreable']:.4f}",
              flush=True)
    fl = flips(cols["concordant"], cols["discordant"], boot)
    print(f"flips historical readout={fl['flip_rate_readout']:.4f} "
          f"CI={[round(x, 4) for x in fl['flip_rate_readout_ci95']]} "
          f"family={fl['flip_rate_family']:.4f} generated={fl['flip_rate_generated']:.4f} "
          f"CI={[round(x, 4) for x in fl['flip_rate_generated_ci95']]} (n_both={fl['n_both_scoreable']})",
          flush=True)

    # the two references the paper's factorial already fixes, on the same cases
    refs_raw = {"full": cell_b_flips(args.cell_b_store),
                "report_removed": cell_d_flips(args.cell_d_metrics)}
    ref_arrays = {name: np.array([ref[i] for i in ids], dtype=float) for name, ref in refs_raw.items()}
    vs_ref = {name: reference_flip_block(fl["_flip_r"], arr, boot) for name, arr in ref_arrays.items()}
    for name, r in vs_ref.items():
        print(f"vs {name:16s} ref={r['reference_flip_rate_on_same_cases']:.4f} "
              f"diff={r['paired_difference']:+.4f} CI={[round(x, 4) for x in r['paired_difference_ci95']]} "
              f"{'SIG' if r['significant'] else 'ns'}", flush=True)

    # matched instruction conditions from the readout validation, when present
    matched: dict = {}
    matched_meta: dict = {}
    for arm in ("full", "image_only"):
        fc = args.readout_dir / f"{arm}_concordant_instr.json"
        fd = args.readout_dir / f"{arm}_discordant_instr.json"
        if not (fc.exists() and fd.exists()):
            continue
        rc, rd = json.loads(fc.read_text()), json.loads(fd.read_text())
        if [r["case_id"] for r in rc["per_case"]] != ids or [r["case_id"] for r in rd["per_case"]] != ids:
            raise SystemExit(f"{arm}_instr: case order differs from the historical run")
        files[str(fc)], files[str(fd)] = sha256(fc), sha256(fd)
        ref_fl = flips(columns(rc, arm), columns(rd, arm), boot)
        matched[f"vs_{arm}_instr"] = paired(fl, ref_fl, boot)
        matched_meta[f"{arm}_instr"] = {
            "flip_rate_readout": ref_fl["flip_rate_readout"],
            "flip_rate_readout_ci95": ref_fl["flip_rate_readout_ci95"],
            "flip_rate_family": ref_fl["flip_rate_family"],
            "flip_rate_generated": ref_fl["flip_rate_generated"],
            "n_both_scoreable": ref_fl["n_both_scoreable"],
        }
        p = matched[f"vs_{arm}_instr"]
        print(f"vs {arm}_instr readout={p['readout_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['readout_difference_ci95']]} "
              f"family={p['family_difference']:+.4f} generated={p['generated_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['generated_difference_ci95']]}", flush=True)

    transform = c["transform"]
    summary = {
        "experiment": "MIMIC-CXR explicit historical-report prompt (reviews 3 and 4, item 8)",
        "n_cases": len(ids), "n_patients": int(boot.n_groups),
        "n_boot": args.n_boot, "seed": args.seed, "bootstrap_unit": "patient (MIMIC subject id)",
        "prefix_text": transform["prefix_text"],
        "prefix_placement": transform["prefix_placement"],
        "answer_instruction": c["answer_instruction"],
        "answer_instruction_placement": c["answer_instruction_placement"],
        "prompt_template": c["prompt_templates"]["full"],
        "readout_token_ids": gen_meta["readout_token_ids"],
        "yes_family_ids": gen_meta["yes_family_ids"], "no_family_ids": gen_meta["no_family_ids"],
        "generated_answer_rule": gen_meta["generated_answer_rule"],
        "max_new_tokens": gen_meta["max_new_tokens"],
        "mean_tokens_report": transform["mean_tokens_report"],
        "conditions": conditions,
        "flips": public(fl),
        "readout_flip_vs_reference": vs_ref,
        "references": {
            "full": {"source": str(args.cell_b_store), "sha256": sha256(args.cell_b_store),
                     "flip_rate": float(np.mean(list(refs_raw["full"].values()))),
                     "n": len(refs_raw["full"]),
                     "readout": "final-layer yes/no logits of the modality-order store, image_first (cell B)"},
            "report_removed": {"source": str(args.cell_d_metrics),
                               "flip_rate": float(np.mean(list(refs_raw["report_removed"].values()))),
                               "n": len(refs_raw["report_removed"]),
                               "readout": "forced-choice argmax, image + question, cell D record"},
            **{k: {"source": str(args.readout_dir), **v} for k, v in matched_meta.items()},
        },
        "paired_differences_all_readouts": matched,
        "inputs": files,
    }
    summary["metrics_scalars"] = flatten(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")

    if args.per_case:
        header = ["case_id", "patient", "answer", "discordant_answer"]
        for side in SIDES:
            header += [f"{side}_readout", f"{side}_family", f"{side}_gen", f"{side}_p_yes_family",
                       f"{side}_p_no_family", f"{side}_top1_id"]
        header += ["flip_readout", "flip_generated", "cell_b_flip", "cell_d_flip"]
        with args.per_case.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i, cid in enumerate(ids):
                row = [cid, groups[i], truth[i], truth_other[i]]
                for side in SIDES:
                    x = cols[side]
                    row += [x["readout"][i], x["family"][i], x["gen"][i] or "unscoreable",
                            f"{x['p_yes'][i]:.6f}", f"{x['p_no'][i]:.6f}", int(x["top1_id"][i])]
                row += [int(fl["_flip_r"][i]), int(fl["_flip_g"][i]) if fl["_both"][i] else "unscoreable",
                        int(ref_arrays["full"][i]), int(ref_arrays["report_removed"][i])]
                w.writerow(row)
        print(f"wrote {args.per_case}")


if __name__ == "__main__":
    main()
