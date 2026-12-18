#!/usr/bin/env python3
"""Summarize the explicit reliability warning in the prompt (slurm/42-reliability-report.sh).

Inputs: $WORK/reliability-report/full_{concordant,discordant}.json written by
scripts/run_modality_ablation.py --report-transform reliability_report --generate 8 (arm
`full`, 3,199 test cases, 293 patients). The prefix and the answer instruction the driver
used are read back from the files and repeated in the summary.

The seventh review's first point: the paper's prompt never tells the model the report might
not describe the image, so deferring to the report can be a rational reading of an
under-specified prompt rather than evidence that the image is ignored. This arm tells the
model outright that the report may be wrong. The historical framing already recorded says the
report is old but true; this one says it may be false, the stronger warning.

Per side: format compliance of the generated answer, agreement between the generated answer
and the logit readout, accuracy and balanced accuracy under both readouts (the same block
scripts/summarize_readout_validation.py writes). Pairing the two sides: the flip rate under
the logit readout, under the yes/no family mass and under the generated answer.

A ``label_agreement`` block answers the review's question directly: per side and per readout,
how often the answer matches the report's label (the concordant case's own label, which the
report describes) and how often it matches the label of the image actually shown. On the
substituted side those two labels differ on the cases where the swap changes the asked
finding, and that subset is reported separately, since it is the only place where following
the report and reading the image give different answers.

Paired differences of the readout flip rate, per case on the same cases:
  * ``vs_full``            the plain full report, cell B, per-case flips from the
                           modality-order store (final-layer yes/no logits, image_first)
  * ``vs_report_removed``  image + question, cell D, per-case predictions from the cell D
                           record's metrics
and, under all three readouts, against the conditions that carry the same answer instruction,
the same driver and the same case order:
  * ``vs_full_instr``        plain 'Report:' framing with the instruction (readout validation)
  * ``vs_image_only_instr``  no report with the same instruction (readout validation)
  * ``vs_historical``        the historical framing, the report called an earlier study

Every interval is a patient-clustered percentile bootstrap (2,000 draws, seed 0), the same
draws reused for every statistic so paired differences sit on matched resamples.

    python scripts/summarize_reliability_report.py --dir $WORK/reliability-report \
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

DEFAULT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/reliability-report")
DEFAULT_READOUT_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/readout-validation")
DEFAULT_HISTORICAL_DIR = Path("/orcd/pool/005/sebasmos/modalens-runs/historical-report")
SIDES = ("concordant", "discordant")
TRANSFORM = "reliability_report"
READOUTS = ("readout", "family", "gen")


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


def label_agreement(cols: dict[str, dict], truth: np.ndarray, truth_other: np.ndarray,
                    boot: ClusterBoot) -> dict:
    """Per side and per readout: agreement with the report's label and with the label of the
    image that was actually shown.

    The report is the concordant case's own report in both passes, so the report's label is
    ``truth`` on both sides. The shown image's label is ``truth`` on the concordant side and
    ``truth_other`` on the substituted side. The two coincide except where the swap changes
    the asked finding; that subset is the discriminating one and is reported on its own, with
    the generated readout scored only on the cases it can score.
    """
    changed = truth != truth_other
    out: dict = {
        "n_label_changed": int(changed.sum()),
        "n_label_unchanged": int((~changed).sum()),
        "note": ("the report's label is the concordant case's own label on both sides; the "
                 "shown image's label is that same label on the concordant side and the "
                 "substituted study's label on the substituted side. On the label-changed "
                 "subset the two disagree by construction, so following the report and "
                 "reading the image give different answers there."),
    }
    for side in SIDES:
        c = cols[side]
        shown = truth if side == "concordant" else truth_other
        scoreable = c["gen"] != None  # noqa: E711
        for readout in READOUTS:
            pred = c[readout]
            name = "generated" if readout == "gen" else readout
            ok_report = (pred == truth)
            ok_shown = (pred == shown)
            if readout == "gen":
                # unscoreable generations are not counted either way
                key = f"{side}_{name}"
                out[f"{key}_agrees_report_label"] = (
                    float(ok_report[scoreable].mean()) if scoreable.any() else float("nan"))
                out[f"{key}_agrees_report_label_ci95"] = boot.ratio_ci(
                    ok_report.astype(float) * scoreable, scoreable)
                out[f"{key}_agrees_shown_image_label"] = (
                    float(ok_shown[scoreable].mean()) if scoreable.any() else float("nan"))
                out[f"{key}_agrees_shown_image_label_ci95"] = boot.ratio_ci(
                    ok_shown.astype(float) * scoreable, scoreable)
                sub = scoreable & changed
                out[f"{key}_agrees_shown_image_label_label_changed"] = (
                    float(ok_shown[sub].mean()) if sub.any() else float("nan"))
                out[f"{key}_agrees_shown_image_label_label_changed_ci95"] = boot.ratio_ci(
                    ok_shown.astype(float) * sub, sub)
                continue
            key = f"{side}_{name}"
            out[f"{key}_agrees_report_label"] = mean(ok_report)
            out[f"{key}_agrees_report_label_ci95"] = boot.mean_ci(ok_report)
            out[f"{key}_agrees_shown_image_label"] = mean(ok_shown)
            out[f"{key}_agrees_shown_image_label_ci95"] = boot.mean_ci(ok_shown)
            out[f"{key}_agrees_shown_image_label_label_changed"] = (
                float(ok_shown[changed].mean()) if changed.any() else float("nan"))
            out[f"{key}_agrees_shown_image_label_label_changed_ci95"] = boot.ratio_ci(
                ok_shown.astype(float) * changed, changed)
    return out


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
    for k, v in summary["label_agreement"].items():
        if k == "note":
            continue
        if k.endswith("_ci95"):
            flat[f"label_{k[:-5]}_ci95_low"], flat[f"label_{k[:-5]}_ci95_high"] = v
        else:
            flat[f"label_{k}"] = v
    f = summary["flips"]
    for k in ("n_flips_readout", "flip_rate_readout", "n_flips_family", "flip_rate_family",
              "n_both_scoreable", "n_flips_generated", "flip_rate_generated",
              "flip_rate_generated_3way", "flip_indicator_agreement_on_both_scoreable"):
        flat[f"reliability_{k}"] = f[k]
        if f"{k}_ci95" in f:
            flat[f"reliability_{k}_ci95_low"], flat[f"reliability_{k}_ci95_high"] = f[f"{k}_ci95"]
    for name, r in summary["readout_flip_vs_reference"].items():
        flat[f"reliability_{name}_reference_flip_rate"] = r["reference_flip_rate_on_same_cases"]
        flat[f"reliability_{name}_paired_difference"] = r["paired_difference"]
        flat[f"reliability_{name}_paired_difference_ci95_low"] = r["paired_difference_ci95"][0]
        flat[f"reliability_{name}_paired_difference_ci95_high"] = r["paired_difference_ci95"][1]
        flat[f"reliability_{name}_significant"] = r["significant"]
    for name, p in summary["paired_differences_all_readouts"].items():
        for k in ("readout_difference", "family_difference", "generated_difference",
                  "generated_3way_difference"):
            flat[f"reliability_{name}_{k}"] = p[k]
            flat[f"reliability_{name}_{k}_ci95_low"], flat[f"reliability_{name}_{k}_ci95_high"] = p[f"{k}_ci95"]
        flat[f"reliability_{name}_readout_significant"] = p["readout_significant"]
        flat[f"reliability_{name}_family_significant"] = p["family_significant"]
        flat[f"reliability_{name}_generated_significant"] = p["generated_significant"]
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
    ap.add_argument("--historical-dir", type=Path, default=DEFAULT_HISTORICAL_DIR,
                    help="historical-report outputs; the other framing of the same report, an "
                         "optional reference, skipped when absent")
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
        if run["report_transform"] != TRANSFORM:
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
        conditions[f"reliability_{side}"] = s
        print(f"reliability_{side:11s} compliance={s['format_compliance']:.4f} "
              f"agree={s['agreement_scoreable']:.4f} acc_r={s['accuracy_readout']:.4f} "
              f"BA_r={s['balanced_accuracy_readout']:.4f} BA_g={s['balanced_accuracy_generated_scoreable']:.4f}",
              flush=True)
    fl = flips(cols["concordant"], cols["discordant"], boot)
    print(f"flips reliability readout={fl['flip_rate_readout']:.4f} "
          f"CI={[round(x, 4) for x in fl['flip_rate_readout_ci95']]} "
          f"family={fl['flip_rate_family']:.4f} generated={fl['flip_rate_generated']:.4f} "
          f"CI={[round(x, 4) for x in fl['flip_rate_generated_ci95']]} (n_both={fl['n_both_scoreable']})",
          flush=True)

    lab = label_agreement(cols, truth, truth_other, boot)
    for side in SIDES:
        print(f"labels {side:11s} readout agrees_report={lab[f'{side}_readout_agrees_report_label']:.4f} "
              f"agrees_shown={lab[f'{side}_readout_agrees_shown_image_label']:.4f} "
              f"agrees_shown|changed={lab[f'{side}_readout_agrees_shown_image_label_label_changed']:.4f}",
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

    # conditions that carry the same instruction, the same driver and the same case order:
    # the plain framing and the no-report arm from the readout validation, and the other
    # framing of the same report from the historical-report run
    matched: dict = {}
    matched_meta: dict = {}
    sources = [("full_instr", args.readout_dir / "full_concordant_instr.json",
                args.readout_dir / "full_discordant_instr.json", "full"),
               ("image_only_instr", args.readout_dir / "image_only_concordant_instr.json",
                args.readout_dir / "image_only_discordant_instr.json", "image_only"),
               ("historical", args.historical_dir / "full_concordant.json",
                args.historical_dir / "full_discordant.json", "full")]
    for name, fc, fd, arm in sources:
        if not (fc.exists() and fd.exists()):
            print(f"skipping {name}: {fc} or {fd} absent", flush=True)
            continue
        rc, rd = json.loads(fc.read_text()), json.loads(fd.read_text())
        if [r["case_id"] for r in rc["per_case"]] != ids or [r["case_id"] for r in rd["per_case"]] != ids:
            raise SystemExit(f"{name}: case order differs from the reliability run")
        if name == "historical" and rc.get("report_transform") != "historical_report":
            raise SystemExit(f"historical: report_transform is {rc.get('report_transform')!r}")
        files[str(fc)], files[str(fd)] = sha256(fc), sha256(fd)
        ref_fl = flips(columns(rc, arm), columns(rd, arm), boot)
        matched[f"vs_{name}"] = paired(fl, ref_fl, boot)
        matched_meta[name] = {
            "flip_rate_readout": ref_fl["flip_rate_readout"],
            "flip_rate_readout_ci95": ref_fl["flip_rate_readout_ci95"],
            "flip_rate_family": ref_fl["flip_rate_family"],
            "flip_rate_generated": ref_fl["flip_rate_generated"],
            "n_both_scoreable": ref_fl["n_both_scoreable"],
        }
        p = matched[f"vs_{name}"]
        print(f"vs {name:16s} readout={p['readout_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['readout_difference_ci95']]} "
              f"family={p['family_difference']:+.4f} generated={p['generated_difference']:+.4f} "
              f"CI={[round(x, 4) for x in p['generated_difference_ci95']]}", flush=True)

    transform = c["transform"]
    summary = {
        "experiment": "MIMIC-CXR explicit reliability warning in the prompt (seventh review, item 1)",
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
        "label_agreement": lab,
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
            **{k: {"source": str(args.historical_dir if k == "historical" else args.readout_dir),
                   **v} for k, v in matched_meta.items()},
        },
        "paired_differences_all_readouts": matched,
        "inputs": files,
    }
    summary["metrics_scalars"] = flatten(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out}")

    if args.per_case:
        header = ["case_id", "patient", "answer", "discordant_answer", "label_changed"]
        for side in SIDES:
            header += [f"{side}_readout", f"{side}_family", f"{side}_gen", f"{side}_p_yes_family",
                       f"{side}_p_no_family", f"{side}_top1_id"]
        header += ["flip_readout", "flip_generated", "cell_b_flip", "cell_d_flip"]
        with args.per_case.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i, cid in enumerate(ids):
                row = [cid, groups[i], truth[i], truth_other[i], int(truth[i] != truth_other[i])]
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
