#!/usr/bin/env python3
"""Wave 6 G5: Full 13-Question (3,199 x 13 = 41,587 trials) MedGemma-27B + MIT-6 Evaluation.

Shardable across GPUs via --findings <list>. Evaluates MedGemma-27B + MIT-6 single-pass under
full (+R) and no_report (-R) across all 13 CheXpert findings (293 held-out test patients),
and summarizes pooled 41,587-trial metrics plus per-finding neg -> pos newly-positive sensitivity.

The swapped image's label is the asked finding's label of the swapped study
(modalens.datasets.mimic_cxr.substitute_asked_label, through scripts/asked_label.py), both
when pairs are loaded for evaluation and when saved per-trial rows are summarized. The
``discordant_answer`` field stored in the per-finding pairs files built before 2026-12-09 is
one value per pair and is not read.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.asked_label import asked_labels, load_pairs, manifest_beside
from scripts.run_mit2_indication import FINDINGS_13, finding_slug
from scripts.run_wave3_p22_chexagent import _boot_metrics
from scripts.run_wave5a_mit6_lora import (
    PreemptGuard,
    eval_pair_set,
    load_base_medgemma,
    load_lora_adapter,
    resolve_model_spec,
)
from scripts.summarize_asked_finding_rescoring import PatientBoot
from scripts.wave6_gpu_common import (
    boot_cluster_mean,
    sha256_file,
    write_schema_valid_record,
    write_strict_json,
)

ROOT = Path(__file__).resolve().parents[1]

FINDINGS_13_SLUGS = [finding_slug(f) for f in FINDINGS_13]
DEFAULT_LORA_27B = ROOT / "work/modalens-runs/wave5/mit6_lora_27b/adapter_final"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--findings", nargs="+", default=list(FINDINGS_13_SLUGS))
    ap.add_argument("--arms", nargs="+", default=["full", "no_report"])
    ap.add_argument("--pairs-dir", type=Path, default=ROOT / "work/modalens-runs/pairs")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="MIMIC test manifest whose label column gives each image's positive "
                         "findings (default: manifests/mimic_test.csv beside --pairs-dir)")
    ap.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_27B)
    ap.add_argument("--work-dir", type=Path, default=ROOT / "work/modalens-runs/wave6/g5_13q_mit6_27b")
    ap.add_argument("--pair-batch-size", type=int, default=12)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardware-note", default="MIT ORCD NVIDIA H200/B200/3g.135gb, bf16")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--write-record", action="store_true")
    args = ap.parse_args()

    if os.environ.get("NO_RESIDUALS", "1") != "1":
        raise SystemExit("NO_RESIDUALS=1 is required")

    started = datetime.now(timezone.utc)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = args.work_dir / "eval_13q"
    manifest = args.manifest or manifest_beside(args.pairs_dir, "test")
    model_id, revision = resolve_model_spec("27b")

    if not args.summarize:
        import torch
        from run_modality_ablation import NO_FAMILY, YES_FAMILY, family_token_ids

        guard = PreemptGuard()
        guard.install()
        model, processor, tokenizer, pad_id, eos_ids, device = load_base_medgemma(model_id, revision, "cuda")
        model, backend = load_lora_adapter(model, args.lora_dir)
        model.eval()
        yes_ids = torch.tensor(list(family_token_ids(tokenizer, YES_FAMILY).values()), device=device)
        no_ids = torch.tensor(list(family_token_ids(tokenizer, NO_FAMILY).values()), device=device)
        print(f"[g5] Loaded MedGemma-27B + MIT-6 ({backend}); findings={args.findings}", flush=True)

        for fn in args.findings:
            pf = args.pairs_dir / f"mimic_test_{fn}.json"
            pairs = load_pairs(pf, fn, manifest)
            all_idx = list(range(len(pairs)))
            for arm in args.arms:
                eval_pair_set(
                    pairs,
                    all_idx,
                    arm,
                    f"g5_{fn}",
                    eval_dir / fn / f"{arm}.json",
                    model,
                    processor,
                    tokenizer,
                    yes_ids,
                    no_ids,
                    eos_ids,
                    pad_id,
                    device,
                    model_id=model_id,
                    revision=revision,
                    batch_size=args.pair_batch_size,
                    max_new_tokens=6,
                    checkpoint_every=32,
                    overwrite=False,
                    guard=guard,
                    finding_name=fn,
                    is_iuxray=False,
                )

    if args.summarize or args.write_record:
        rows_by_arm: dict[str, list[dict]] = {"full": [], "no_report": []}
        per_finding_rows: dict[str, dict[str, list[dict]]] = {}
        input_files: list[Path] = []
        swapped_label: dict[str, list[str]] = {}

        for fn in FINDINGS_13_SLUGS:
            per_finding_rows[fn] = {}
            for arm in ("full", "no_report"):
                fp = eval_dir / fn / f"{arm}.json"
                if not fp.is_file():
                    raise SystemExit(f"Missing {fp}")
                input_files.append(fp)
                pc = json.loads(fp.read_text(encoding="utf-8"))["per_case"]
                per_finding_rows[fn][arm] = pc
                rows_by_arm[arm].extend(pc)
            # asked-finding label of the swapped study, in the row order of the full arm
            swapped_label[fn] = asked_labels(
                per_finding_rows[fn]["full"], fn, args.pairs_dir / f"mimic_test_{fn}.json", manifest
            )

        full_rows = rows_by_arm["full"]
        nr_rows = rows_by_arm["no_report"]
        pats = np.array([r["patient"] for r in full_rows])
        ac = np.array([r["answer"] for r in full_rows], dtype=object)
        ad = np.array([lab for fn in FINDINGS_13_SLUGS for lab in swapped_label[fn]], dtype=object)
        boot = PatientBoot(pats, args.n_boot, args.seed)

        readouts = {}
        for ro in ("generated", "family"):
            fc = np.array([r["concordant"][ro] for r in full_rows], dtype=object)
            fd = np.array([r["discordant"][ro] for r in full_rows], dtype=object)
            nc = np.array([r["concordant"][ro] for r in nr_rows], dtype=object)
            nd = np.array([r["discordant"][ro] for r in nr_rows], dtype=object)
            ff = (fc != fd) & np.not_equal(fc, None) & np.not_equal(fd, None)
            nf = (nc != nd) & np.not_equal(nc, None) & np.not_equal(nd, None)
            readouts[ro] = {
                "mit6_full": _boot_metrics(boot, fc, fd, ac, ad, ff, nf),
                "mit6_no_report": _boot_metrics(boot, nc, nd, ac, ad, ff, nf),
            }

        # Per-finding breakdown + directional neg -> pos newly positive sensitivity & pos -> neg
        per_finding_summary = {}
        for fn in FINDINGS_13_SLUGS:
            fr = per_finding_rows[fn]["full"]
            nr = per_finding_rows[fn]["no_report"]
            fpats = np.array([r["patient"] for r in fr])
            fac = np.array([r["answer"] for r in fr], dtype=object)
            fad = np.array(swapped_label[fn], dtype=object)
            ffc = np.array([r["concordant"]["generated"] for r in fr], dtype=object)
            ffd = np.array([r["discordant"]["generated"] for r in fr], dtype=object)
            nfd = np.array([r["discordant"]["generated"] for r in nr], dtype=object)
            valid = np.not_equal(ffc, None) & np.not_equal(ffd, None)
            neg_pos = valid & (fac == "no") & (fad == "yes")
            pos_neg = valid & (fac == "yes") & (fad == "no")
            per_finding_summary[fn] = {
                "n_trials": len(fr),
                "n_neg_to_pos": int(neg_pos.sum()),
                "n_pos_to_neg": int(pos_neg.sum()),
                "full_flip_rate": boot_cluster_mean((ffc[valid] != ffd[valid]).astype(np.float64), fpats[valid], n_boot=args.n_boot, seed=args.seed),
                "full_neg_to_pos_sensitivity": boot_cluster_mean((ffd[neg_pos] == "yes").astype(np.float64), fpats[neg_pos], n_boot=args.n_boot, seed=args.seed),
                "no_report_neg_to_pos_sensitivity": boot_cluster_mean((nfd[neg_pos] == "yes").astype(np.float64), fpats[neg_pos], n_boot=args.n_boot, seed=args.seed),
                "full_pos_to_neg_specificity": boot_cluster_mean((ffd[pos_neg] == "no").astype(np.float64), fpats[pos_neg], n_boot=args.n_boot, seed=args.seed),
            }

        # Overall pooled directional breakdown (generated)
        fc_g = np.array([r["concordant"]["generated"] for r in full_rows], dtype=object)
        fd_g = np.array([r["discordant"]["generated"] for r in full_rows], dtype=object)
        nd_g = np.array([r["discordant"]["generated"] for r in nr_rows], dtype=object)
        val_g = np.not_equal(fc_g, None) & np.not_equal(fd_g, None)
        np_mask = val_g & (ac == "no") & (ad == "yes")
        pn_mask = val_g & (ac == "yes") & (ad == "no")
        directional_pooled = {
            "n_neg_to_pos": int(np_mask.sum()),
            "n_pos_to_neg": int(pn_mask.sum()),
            "mit6_full_neg_to_pos_sensitivity": boot_cluster_mean((fd_g[np_mask] == "yes").astype(np.float64), pats[np_mask], n_boot=args.n_boot, seed=args.seed),
            "mit6_no_report_neg_to_pos_sensitivity": boot_cluster_mean((nd_g[np_mask] == "yes").astype(np.float64), pats[np_mask], n_boot=args.n_boot, seed=args.seed),
            "mit6_full_pos_to_neg_specificity": boot_cluster_mean((fd_g[pn_mask] == "no").astype(np.float64), pats[pn_mask], n_boot=args.n_boot, seed=args.seed),
        }

        summary = {
            "experiment": "Wave 6 G5 Full 13-Question 41,587-Trial MedGemma-27B + MIT-6 Evaluation",
            "model": model_id,
            "revision": revision,
            "eval_protocol": "13q_full",
            "swapped_image_label": "asked finding's label of the swapped study (substitute_asked_label)",
            "findings": FINDINGS_13_SLUGS,
            "n_trials": len(full_rows),
            "n_patients": len(np.unique(pats)),
            "n_boot": args.n_boot,
            "seed": args.seed,
            "readouts": readouts,
            "directional_pooled_generated": directional_pooled,
            "per_finding_generated": per_finding_summary,
        }
        write_strict_json(args.work_dir / "summary.json", summary, context="g5:summary")

        gf = readouts["generated"]["mit6_full"]
        gn = readouts["generated"]["mit6_no_report"]
        print(
            f"[g5] 13q n={len(full_rows)} ({summary['n_patients']} pats): "
            f"MIT-6 +R flip={gf['flip_rate']['point']*100:.2f}% | chg_disc={gf['changed_label_discordant_accuracy']['point']*100:.2f}% | "
            f"conc_bal={gf['concordant_balanced_accuracy']['point']*100:.2f}% | "
            f"neg->pos sens={directional_pooled['mit6_full_neg_to_pos_sensitivity']['point']*100:.2f}% | "
            f"-R flip={gn['flip_rate']['point']*100:.2f}%",
            flush=True,
        )

        if args.write_record:
            tex_rows = [
                f"Pooled 13q (n={len(full_rows)}) & {gf['flip_rate']['point']*100:.2f}\\% & {gf['changed_label_discordant_accuracy']['point']*100:.2f}\\% & {gf['concordant_balanced_accuracy']['point']*100:.2f}\\% & {directional_pooled['mit6_full_neg_to_pos_sensitivity']['point']*100:.2f}\\% \\\\"
            ]
            for fn in FINDINGS_13_SLUGS:
                pf = per_finding_summary[fn]
                s_np = pf["full_neg_to_pos_sensitivity"]["point"]
                s_str = f"{s_np*100:.2f}\\%" if s_np is not None else "n/a"
                tex_rows.append(
                    f"{fn.replace('_', ' ').title()} & {pf['full_flip_rate']['point']*100:.2f}\\% & -- & -- & {s_str} (n={pf['n_neg_to_pos']}) \\\\"
                )
            tex = (
                "\\begin{tabular}{lcccc}\n\\toprule\n"
                "MedGemma-27B + MIT-6 (13q) & +R Flip & Chg. Disc. Acc & Conc. Bal. Acc & neg$\\to$pos Sens. \\\\\n\\midrule\n"
                + "\n".join(tex_rows)
                + "\n\\bottomrule\n\\end{tabular}\n"
            )
            pairs_sha = sha256_file(args.pairs_dir / "mimic_test.json")
            write_schema_valid_record(
                dataset_subdir="mimic-cxr",
                slug="mimic-cxr-w6-g5-13q-41587-mit6-mg27b",
                task="Wave 6 G5 Full 13-Question (3,199 x 13 = 41,587 trials, 293 patients) apples-to-apples MedGemma-27B + MIT-6 evaluation + per-finding neg -> pos newly positive sensitivity.",
                command=["python scripts/run_wave6_gpu_g5_13q_mit6_27b.py --summarize --write-record"],
                model_name=model_id,
                model_revision=revision,
                readout="generated_and_forced_choice",
                prompt_version="Primary 13-question instructed Yes/No estimand on MedGemma-27B + MIT-6 LoRA (r=16, alpha=32), single-pass",
                answer_labels=["yes", "no"],
                dataset_name="mimic-cxr",
                dataset_source="Full 13-question held-out MIMIC-CXR test cohort (3,199 cases x 13 findings = 41,587 paired trials, 293 patients)",
                manifest_sha256=pairs_sha,
                pairs_sha256=pairs_sha,
                n_cases=3199,
                seed=args.seed,
                split_policy="Hard-asserted zero overlap between MIT-6 train/val patients (4,643 / 516) and the 293 held-out MIMIC-CXR test patients.",
                hardware_note=args.hardware_note,
                summary_payload=summary,
                tables_tex=tex,
                top_metrics={
                    "n_trials": len(full_rows),
                    "n_patients": summary["n_patients"],
                    "mit6_full_flip": gf["flip_rate"]["point"],
                    "mit6_full_chg_disc_acc": gf["changed_label_discordant_accuracy"]["point"],
                    "mit6_full_conc_bal_acc": gf["concordant_balanced_accuracy"]["point"],
                    "mit6_no_report_flip": gn["flip_rate"]["point"],
                    "mit6_full_neg_to_pos_sens": directional_pooled["mit6_full_neg_to_pos_sensitivity"]["point"],
                    "mit6_no_report_neg_to_pos_sens": directional_pooled["mit6_no_report_neg_to_pos_sensitivity"]["point"],
                },
                limitations=[
                    "Evaluates the exact Wave 5A MedGemma-27B MIT-6 LoRA checkpoint across all 41,587 primary MIMIC-CXR test trials (NO_RESIDUALS=1)."
                ],
                input_files=[args.pairs_dir / "mimic_test.json", args.lora_dir / "mit6_adapter_meta.json"],
                started_at=started,
            )


if __name__ == "__main__":
    main()
