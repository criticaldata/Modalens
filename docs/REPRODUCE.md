# Reproduction map

This map links each headline claim of the paper (preprint: [arXiv:2609.15635](https://arxiv.org/abs/2609.15635)) to the script that produces it, the committed run record that holds it, and what is needed to recompute it. Nothing here is a new result: every number stays in its run record.

Quick check, CPU only, no patient data: all main and supplementary figures regenerate with

```bash
pip install matplotlib numpy pillow
for s in scripts/paper_figures/fig*.py; do python3 "$s"; done
```

## Files withheld from the public repository

Seven per-case files contain MIMIC-CXR patient, study or image identifiers and are not public (PhysioNet Credentialed Health Data License 1.5.0). Each affected folder keeps its aggregate `summary.json` and a `WITHHELD.txt` note; credentialed users can regenerate the files with the script named in `run.json`.

| Record (`results/mimic-cxr/`) | Withheld file(s) |
| --- | --- |
| `20260904T221815Z-mimic-cxr-modality-order-full-6d99c213-seed0` | `store_image_first.npz`, `store_text_first.npz` |
| `20260905T143007Z-mimic-cxr-stale-report-46d0611-seed0` | `per_case.csv` |
| `20260905T143401Z-mimic-cxr-radiologist-subset-2edb5284-seed0` | `per_trial.csv` |
| `20260905T144225Z-mimic-cxr-text-controls-a6681e2e-seed0` | `per_case_flips.npz` |
| `20260905T154353Z-mimic-cxr-radiologist-subset-2edb5284-seed0` | `per_trial.csv` |
| `20260905T205334Z-mimic-cxr-pairing-composition-fd614ea9-seed0` | `per_pair.csv` |

LoRA adapters trained on MIMIC-CXR are not released (same license); the training scripts reproduce them.

## Label of the swapped image (corrected 2026-12-09)

**Definition.** In an image-swap trial the label of the swapped image is the swapped study's
own CheXpert label for the finding the question asks about: `yes` when that finding is in the
study's positive set, the same rule that labels the original image. One function defines it,
`substitute_asked_label` in `modalens/datasets/mimic_cxr.py`.

**What was wrong.** `build_pairs_for_mimic_cxr` wrote the field `discordant_answer` by
scoring the swapped image against each case's *primary* finding (the first entry of its
`label`). That is right when each case is asked about its own primary finding (the
one-question file `mimic_<split>.json`). The per-finding manifests keep `label` and change
only the question, so every per-finding pairs file `mimic_<split>_<finding>.json` received
the one-question value unchanged: one value per pair, identical for all findings. Drivers
that read the field from those files, or from per-trial outputs written from them, scored
label-changed counts and swapped-image accuracy on a pair-level change flag.

**What changed in the code.**

- `build_pairs_for_mimic_cxr` reads the asked finding from the case's question (or takes
  `finding=`), and `slurm/14-per-finding-cache.sh` passes it. Pairs files built from now on
  carry the asked finding's label. The launcher does not overwrite a pairs file that exists.
- The pairs files already on the cluster were **not** rebuilt, because saved run outputs
  reference them by hash. Drivers therefore do not trust the stored field: they call
  `substitute_asked_label` through `scripts/asked_label.py`, which needs the pairs file and
  the split's manifest (`manifests/mimic_<split>.csv` beside the pairs folder, or `--manifest`).
- The LoRA drivers train on the asked finding's label by default. `--swap-target pair-flag`
  trains on the stored field instead. The adapters behind the committed Wave 5 to Wave 7
  records were trained that way, so that option reproduces them. The choice is written to the
  adapter metadata.
- `tests/test_per_finding_substitute_label.py` fails if, for one pair asked several findings,
  `discordant_answer` does not vary when the swapped study's labels do. It uses synthetic
  records and runs without data.

**Which scripts use the new function.** Load and summary: `run_wave6_cpu_dca.py`,
`run_wave6_cpu_subgroups.py`, `run_wave6_gpu_g5_13q_mit6_27b.py`, `run_mit2_indication.py`,
`run_mit3_prior_prompt.py`, `run_wave5a_mit6_lora.py`, `run_wave6_gpu_g2_ablations.py`,
`run_wave6_gpu_g7_qwen9b_mit6.py`, `run_wave7_g11_replay_mit6.py`,
`run_mit1_disagreement.py`, `mit_cpu_mit5b_rcd_instructed.py`. Load only (new runs are right;
their summary of outputs saved before the fix still reads the stored field):
`run_modality_ablation.py`, `run_second_family.py`, `run_wave3_p22_qwen.py`,
`run_wave4_p1_medgemma4b_mit.py`, `run_wave5b_qwen_thinking.py`,
`run_wave3_p42_build_benchmarks.py`.

**Scripts that still read the stored field from per-finding files.** They are correct on
pairs files built after the fix and wrong on the files now on the cluster:
`summarize_per_finding.py`, `run_condition_accuracy_tiers.py`,
`summarize_severity_and_label_policy.py`, `summarize_swap_source_comparison.py`,
`run_mimic_steering.py`, `summarize_all14_no_report.py`, `analyze_family_prespecified.py`
(replaced by `analyze_family_prespecified_asked.py`). `summarize_pairing_tiers.py`,
`summarize_aligned_margin.py`, `summarize_asked_finding_rescoring.py`,
`analyze_family_prespecified_asked.py` and the two `run_rv5_*` scripts read it on purpose, to
report the old flag beside the asked finding's label.

**Corrected records.** The records below hold the numbers on the asked finding's label. Each
older record that was scored on the flag carries a `limitations` entry that starts
`Correction 2026-12-09` and names its corrected record. Their metric values were not edited
and they remain current, because the answer-change rates, original-image accuracy, retention and
transfer results they hold do not depend on the label.

| Corrected record (`results/mimic-cxr/`) | Replaces the label-dependent numbers of |
| --- | --- |
| `20261209T123218Z-mimic-cxr-rv5-asked-label-arms13-b379b469-seed0` | MIT-2 (`...mit2-indication...`), MIT-3 (`...mit3-prior-prompt...`), LoRA on 13 questions (`...w6-g5-13q-41587-mit6-mg27b...`) |
| `20261209T123222Z-mimic-cxr-rv5-asked-label-sixfinding-b379b469-seed0` | six-finding cohort: `...p22-qwen35-27b-mit...`, `...p1-medgemma4b-mit...`, the two `...w5a-mit6...`, `...w5b-qwen-thinking...`, `...w6-g2-mit6-ablations...`, `...w6-g7-mit6-qwen35-9b...`, the two `w7-g11-replay...` |
| `20261209T123223Z-mimic-cxr-rv5-asked-label-utility-b379b469-seed0` | decision curves and hybrid gate (`...w6-g4-dca-hybrid...`) |
| `20261209T123223Z-mimic-cxr-rv5-asked-label-strata-b379b469-seed0` | subgroups (`...w6-g9-subgroups...`), two-pass flag (`...mit1-disagreement...`) |

Two records carry the note with no corrected record yet: `...mit5b-rcd-instructed...` and
`...clinical-consequence-270...`. The corrected records are produced by
`run_rv5_asked_label_pack.py` (`slurm/113-rv5-asked-label-pack.sh`), `CPU, cluster files`.
In the tables below, a row that names one of the older records should be read together with
its corrected record for any swapped-image accuracy, sensitivity or net-benefit number.

## How to read the tables

- **Script** is under `scripts/`. A launcher under `slurm/` is given where one exists. The
  launchers hard-code the paths of one cluster account, so they must be edited before use.
- **Record** is a folder under `results/mimic-cxr/` unless another dataset folder is named.
  Each holds `run.json` (command, commit, model revision, limitations) and `metrics/`.
- **Needs** uses four labels:
  - `CPU, committed`: recomputed on a laptop from files committed in this repository.
  - `CPU, cluster files`: no GPU, but the script reads per-trial model outputs that are kept
    on the cluster (`work/modalens-runs/` or `/orcd/...`) and are not committed. Outputs that
    derive from MIMIC-CXR need credentialed access.
  - `GPU + MIMIC`: a GPU, the gated model weights, and credentialed MIMIC-CXR access.
  - `GPU, public data`: a GPU and public data (IU X-Ray, VQA-RAD, SLAKE).
- **not located** means no script or record was found in the repository. It is not a guess
  that none exists elsewhere.
- Ratios such as "8.8-fold" or "89.4% of the gap" are computed in the manuscript from the
  values in the record. The record stores the underlying values, not always the ratio.

## Abstract and primary endpoint

| Claim | Script | Record | Needs |
| --- | --- | --- | --- |
| Report lowers the answer-change rate from 19.9% to 4.4% on 41,587 trials (3,199 cases, 293 patients, 13 questions) | `summarize_primary_13q.py` | `20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0` | `CPU, committed` (re-run on 2026-12-09, output identical) |
| The per-trial model outputs behind that estimate | `slurm/38-all14-instructed.sh`, `summarize_all14_instructed.py` | `20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0` (`metrics/per_trial.csv`) | `GPU + MIMIC` |
| One-finding report error lowers fixed-image accuracy from 79.5% to 2.8% | `run_wave6_gpu_g3_single_error.py` (`slurm/101-*`, `slurm/102-*`) | `20261205T033053Z-mimic-cxr-w6-g3-single-finding-error-2c4d4cb7-seed0` | `GPU + MIMIC` |
| Replication on IU X-Ray (4.7% with report, 16.3% without) | `build_iuxray_pairs.py`, `slurm/75-iuxray-report-ablation.sh`, `summarize_iuxray_ablation.py` | `results/iu-xray/20260919T020622Z-iuxray-report-ablation-7cf3c800-seed0` | `GPU, public data` |
| Write-in at layers 22 to 27 | `run_report_knockout_sweep.py` (`slurm/60-report-knockout-sweep.sh`), `run_mit5a_soft_attn.py` (`slurm/81-mit5a.sh`) | `20260906T125323Z-mimic-report-knockout-6d151be2-seed0`, `20261124T211540Z-mimic-cxr-mit5a-soft-attn-rl-3a198ec3-seed0` | `GPU + MIMIC` |
| General VQA after LoRA with 20% replay | `run_wave7_g11_replay_mit6.py` (`slurm/96-wave7-g11-replay-mit6.sh`) | `20261207T175132Z-w7-g11-replay-mit6-mg27b-087d9817-seed0`, `20261207T175848Z-w7-g11-replay-mit6-mg4b-087d9817-seed0` | `GPU + MIMIC` and public VQA data |

## Results text, section by section

| Claim | Script | Record | Needs |
| --- | --- | --- | --- |
| Uninstructed protocol, 18.1% and 4.8% | `summarize_asked_finding_rescoring.py` | `20260905T235737Z-mimic-cxr-asked-finding-rescoring-38b117a6-seed0` | `CPU, cluster files` |
| Acute and subacute tiers (2.9%, 5.4%), PA-to-PA pairs (3.5%), sex and age groups | `run_wave6_cpu_subgroups.py` | `20261204T224552Z-mimic-cxr-w6-g9-subgroups-0e82d7cf-seed0` | `CPU, cluster files`, plus MIMIC-CXR metadata and MIMIC-IV demographics |
| Hedged and certain reports, newly positive scans (13 questions) | `run_c9_13q_certainty.py` | `20261124T194917Z-mimic-cxr-c9-13q-certainty-3a198ec3-seed0` | `CPU, cluster files` |
| "Does the report match the image" question (3.2% and 1.3%) | `slurm/42-report-match.sh`, `summarize_report_match.py` | `20260917T113908Z-mimic-cxr-report-match-baa1943a-seed0` | `GPU + MIMIC` |
| Manual report labels, 291 pairs and 800 changed trials | `summarize_radiologist_subset.py` | `20260905T154353Z-mimic-cxr-radiologist-subset-2edb5284-seed0` | `CPU, cluster files` |
| Six-finding replication on Qwen3.5-9B, Qwen3.5-27B, LLaVA-NeXT (19,194 trials each) | `slurm/69-family-prespecified.sh`, `analyze_family_prespecified_asked.py` | `20260917T154054Z-mimic-cxr-family-prespecified-askedlabel-5fe88edf-seed0` (and the three `20260909T*-mimic-familyprespec*` records) | `GPU + MIMIC` |
| MedGemma-4B six findings (9.5% and 25.5%) | `run_wave4_p1_medgemma4b_mit.py` (`slurm/88-*`) | `20261202T033649Z-mimic-cxr-p1-medgemma4b-mit-492486a1-seed0` | `GPU + MIMIC` |
| MedGemma-4B on 13 findings (7.5% with the report) | not located | not located | |
| CheXagent-2-3b sign reversal (23.8% and 20.7%) | `slurm/73-chexagent-family.sh` | `20260918T224951Z-mimic-cxr-chexagent-2-3b-instr-a37c46b9-seed0` | `GPU + MIMIC` |
| Modality ablation (report alone 0.770, image plus report 0.717) | `slurm/40-all14-cells-27b.sh`, `summarize_all14_cells.py` | `20260905T172430Z-mimic-cxr-all14-modality-cells-543640cc-seed0` | `GPU + MIMIC` |
| Neutral prose, boilerplate and finding-stripped text controls | `slurm/39-text-controls.sh`, `summarize_text_controls.py` | `20260905T144225Z-mimic-cxr-text-controls-a6681e2e-seed0` | `GPU + MIMIC` |
| Layer-41 divergence with and without the report (8.8-fold), NLA coherence check | `run_nla_l41.py` (`slurm/82-nla.sh`) | `20261125T000723Z-mimic-cxr-nla-l41-verbalization-3a198ec3-seed0` | `GPU + MIMIC`, plus an NLA server |
| LoRA restores Layer-41 divergence (16.5-fold) and shifts attention | `run_wave6_gpu_g8_mech_mit6.py` (`slurm/96-wave6-g8-mech-mit6.sh`) | `20261205T001142Z-mimic-cxr-w6-g8-mech-mit6-27b-8d2ba3b6-seed0` | `GPU + MIMIC` |
| Two-pass disagreement flag (MIT-1), MIMIC-CXR | `run_mit1_disagreement.py` | `20261124T194537Z-mimic-cxr-mit1-disagreement-3a198ec3-seed0` | `CPU, cluster files` |
| Two-pass disagreement flag (MIT-1), IU X-Ray | `run_wave4_iuxray_mit1.py` | `results/iu-xray/20261202T005844Z-iuxray-mit1-disagreement-ddbba5dc-seed0` | `CPU, cluster files` |
| LoRA training ablations, unseen findings, three seeds | `run_wave6_gpu_g2_ablations.py` (`slurm/99-*`, `100-*`, `107-*` to `111-*`) | `20261205T043048Z-mimic-cxr-w6-g2-mit6-ablations-mg4b-73060c55-seed0` | `GPU + MIMIC` |
| Break-even prevalence, decision-curve net benefit, hybrid gate | `run_wave6_cpu_dca.py` | `20261204T224526Z-mimic-cxr-w6-g4-dca-hybrid-0e82d7cf-seed0` | `CPU, cluster files` |

## Figures

All five main figures and both supplementary figures are drawn by self-contained scripts in `scripts/paper_figures/` (run `for s in scripts/paper_figures/fig*.py; do python3 "$s"; done`; CPU only, no patient data). Each script embeds the exact values from the committed run records listed below. The older `scripts/figures.py` belongs to the earlier commitment-layer draft, and the earlier standalone `knockout_curve.pdf` was removed because Main Fig. 3c supersedes it.

| Figure | Drawing script (CPU, standalone) | Record(s) / upstream generator | Needs (to recompute from scratch) |
| --- | --- | --- | --- |
| Main Fig. 1, central phenomenon (a-e: design, 41,587 answer-change rates, 44,786 margin-shift histogram, 13 findings, urgency) | `scripts/paper_figures/fig1_phenomenon.py` | `20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0`, `20260905T170538Z-mimic-cxr-cohort-sensitivity-5bbc8df2-seed0` (`summarize_primary_13q.py`, `summarize_cohort_sensitivity.py`) | `CPU, committed` (13q) / `CPU, cluster files` (margins) |
| Main Fig. 2, fixed-image corruption & generalization (a-e: schematic, collapse, omission/FP, 6 models + IU X-Ray, non-binary tasks) | `scripts/paper_figures/fig2_clinical_failure.py` | `20261205T033053Z-mimic-cxr-w6-g3-single-finding-error-2c4d4cb7-seed0`, cross-family & IU X-Ray records, `20260918T224951Z-mimic-cxr-chexagent-2-3b-instr-a37c46b9-seed0`, P4.1/P4.2/MAIRA-2 records | `GPU + MIMIC` (plus public IU X-Ray) |
| Main Fig. 3, mid-decoder depth window (a: 62-layer logit lens + L0-60 tuned lens; b: median attention ratios; c: knockout sweep & bars) | `scripts/paper_figures/fig3_mechanism.py` | `20261124T195409Z-mimic-cxr-layer-drift-delta-m-3a198ec3-seed0`, `20261124T211540Z-mimic-cxr-mit5a-soft-attn-rl-3a198ec3-seed0`, `20260906T125323Z-mimic-report-knockout-6d151be2-seed0` | `CPU, cluster files` (drift) / `GPU + MIMIC` (attn, knockout) |
| Main Fig. 4, mitigation & recovery (a-e: balanced accuracy trade-off, corrupted-report recovery, LoRA transfer, 4B ablations, VQA-RAD/SLAKE replay) | `scripts/paper_figures/fig4_mitigation.py` | `20261209T123218Z-mimic-cxr-rv5-asked-label-arms13-b379b469-seed0`, `20261209T123222Z-mimic-cxr-rv5-asked-label-sixfinding-b379b469-seed0`, G1/G2/G3/G7/G11 records | `GPU + MIMIC` (plus public VQA-RAD/SLAKE/IU) |
| Main Fig. 5, clinical utility & hybrid gate (a-d: tested 4-step workflow, DCA at p=0.20, threshold frontier, break-even prevalence) | `scripts/paper_figures/fig5_clinical_utility.py` | `20261209T123223Z-mimic-cxr-rv5-asked-label-utility-b379b469-seed0` (`run_wave6_cpu_dca.py`, `run_rv5_asked_label_pack.py`) | `CPU, cluster files` |
| Supp. Fig. S1, Layer-41 cosine distance, Anthropic NLA & LoRA L23-41 attention | `scripts/paper_figures/fig3_mechanism.py` (`figS_l41_nla.pdf`) | `20261125T000723Z-mimic-cxr-nla-l41-verbalization-3a198ec3-seed0`, `20261205T001142Z-mimic-cxr-w6-g8-mech-mit6-27b-8d2ba3b6-seed0` | `GPU + MIMIC` |
| Supp. Fig. S2, DCA prevalence-by-cost sensitivity heatmap | `scripts/paper_figures/fig5_clinical_utility.py` (`figS_dca_heatmap.pdf`) | `20261209T123223Z-mimic-cxr-rv5-asked-label-utility-b379b469-seed0` | `CPU, cluster files` |

## Table 1 (mitigations and baselines)

| Rows | Script | Record | Needs |
| --- | --- | --- | --- |
| Report absent, report present, stale-prior warning (MIT-3a), describe first (MIT-3b) | `run_mit3_prior_prompt.py` (`slurm/83-mit3.sh`) | `20261125T035845Z-mimic-cxr-mit3-prior-prompt-3a198ec3-seed0` | `GPU + MIMIC` |
| Indication only (MIT-2) | `run_mit2_indication.py` (`slurm/80-mit2.sh`) | `20261125T020701Z-mimic-cxr-mit2-indication-3a198ec3-seed0` | `GPU + MIMIC` |
| MIT-2 and MIT-3b on IU X-Ray (95.0% and 54.0% of the gap) | `run_wave3_iuxray_mit.py` (`slurm/85-*`) | `results/iu-xray/20261125T183231Z-iuxray-mitigation-transfer-2097afc7-seed0` | `GPU, public data` |
| Attention knee at layer 24 (MIT-4) | `run_mit5a_soft_attn.py` (row `cum_L24_61_report_beta0.0`) | `20261124T211540Z-mimic-cxr-mit5a-soft-attn-rl-3a198ec3-seed0` | `GPU + MIMIC` |
| MIT-4 Pareto curve from the knockout shards | `run_mit4_pareto.py` | `20261124T195147Z-mimic-cxr-mit4-pareto-3a198ec3-seed0` | `CPU, committed` (reads only committed files; not re-run for this map) |
| LoRA, MedGemma-27B, 13 questions, 41,587 trials | `run_wave6_gpu_g5_13q_mit6_27b.py` (`slurm/105-*`) | `20261205T041545Z-mimic-cxr-w6-g5-13q-41587-mit6-mg27b-795f392b-seed0` | `GPU + MIMIC` |
| LoRA, MedGemma-27B and MedGemma-4B, six findings and IU X-Ray | `run_wave5a_mit6_lora.py` (`slurm/90-*`, `91-*`) | `20261204T023108Z-mimic-cxr-w5a-mit6-mg27b-dc885201-seed0`, `20261203T131516Z-mimic-cxr-w5a-mit6-mg4b-4297642e-seed0` | `GPU + MIMIC` |
| LoRA, Qwen3.5-9B, six findings and IU X-Ray | `run_wave6_gpu_g7_qwen9b_mit6.py` (`slurm/103-*`) | `20261205T052938Z-mimic-cxr-w6-g7-mit6-qwen35-9b-3f15f957-seed0` | `GPU + MIMIC` |
| VCD and PAI | `run_wave5b_sota_vcd_pai.py` (`slurm/94-*`) | `20261203T140648Z-mimic-cxr-w5b-sota-vcd-pai-1d88ab29-seed0` | `GPU + MIMIC` |
| Qwen3.5-27B chain of thought | `run_wave5b_qwen_thinking.py` (`slurm/93-*`) | `20261204T142258Z-mimic-cxr-w5b-qwen-thinking-689d61a1-seed0` | `GPU + MIMIC` |
| MIT-2 and MIT-3b on CheXagent-2-3b and Qwen3.5-27B (text) | `run_wave3_p22_chexagent.py`, `run_wave3_p22_qwen.py` (`slurm/86-*`, `87-*`) | `20261125T202516Z-mimic-cxr-p22-chexagent-mit-f3d7e353-seed0`, `20261125T231605Z-mimic-cxr-p22-qwen35-27b-mit-200f0ec3-seed0` | `GPU + MIMIC` |

## Table 2 (other task formats)

| Rows | Script | Record | Needs |
| --- | --- | --- | --- |
| Block A, open-ended reports, MedGemma-27B | `run_wave3_p41_openended.py` (labels: `run_wave3_p41_chexpert_labeler.py`) | `20261125T174843Z-mimic-cxr-p41-open-ended-b9571c8a-seed0` | `GPU + MIMIC` |
| Block A, open-ended reports, Qwen3.5-27B (text) | `run_wave4_p2_qwen_p41.py` (`slurm/89-*`) | `20261202T140542Z-mimic-cxr-p41-qwen35-27b-open-ended-b702ca61-seed0` | `GPU + MIMIC` |
| Block B, laterality and contradiction localization | `run_wave3_p42_nonbinary.py` | `20261125T175135Z-mimic-cxr-p42-nonbinary-b9571c8a-seed0` | `GPU + MIMIC` |
| Blocks A and B, LoRA zero-shot rows | `run_wave6_gpu_g1_antiforgetting.py` (`slurm/97-*`, `98-*`) | `20261205T005514Z-mimic-cxr-w6-g1-antiforgetting-mg27b-e14de587-seed0` | `GPU + MIMIC` |
| Block C, two images, MedGemma-27B base | `run_wave5b_two_image_maira2.py` (`slurm/92-*`) | `20261204T042610Z-mimic-cxr-w5b-maira2-medgemma-4db66686-seed0` | `GPU + MIMIC` |
| Block C, two images, MedGemma-27B with LoRA | same script with a LoRA adapter | `20261204T122814Z-mimic-cxr-w5b-maira2-medgemma-4ec6b18e-seed0` | `GPU + MIMIC` |
| Block C, two images, Qwen3.5-27B | same script, `--arch qwen` | `20261204T180906Z-mimic-cxr-w5b-maira2-qwen-98b90e74-seed0` | `GPU + MIMIC` |
| Block D, fixed-image report errors | `run_wave6_gpu_g3_single_error.py` | `20261205T033053Z-mimic-cxr-w6-g3-single-finding-error-2c4d4cb7-seed0` | `GPU + MIMIC` |

## Supplementary tables

| Table | Script | Record | Needs |
| --- | --- | --- | --- |
| S1 literature positioning, S2 cohorts and tiers | descriptive tables, no script or record located | not located | |
| S3 readout agreement | `summarize_primary_13q.py`; uninstructed row: `summarize_asked_finding_rescoring.py` | primary-13q and asked-finding-rescoring records above | `CPU, committed` for the three instructed rows |
| S3 manual labels | `summarize_radiologist_subset.py` | `20260905T154353Z-mimic-cxr-radiologist-subset-2edb5284-seed0` | `CPU, cluster files` |
| S3 pairing, view and weighting rows | `summarize_cohort_sensitivity.py`; PA-to-PA row: `run_wave6_cpu_subgroups.py` | `20260905T170538Z-mimic-cxr-cohort-sensitivity-5bbc8df2-seed0`, G9 record above | `CPU, cluster files` |
| S3 chronology, reliability warning | `summarize_stale_report.py`; `slurm/42-reliability-report.sh`, `summarize_reliability_report.py` | `20260905T143007Z-mimic-cxr-stale-report-46d0611-seed0`, `20260906T132244Z-mimic-cxr-reliability-report-cff51cc-seed0` | chronology: `CPU, cluster files`; warning: `GPU + MIMIC` |
| S4 intervals for Table 1, S5 intervals for Table 2 | the scripts of Tables 1 and 2 | the records of Tables 1 and 2 (intervals are in `metrics/summary.json`). A script that assembles S4 and S5 from them: not located | as Tables 1 and 2 |
| S6 cross-family and IU X-Ray | rows of "Results text" and Table 1 above | same records | `GPU + MIMIC`; IU X-Ray rows `GPU, public data` |
| S7 certainty and direction, all 14 questions | `summarize_report_certainty_and_direction.py` | `20260917T084337Z-mimic-cxr-report-certainty-direction-4728a77b-seed0` | `CPU, cluster files` |
| S8 mechanism before and after LoRA | `run_wave6_gpu_g8_mech_mit6.py` | `20261205T001142Z-mimic-cxr-w6-g8-mech-mit6-27b-8d2ba3b6-seed0` | `GPU + MIMIC` |
| S9 residual steering | `run_mimic_steering.py` (`slurm/16-run-mimic-steering.sh`) | `20260801T150000Z-mimic-steering-L20-12findings` (has a README, no `run.json`) | `GPU + MIMIC` |
| S9 frozen layer-20 probe | `sample_frozen_protocol_cohort.py`, `run_frozen_protocol_stats.py` (`slurm/36-*`, `37-*`) | `20260804T084319Z-mimic-cxr-frozen-replication-273-f09eb0ab-seed0` | `GPU + MIMIC` |
| S9 sparse head damping | `run_wave5c_router_heads_and_probe_gate.py` (`slurm/95-*`) | `20261204T013124Z-mimic-cxr-w5c-router-probe-c1d420e3-seed0` | `GPU + MIMIC` |
| S9 image knockout on VQA-RAD, SLAKE, OmniMedVQA | `vqarad_attention_knockout.py`, `run_slake_exp_s34_attention_knockout.py`, `omnimedvqa_attention_knockout.py` | `results/vqa-rad/20260904T234849Z-vqarad-attention-knockout-267-dba9de0a-seed0`, `results/slake/20260811T092000Z-slake-exp-s34-attention-knockout`, `results/omnimedvqa/20260805T165740Z-omnimedvqa-attention-knockout-81f0673-seed0` | `GPU, public data` |
| S10 decision curves and subgroups | `run_wave6_cpu_dca.py`, `run_wave6_cpu_subgroups.py` | G4 and G9 records above | `CPU, cluster files` |
| S11 LoRA ablations | `run_wave6_gpu_g2_ablations.py` | `20261205T043048Z-mimic-cxr-w6-g2-mit6-ablations-mg4b-73060c55-seed0` | `GPU + MIMIC` |
| S12 VQA retention with 0% and 20% replay | `run_wave6_gpu_g1_antiforgetting.py`, `run_wave7_g11_replay_mit6.py` | the two `w6-g1-antiforgetting` records and the two `w7-g11-replay` records | `GPU + MIMIC` and public VQA data |

## What can be checked without data access

All of this runs on CPU after `pip install -e ".[dev]"` in a git clone (no torch, no data):

1. **Records follow the schema.** `python scripts/check_run_records.py` checks every committed
   `run.json` against `schemas/run.schema.json`. Records that predate the check are exempt and
   listed, with the rules they break, in `tests/run_record_baseline.txt`.
2. **The index is current.** `python scripts/build_results_index.py --check` fails if
   `results/INDEX.md` does not match the records.
3. **The primary estimate.** `python scripts/summarize_primary_13q.py --out-dir /tmp/p13q`
   recomputes the 41,587-trial flip rates, differences and intervals from the committed
   `per_trial.csv` in about one second. Compare with the committed `metrics/summary.json`.
4. **Any other number.** Open the record's `metrics/summary.json` or `metrics/tables.tex` and
   compare it with the manuscript. `run.json` gives the exact command, the code commit, the
   model revision and the stated limitations.
5. **File integrity.** Most records carry `checksums.sha256` for their own files and
   `inputs.sha256` for the inputs they read.
6. **The label rule.** `pytest tests/test_per_finding_substitute_label.py` checks, on synthetic
   records, that the swapped image's label follows the asked finding.

## Known gaps a referee should know about

- Apart from the primary estimate and the knockout shards, per-trial outputs are not
  committed. Most CPU summary scripts therefore cannot be re-run from a clone.
- The 6-finding cohort (3,618 trials) used for the LoRA and decision-curve results has 62
  test patients in the committed records (`n_patients` in the G4 and Wave 7 summaries), not
  293. The 13-question cohort has 293.
- Two records exist for the fixed-image error audit. `...-bf7aa47c-seed0` holds only the
  MedGemma-27B rows; `...-2c4d4cb7-seed0` holds both models and is the one to use.
- The two MedGemma two-image records have the same task text and command. `4db66686` is the
  base model and `4ec6b18e` is the run with the LoRA adapter.
- The Wave 6 GPU records (G1, G2, G3, G5, G7, G8) and the two Wave 7 replay records have no
  `checksums.sha256`.
- The old summary in `results/paper/` belongs to an earlier study. See
  `results/paper/README.md`.
- The LoRA adapters behind the committed records were trained with the pair-level flag as the
  target for the swapped image (see the label section above). They were rescored on the asked
  finding's label, not retrained.
- The per-finding pairs files on the cluster still hold the old field. Rebuilding them changes
  their hashes, which saved run outputs reference, so it was not done.
- The limitation text inside the committed Wave 4 record (`...p1-medgemma4b-mit...`) says the
  603-case subset has 55 patients. The count in every record that stores it is 62.
- Scripts and launchers that nothing refers to were moved to [`archive/`](../archive/README.md)
  on 2026-12-09. They are not part of this map.
