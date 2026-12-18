<p align="center">
  <img src="assets/modalens-mark.svg" alt="ModaLens" width="180">
</p>

<h1 align="center">ModaLens</h1>

<p align="center">
  <b>Measuring and mitigating report anchoring in chest radiography vision-language models.</b><br>
  Paired image-swap audits, fixed-image report-error tests, mid-decoder depth-window localization, and classifier-free fixes.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/paired%20trials-41%2C587-1e40af" alt="41,587 paired trials">
  <img src="https://img.shields.io/badge/datasets-4-047857" alt="4 datasets">
  <img src="https://img.shields.io/badge/models-6%20open--weight-475569" alt="6 open-weight models">
  <img src="https://img.shields.io/badge/license-Apache--2.0-b45309" alt="Apache-2.0">
</p>

---

## Why this matters

Clinical vision-language models increasingly read chest X-rays alongside prior or draft radiology reports. When a patient's scan changes or a draft report contains an error, most of the general and medical models we tested follow the text and respond much less to the radiograph (the chest-X-ray specialist CheXagent-2-3b is an exception and shows the opposite sign). **ModaLens** isolates this failure mode (*report anchoring*), traces where it happens inside the decoder, and provides three self-contained fixes that need no external classifier.

## How the audit works

| Arm | Input shown to model | What it measures |
| --- | --- | --- |
| **Report absent (`-R`)** | Swapped same-patient X-ray, no report | Baseline visual sensitivity |
| **Report present (`+R`)** | Swapped same-patient X-ray + unchanged report | Report-induced visual suppression |
| **Fixed-image corrupted report** | Original X-ray held fixed + 1 synthetic corrupted finding (templates inspired by ReXErr; no ReXErr data used) | Text override with zero image-swap confounding |

## Headline findings

**Scope.** The primary endpoint is 13 finding-specific questions on the `MIMIC-CXR` test split: 41,587 paired trials from 3,199 cases and 293 patients. `IU X-Ray` is the external cohort (300 reports, 3,900 trials). `VQA-RAD` and `SLAKE` are used only to test whether general medical VQA is retained after fine-tuning. Six open-weight models are evaluated (`MedGemma-27B`, `MedGemma-4B`, `Qwen3.5-27B`, `Qwen3.5-9B`, `CheXagent-2-3b`, `LLaVA-NeXT-7B`), and not every model is run on every dataset.

| Setting (`MedGemma-27B` primary unless noted) | Answer-change rate (`R_c`) | Balanced changed-case acc. (chance 50%) | Key takeaway |
| --- | :---: | :---: | --- |
| Report absent (`-R`, 41,587 MIMIC-CXR trials) | `19.9%` | `54.8%` | Baseline visual responsiveness |
| Report present (`+R`, 41,587 MIMIC-CXR trials) | `4.4%` | `34.8%` | **-15.5 pp** in answer-change rate (`Delta R = R_{+R} - R_{-R}`) (worst on acute findings: `2.9%`) |
| Fixed-image corrupted report (synthetic, `n=400`) | -- | `2.8%` | Drops from `79.5%` (`3.8%` on `Qwen3.5-27B`) |
| **MIT-2:** Indication-only input (training-free) | `14.6%` | `52.5%` | Recovers `65.4%` MIMIC & `95.0%` IU gap; `63.9%` corrupted report |
| **MIT-3b:** Describe X-ray first (training-free) | `18.3%` | `48.2%` | Recovers `89.4%` of the MIMIC gap (`99.6%` on Qwen3.5-27B, 6 findings); on Qwen3.5-27B thinking traces (`n=240`) stale rationalization falls `44% -> 0%` |
| **MIT-6:** Counterfactual LoRA (see note on replay) | `28.0%` | `52.3%` | No net-benefit gain over the report-present baseline on either cohort (13 questions `-0.001`, interval includes 0); a hybrid visual-margin gate gains about `+0.006`; the adapter was trained on the pair-level change flag; with 20% replay SLAKE closed accuracy returns to `82-83%`, VQA-RAD closed accuracy stays about 7 points below the base model |

**Decoder mechanism:** Report text is buffered across early layers (`L <= 21`) regardless of hedging, diverges in the mid-decoder depth window `L in [22, 27]` (not a discrete circuit), and by Layer 41 the cosine distance between original-image and swapped-image states is `8.8x` smaller with the report than without it (both distances are small, about `0.0002` vs `0.002`, `n=400`). Standard decoding fixes (`VCD <= 1.0%`, `PAI <= 1.5%`, `CoT 1.1%`, two-image `0.0%`) fail under conflicting reports, whereas `MIT-6` raises that Layer-41 distance `16.5x` (to about `0.005`).

**Note on the MIT-6 row.** The answer-change rate, the changed-case accuracy and the Layer-41 figure come from the adapter trained without VQA replay (run records `w6-g5` and `w6-g8`). The SLAKE figure comes from the adapter trained with 20% VQA replay (run records `w7-g11`), which was evaluated on the 6-finding MIMIC-CXR subset and not on the full 41,587 trials. The record for each number is listed in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

**Note on the changed-case accuracy column (2026-12-09).** The label of the swapped image is defined as the swapped study's own label for the finding the question asks about. Until 9 December 2026 this column showed values scored on a different field (`41.6%`, `25.7%`, `38.5%`, `36.6%`, `44.0%`): a pair-level change flag that the per-finding pairs files carried over unchanged from the one-question file (18,962 trials flagged as label-changed, against 8,416 on the asked finding's label). The table now shows balanced changed-case accuracy on the asked finding's label, for which chance is 50%. These come from the run record `results/mimic-cxr/20261209T123218Z-mimic-cxr-rv5-asked-label-arms13-b379b469-seed0`, which reports both labels side by side. The answer-change rates do not depend on the label and are unchanged. The net benefit and hybrid-gate figures on the asked finding's label are in `...rv5-asked-label-utility...`. The cause, the fix and the list of corrected records are in the label section of [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Quickstart

This check needs no GPU and no patient data. It needs Python 3.10 or newer and a `git clone` of this repository (the record check reads `git ls-files`, so a zip export without the `.git` folder will not work).

```bash
git clone https://github.com/criticaldata/MODALENS.git
cd MODALENS
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # numpy, jsonschema, pytest, ruff; no torch
pytest tests/test_run_records.py   # tests of the run-record check
python scripts/check_run_records.py
```

The last command prints how many committed run records pass `schemas/run.schema.json` and how many older records are exempt because they are listed in `tests/run_record_baseline.txt`. Exit code 0 means that no record outside that list fails.

To recompute the primary estimate on CPU from the committed per-trial outputs (about one second, no model is run):

```bash
python scripts/summarize_primary_13q.py --out-dir /tmp/primary13q
```

The output in `/tmp/primary13q/metrics/` should match `results/mimic-cxr/20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0/metrics/`. The answer-change counts are exact, and the intervals are a seeded bootstrap.

Running the models needs a GPU, the `[models]` extra (`pip install -e ".[models]"`), access to the gated model weights on Hugging Face, and your own credentialed access to MIMIC-CXR. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) maps each claim in the paper to its script, its committed run record and what it needs.

## Repository structure

```text
modalens/     Core library (pairing, model rendering, lens and NLA wrappers, probe, stats, dataset adapters)
scripts/      Audit, mitigation, evaluation, CPU summary scripts, and paper_figures/ (Main Figs. 1-5, Supp. Figs. S1-S2)
slurm/        Job launchers for the MIT ORCD cluster (paths are specific to that cluster)
results/      JSON run records and checksums, one folder per run; results/INDEX.md lists them
schemas/      JSON Schema for run-record validation
configs/      Frozen protocol, hedging lexicon, smoke-test config
docs/         REPRODUCE.md: paper claim -> script -> run record
tests/        Unit and contract test suite
archive/      Scripts and launchers that nothing else refers to, kept for the record (see archive/README.md)
```

## Data governance and reproducibility

- **No patient data or credentials are committed.** `MIMIC-CXR` requires your own PhysioNet Credentialed Health Data License and is read in place without copying. Committed records use non-joinable pseudonyms (`img_`, `s_`, `p_`).
- **Run records.** Every record under `results/` is checked against `schemas/run.schema.json`. Records written before the check existed are listed in `tests/run_record_baseline.txt` and do not all pass it. [`results/INDEX.md`](results/INDEX.md) lists every record and marks the ones that were superseded. A record whose numbers were corrected in part by a later record stays current and carries a dated `Correction` entry in its `limitations` that names the later record.
- **Older material.** The repository began as a study of an earlier hypothesis (a "commitment layer") on more datasets, including OmniMedVQA and ProbMed. Those records, and the generated summary in [`results/paper/`](results/paper/README.md), are kept for provenance. The current paper does not use them, except for a few negative-control rows in the supplementary that [`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists.
- **Pre-specification and full rules:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) (section 13 is the plan the current paper follows).
- **License:** Apache-2.0 (`LICENSE`, `NOTICE`).
