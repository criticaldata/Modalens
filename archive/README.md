# archive

Code that nothing else in the repository refers to. It is kept for the record and is not part
of the reproduction path in [`docs/REPRODUCE.md`](../docs/REPRODUCE.md). Nothing here was
deleted: every file was moved with `git mv` on 2026-12-09, so `git log --follow <file>` shows
its history.

## How the list was made

A script or launcher was moved here when all of these held on 2026-12-09:

- no document, test, library module or committed run record (`results/**`) mentions its name;
- no script or launcher that is still in use mentions its name;
- for a launcher, it starts no script that is still in use, and no later step reads a file it
  writes;
- no committed run record names it in its `command`.

A script that only an archived launcher calls was moved with that launcher.

## What is here

`archive/scripts/`

| File | What it was for |
|---|---|
| `download_probmed_direct.py` | Download selected files of the gated ProbMed release (earlier study). |
| `download_probmed_release.py` | Download the whole gated ProbMed release (earlier study). |
| `emit_family_prespecified_table.py` | Print LaTeX rows for the cross-model table from an aggregator JSON. |
| `read_flipped_cases.py` | Ad hoc listing of flipped cases from the per-finding stores. It reads the pairs-file `discordant_answer`, which is not the asked finding's label in per-finding files (see `docs/REPRODUCE.md`). |
| `run_on_gpu.sh` | Run a job under a GPU lease on a shared workstation, before the work moved to SLURM. |
| `run_prompt_template_robustness.py` | EXP-M53 prompt-template robustness run. No committed record. |
| `run_slake_exp_s38_abstention_regime.py` | EXP-S38 SLAKE abstention regime sweep. No committed record. |
| `summarize_per_finding_probe.py` | EXP-M21 per-finding probe AUROC summary. No committed record. |
| `summarize_probmed_per_family.py` | Per-family breakdown of the ProbMed commitment run (earlier study). |

`archive/slurm/`

| File | What it was for |
|---|---|
| `00-env-and-sm01-smoke.sh` | First environment build and smoke job. `slurm/00-envsetup-smoke.sh` replaced it. |
| `08-fetch-dataset.sh` | Dataset download job. |
| `09-prefetch-model.sh` | Model weight download job. |
| `10b-mimic-one-split.sh` | Manifest and pairs for one split. `slurm/10-mimic-manifest-and-pairs.sh` takes `SPLITS`. |
| `13-cache-model-ablation.sh` | Model-ablation caching. Nothing reads the stores it writes. |
| `38-prompt-template-robustness.sh` | Launcher of `run_prompt_template_robustness.py`. |
| `39-per-finding-probe.sh` | Launcher of `summarize_per_finding_probe.py`. |
| `probe412.sh`, `probe_gen_412.py` | One-off generation probe for experiment 412. |

## Running something from here

These files resolve the repository root from their own location and expect to sit in
`scripts/` or `slurm/`. Move the file back (`git mv archive/scripts/<file> scripts/`) before
running it.

## Looked unreferenced, kept in place

- `scripts/run_wave3_p42_build_benchmarks.py`: nothing names it, but it builds the benchmark
  files that `run_wave3_p42_nonbinary.py`, `run_wave6_gpu_g1_antiforgetting.py` and
  `run_wave7_g11_replay_mit6.py` read.
- `scripts/omnimedvqa_pool_export.py`: the only code that rebuilds the OmniMedVQA case pool.
- `scripts/probmed_ci_and_bias.py`: wrote `metrics/probmed_ci_and_bias.json` of a committed
  ProbMed record.
- `scripts/run_wave6_gpu_g10_chexpert.py` and `slurm/104-wave6-g10-chexpert.sh`: no committed
  record, but `slurm/106-wave6-b200-chain-27b.sh` runs the script as its third step and the
  experiment is G10 of the plan in CONTRIBUTING section 13.4.
- `slurm/49-base-gemma-mimic-411.sh` and `slurm/53-tunedlens-per-finding-405.sh`: they write
  stores that later launchers and scripts read.
