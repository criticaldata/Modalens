<p align="center">
  <img src="assets/modalens-mark.svg" width="200" alt="MODALENS: an eye reading a medical VLM layer by layer, two grounding trajectories converging at the commitment layer">
</p>

<h1 align="center">MODALENS</h1>

<p align="center"><b>Moda</b>lity-grounding <b>Lens</b> for medical vision-language models.</p>

MODALENS measures and mitigates report anchoring in chest radiography vision-language models:
when a radiology report is in the prompt, how much does the model stop responding to the
radiograph. It runs paired image-swap audits with and without the report, fixed-image
report-error tests, decoder-level probes (logit lens, tuned lens, attention knockout, Natural
Language Autoencoders), and three mitigations (indication-only input, describe-image-first
prompting and a counterfactual LoRA).

> **Status note, 2026-12-09. Read this before the rest of the file.**
>
> The project started with a different hypothesis: that a model "commits" to its answer at one
> decoder layer (the **commitment layer**), and that cases where the answer ignores the image
> ("image-ignoring" cases) commit earlier. Sections 4, 6, 8, 9 and 12 were written for that
> study and still use its words. They are kept because the code they describe is still in the
> repository and the pre-registration in section 9 is part of the project record. That
> hypothesis was not confirmed (see [`results/paper/RESULTS.md`](results/paper/RESULTS.md)) and
> it is not what the current paper reports.
>
> The current paper follows the plan in **section 13**. Its primary endpoint is 13
> finding-specific questions on the MIMIC-CXR test split (41,587 paired trials, 3,199 cases,
> 293 patients). IU X-Ray is the external cohort. VQA-RAD and SLAKE are used only to test
> retention after fine-tuning. ProbMed, OmniMedVQA and MEDSYN belong to the earlier study.
> [`docs/REPRODUCE.md`](docs/REPRODUCE.md) maps each claim of the paper to its script and its
> committed run record.

Contributor documentation lives in this file: setup, the pipeline contract, dataset
ownership, reuse/licenses, the pre-registration, run-record requirements, and the reviewer
roster. The other documents are [`README.md`](README.md) (overview and quickstart),
[`docs/REPRODUCE.md`](docs/REPRODUCE.md) (paper claim to script to run record),
[`results/INDEX.md`](results/INDEX.md) (generated list of run records) and the README files
inside some result folders. MODALENS keeps a small numpy-only core (runs anywhere) and thin
reuse wrappers for the model work (run on the GPU box).

Plan and task tracker: see the issues on this repo (blocks RE/SM/DA/TR/PR/NL/IV/EV/GE/WR +
GL/IN/CT/ST).

## 1. Setup

```bash
git clone https://github.com/criticaldata/MODALENS.git
cd MODALENS

# core only (numpy): pairing, trajectory, probe, steer, eval, cluster, controls, stats, data, cli
pip install -e ".[dev]"

# on the GPU box, add the model + NLA extras
pip install -e ".[models,nla,dev]"
```

Individual extras, if you want them separately:

```bash
pip install -e .            # core (numpy only): pairing, trajectory, probe, steer, eval
pip install -e ".[models]"  # + torch/transformers for residual caching on the GPU box
pip install -e ".[nla]"     # + NLA inference client deps
pip install -e ".[dev]"     # + pytest/ruff
pip install -e ".[figures]" # + matplotlib, only for the paper figures (WR-01)
pip install -e ".[lora]"       # + peft, for the LoRA drivers (they fall back to built-in LoRA layers without it)
pip install -e ".[classifier]" # + torchxrayvision, only for scripts/run_classifier_labels.py
pip install -e ".[download]"   # + requests, only for the archived ProbMed download script
```

### Locked, reproducible environments (IN-02)

Two lockfiles pin exact working environments so "it works on my box" reproduces elsewhere.
Confidence differs sharply between them -- read the status line on each before trusting it.

**Core / dev (numpy-only) -- VERIFIED on 2026-07-18.** Runs on any ORCD node, no GPU needed.
Verified 2026-07-18 on an ORCD login/CPU node: `pytest -q` -> 33 passed, 10 skipped;
`ruff check .` clean. Lockfile: [`requirements-dev.lock.txt`](requirements-dev.lock.txt).
That count is historical: the suite has grown to 80 test files with 728 test functions
(counted 2026-12-09), and the lockfile has not been re-verified since. See the dated note in
section 2 for what a CPU-only run does today.

```bash
module load deprecated-modules gcc/12.2.0-x86_64 python/3.10.8-x86_64
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest -q
ruff check .
```

Notes:
- The system `python3` on ORCD nodes is 3.6.8 (too old; pyproject requires `>=3.10`). Load
  the module above -- `python/3.10.8-x86_64` requires `deprecated-modules` loaded first,
  then `gcc/12.2.0-x86_64` (loading it directly errors: "cannot be loaded as requested").
- Run `hash -r` immediately after the `module load`. Bash can keep `python3` hashed to the
  old system binary even though `$PATH` already points at the module's Python -- a command-
  hash quirk, not a `PATH` bug. Skipping this silently creates a venv on Python 3.6.
- **Module state does not persist across separate shell invocations** in some tooling (each
  Claude Code `Bash` call is a fresh shell) -- chain `module load && venv steps` in one shell
  session.
- Regenerate: `pip freeze | grep -v '^-e ' > requirements-dev.lock.txt`.

**Model / GPU environment -- SUGGESTED, NOT VALIDATED.** Written from a CPU-only node with
no GPU and no Hugging Face credentials, so nothing below was installed or run against a real
forward pass at the time of writing. Versions in
[`requirements-models.lock.txt`](requirements-models.lock.txt) are each package's latest
PyPI release as of the query date (live, not guessed). Whoever runs this on a real GPU
allocation MUST re-verify and re-freeze; see the TODO list at the top of that file. For
actually getting a GPU allocation on ORCD (partitions, paths, job scripts), see §9b.

```bash
# same base as above, then:
pip install -e ".[models,nla]"
pip install -r requirements-models.lock.txt   # or re-freeze after installing fresh
huggingface-cli login   # or: hf auth login (huggingface-cli is deprecated); gated model access
```

**Record the exact resolved HF revision** for MedGemma and the NLA checkpoints once
downloaded (RE-01's DoD requires pinning this -- both repos are gated and similarly named,
easy to mix up); see §8 for the pinned revisions currently in use.

## 2. Run the checks locally (the gate)

```bash
ruff check .                          # lint, must be clean
python scripts/check_run_records.py   # run records validate against the schema (#242)
pytest -q                             # numpy core + contract smoke; real-data tests skip
```

`.github/workflows/ci.yml` runs all three on every push and pull request, across Python
3.10 to 3.12. It is currently **disabled** in Settings, Actions, and has not run since
2026-07-17, so until someone re-enables it these three are the only gate and you have to
run them yourself before every push. (The disabled state was not re-checked on 2026-12-09.)

**State of the checks on 2026-12-09**, at commit `6040180` of branch
`chore/pre-submission-2026-12-09`:

- CPU-only install (numpy, pytest and jsonschema; no torch, no Pillow): `pytest -q` gives
  661 passed, 35 skipped, 0 failed. The skips are tests that need torch, Pillow or real data
  files. `python scripts/check_run_records.py`, `python scripts/build_results_index.py --check`
  and `python scripts/build_paper_results.py --check` all exit 0.
- Full environment on a cluster CPU node (torch 2.13.0 CPU build, no GPU): `pytest -q` gives
  799 passed, 10 skipped, 0 failed, run as four shards of the test files because the whole
  suite does not fit one 15-minute job. The 10 skips are `tests/test_dataset_smoke.py` and
  `tests/test_real_pipeline.py`, which need real data files named by environment variables.
- `ruff check .` is **not** clean: ruff 0.15.22 reports 152 findings, all in files that
  predate this branch (89 of them are `E702`, two statements on one line). The files this
  branch changed are clean. Until that debt is paid, lint the files you touch.

## 3. Testing policy (real data for behavior, tiny synthetic for shape)

Two tiers, no contradiction.

**Runs anywhere / locally** (tiny synthetic arrays, pure-shape contract checks only):
- `test_imports.py` imports the numpy core and builds the CLI.
- `test_contracts.py` pins each numpy module's input/output shapes and invariants.
- `test_controls.py`, `test_stats.py` pin the null-control and statistics helpers.

**Behavioral validation on real data** (does the model ignore the image, does the probe
fire). MODALENS's *claims* are validated on real data (MIMIC-CXR and IU X-Ray for the
current paper; ProbMed, VQA-RAD, SLAKE and OmniMedVQA in the earlier study) and real cached
readouts; no synthetic data is used for anything behavioral. These skip until you point them
at real files produced on the box (the paths below are examples from one machine):

```bash
export MODALENS_MANIFEST=/data/DATASETS/mimic-cxr/manifest.csv     # real case manifest
export MODALENS_READOUTS=/data/bodhi-vlm-probing/readouts/mimic.npz # tuned-lens readouts
export MODALENS_ABSTENTION=/data/bodhi-vlm-probing/abstention/mimic.npz
pytest tests/test_real_pipeline.py -q
```

When a real-data test surfaces a problem, that is the trigger to open the fix as a PR and
request review (roster in §11).

## 4. Reproduce the pipeline (CLI)

The `modalens` command below is the lens pipeline of the earlier study (pair, cache readouts,
commitment test, abstention). All subcommands still exist. The results of the current paper
are produced by the drivers in `scripts/`, not by this CLI: see
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

```bash
# list the registered datasets, their owners, and the smoke env var for each
modalens datasets

# run your dataset adapter: raw data -> shared Case manifest.csv (--limit 1 for the smoke)
modalens ingest --dataset mimic-cxr --raw "$MIMIC_CXR_RAW" --out manifest.csv --limit 1

# build the concordant/discordant pairs from a real manifest
modalens pair --manifest /data/DATASETS/mimic-cxr/manifest.csv --out pairs.json --seed 0

# GPU smoke: pinned multimodal MedGemma + explicit logit-lens baseline (one real pair)
modalens cache --dataset vqa-rad --pairs pairs.json --answers yes no \
  --out vqarad_logit_smoke.npz --limit 1

# list the released NLA checkpoints and their fixed read layers (L41 for Gemma-3-27B)
modalens nla-models

# one-sided test that image-ignoring cases commit earlier (needs real .npy of layers)
modalens commitment-test --ignoring ignoring_layers.npy --grounded grounded_layers.npy

# AURC / risk-coverage for the grounded-abstention trigger (needs real .npy arrays)
modalens abstention --confidence conf.npy --correct correct.npy
```

`modalens cache` requires the `[models]` extra and accepted Hugging Face access to
`google/medgemma-27b-it`. Its NPZ provenance says `readout_method=logit_lens`; do not describe
that artifact as a trained tuned lens. GL-03 was open when this was written (2026-07-22); for
later tuned-lens records see `results/mimic-cxr/404-tuned-lens-seed-stability` and
`results/mimic-cxr/405-lens-arbitration`. The default checkpoint revision and prompt format
are pinned in `modalens.render`.

NLA verbalization reuses the released repo verbatim (do not re-implement it). Upstream
`nla_inference.py` takes a LOCAL HF-format checkpoint directory (the one containing
`nla_meta.yaml`), not a bare hub id, so resolve it first:

```bash
# 1. materialize the actor checkpoint locally (writes nla_meta.yaml alongside the weights)
python -c "from huggingface_hub import snapshot_download; \
print(snapshot_download('kitft/nla-gemma3-27b-L41-av'))"
# -> prints e.g. /home/you/.cache/huggingface/hub/models--kitft--nla-gemma3-27b-L41-av/snapshots/<rev>

# 2. on the box, after standing up the SGLang server against that same dir per the NLA repo:
CKPT=$(python -c "from huggingface_hub import snapshot_download; \
print(snapshot_download('kitft/nla-gemma3-27b-L41-av'))")
python nla_inference.py "$CKPT" \
    --sglang-url http://localhost:30000 \
    --parquet /data/bodhi-vlm-probing/residuals/image_ignoring_L41.parquet
```

Or route through the wrapper, which calls `ensure_local_checkpoint` (snapshot-download) for
you: `modalens.nla.run_av(av_checkpoint="kitft/nla-gemma3-27b-L41-av", parquet_path=...)`.

## 5. Contribution workflow

```bash
git checkout main && git pull
git checkout -b feat/<block>-<id>     # e.g. feat/controls-ct01
# ... code + tests ...
ruff check . && pytest -q
git commit -m "feat(<area>): <what> (<ID>, #<issue>)"
git push -u origin feat/<block>-<id>
# open a PR; use "Closes #<issue>"; request the reviewer roster
```

Conventions:
- **One issue per PR**, titled `feat(area): ... (ID)`, body links `Closes #N`.
- **Reuse the originals.** Build on `kitft/natural_language_autoencoders`, the tuned-lens
  library, and an off-the-shelf SAE. Our own code is only the pairing, the probe, and the
  steering direction. Keep it that way; see §8.
- **Prefer real data; 1-sample smoke tests are welcome.** Behavioral validation uses real
  data (tests skip when absent). Tiny synthetic arrays are fine only for pure-shape contract
  checks. Every dataset owner should get their per-dataset smoke green (see §7).
- **Follow the pipeline contract** in §6: match the shared object shapes and reuse upstream;
  implement only the missing adapter for your part.
- **Contributor documentation goes in this file**, as a section. The standalone documents
  are `README.md`, `docs/REPRODUCE.md`, the generated `results/INDEX.md` and the README
  files inside result folders; do not add others without a reason.
- **Re-read `main` before touching a file** so you do not duplicate a fix landed under
  another issue.
- **Merge audits count comment verdicts, not just review objects.** The verdict convention
  here is a MERGE or APPROVE line written in a plain comment, which creates no review
  object, so `reviews=0` does not mean unreviewed. An audit that
  counts only review objects manufactures false positives against properly reviewed work,
  which is how #435 misfiled #322, so any review-coverage audit must read both.

## 6. Pipeline contract

Read this before building anything so every dataset and stage stays compatible. The rule:
**reuse the shared objects and upstream code; implement only the missing adapter for your
part.** If your piece produces or consumes one of the objects below, match its shape exactly.

### Does the repo support an end-to-end run today?

*This subsection describes the `modalens` CLI lens pipeline as of July 2026. The audits and
mitigations of the current paper run through `scripts/` and `slurm/`
([`docs/REPRODUCE.md`](docs/REPRODUCE.md)).*

**Baseline only.** `modalens.render.MedGemmaLogitLens` renders image+question pairs into the
pinned multimodal MedGemma checkpoint, captures decoder residuals, and applies the model's
final norm/unembedding as a **logit-lens baseline**. It is sufficient for plumbing and baseline
trajectories, but it is not the intended trained lens:

- **GL-01** is implemented by the multimodal renderer and cache CLI.
- **GL-03** remains open: no verified tuned lens for the MedGemma decoder is released, so one
  must be trained and validated before tuned-lens scientific claims are made.

### The one data flow (match these shapes)

```
raw dataset ──(adapter, per owner)──> manifest.csv        Case(case_id,patient_id,image_id,report,label)
manifest ──load_cases──> list[Case] ──build_pairs──> list[Pair]   (concordant + discordant image ids)
Pair ──render_and_readout(pair, condition)──> (readout, all_layer_residual)     GL-01
        readout:            (n_layers, n_answers)      candidate logits (logit baseline or tuned)
        all_layer_residual: (n_layers, d_model)        decoder residual at every layer
cache_readouts ──> ReadoutStore(.npz):
        concordant / discordant: (N, n_layers, n_answers)
        all_layer_residual:      (N, n_layers, d_model)     <- feeds probe + steering
                                 stored bfloat16-as-uint16, NOT float16 (#403); read it
                                 via ReadoutStore.residuals_as_float32()
        read_layer_residual:     (N, d_model) at L41        <- feeds NLA verbalization
ReadoutStore ──trajectory──> divergence, commitment_layer, image_ignoring   (TR-03/04/05)
all_layer_residual + labels ──probe──> per-layer probe, abstention          (PR)
all_layer_residual@commitment_layer ──steer──> flip / degradation           (IV)
read_layer_residual (image-ignoring) ──nla/verbalize──> text ──cluster──> taxonomy   (NL)
per-case arrays ──eval / stats / controls──> AURC, tests, CIs, null baselines   (EV/ST/CT)
```

### Residual storage dtype: bfloat16, never float16 (#403)

`all_layer_residual` is stored as **bfloat16 carried in a uint16 array**, not float16. Read it
through `ReadoutStore.residuals_as_float32()` rather than touching the raw array, and let
`_stack_residuals_for_storage` do the writing.

The decoder runs in bfloat16, whose exponent range matches float32. float16's range is far
narrower, and its 65504 ceiling sits *below* the magnitudes the late layers actually reach, so
casting on the way to disk silently wrote `inf`. Measured on the committed MIMIC stores before
the fix: 27B layers 50-60 and 4B layers 28-32 non-finite, the deepest of them on 100% of cases.
Nothing raised. An `inf` standardizes to `nan`, and a probe fit on that layer returns AUROC
0.5, which reads as "no signal here" rather than as corruption, so it survived review and
reached committed results.

Three rules follow, and all three exist because one of them was missing:

- **Never cast residuals to float16.** float32 would also be correct but doubles a store that
  is already this project's binding disk constraint; bfloat16 keeps the range at the same 2
  bytes. The tradeoff is mantissa bits (8 against float16's 11), which a probe standardizes
  away, whereas the lost range destroyed the value outright.
- **Never write a store without the finiteness guard.** `assert_finite_residuals` refuses the
  write and names the offending layers. Its absence is the entire reason this was found
  downstream instead of at the point of failure.
- **Never infer trustworthiness from dtype.** `ReadoutStore.residual_storage` records the
  encoding explicitly. A store predating #403 is untagged and may hold `inf`; reading one
  through `residuals_as_float32()` warns rather than returning the corruption silently.

`scripts/audit_residual_stores.py` audits any store on disk for this, CPU only. It reports the
first corrupt layer rather than a yes/no verdict, because corruption starting at layer 50 of 62
still leaves a layer-20 probe valid while layer 28 of 34 does not, and those need different
decisions.

### Which upstream covers which issue (implement only the gap)

| Stage | Issue | Upstream that covers most of it | The adapter you write |
|---|---|---|---|
| Forward + residuals | GL-01 #48 | `transformers` (`output_hidden_states`); Anthropic NLA `datagen` for Gemma activation capture | `render.MedGemmaLogitLens`: image+question chat template, exact answer position, decoder-state alignment |
| Answer space | GL-02 #49 | `transformers` tokenizer | per-dataset candidate answer set -> vocab ids |
| Tuned lens | GL-03 #50 / RE-04 #4 / TR-02 #17 | `tuned_lens` library (apply + train) | **train** a lens for MedGemma (no released one); `lens.py` wrapper is done |
| Verbalization | NL-01 #24 / RE-02 #2 / RE-03 #3 | `kitft/natural_language_autoencoders` (AV/AR, `nla_inference.py`) verbatim | only the activation parquet format (`nla.write_activation_parquet`), done |
| SAE fallback | RE-05 #5 | an off-the-shelf SAE trainer | `sae.py` thin wrapper, done |
| Ingest | DA-03/04/05, mimic | each dataset's own loaders | `modalens/datasets/<name>.build_manifest` -> `Case` rows |
| Pairing/trajectory/probe/steer/eval/stats/controls | DA-02, TR, PR, IV, EV, ST, CT | none (ours, numpy) | already built; consume the shapes above |

### Known incompatibilities and decisions (flag these in review)

- **A. Per-layer residuals were not cached.** The probe needs `(N, n_layers, d_model)` and
  steering needs each case's commitment-layer residual, but the old `ReadoutStore` kept only
  the single NLA-layer residual. **Resolved:** `ReadoutStore.all_layer_residual` +
  `commitment_layer_residual(...)`; `render_and_readout` now returns the all-layer residual.
- **B. Steering target layer varies per case** (the commitment layer differs), so all-layer
  residuals are required, same fix as A.
- **C. `decode_fn` for steering is model-side** (the tuned lens at the target layer). It is
  produced by GL-01/`lens.py`, not yet wired; steering logic is done and waits on it.
- **D. Answer space differs per dataset** (`n_answers` varies), which is fine within a
  dataset, but cross-dataset transfer (GE-02) needs an aligned/mapped answer space, define
  it in GL-02. **MIMIC-CXR's choice (GL-06 #74):** of the three options, (1) the 14-way
  CheXpert set, (2) a top-k report-derived vocabulary, (3) per-question binarization
  (`"is <finding> present?"` → `yes`/`no`), MIMIC uses **option 3**. It keeps the readout a
  single-token `["yes","no"]` set, reuses `answer_token_ids_for` unchanged, and sidesteps the
  #131 blocker that killed option 1: the CheXpert finding names are multi-token, so they cannot
  be a closed single-token answer space. `CHEXPERT_LABELS` is still carried in `Case.label`
  for the multi-label analysis (EXP-M23 #86), which is a separate readout, not the lens.
  `answer_token_ids_for` raises loudly on an empty or colliding set, so the real MedGemma
  processor is checked at cache time (the contract is unit-tested with a fake tokenizer).
- **E. No released tuned lens for MedGemma** (GL-03): the cache CLI labels current artifacts
  `readout_method=logit_lens`. Training remains required for tuned-lens claims.
- **F. NLA reads a fixed layer (L41 for Gemma-3-27B).** Verbalize at L41 even if the
  empirical commitment layer differs, and report the mismatch.
- **G. NLA `datagen` is text-only.** MedGemma is multimodal, so image-token rendering in
  GL-01 is ours, not covered upstream.
- **H. MIMIC-CXR `Case.report` is FINDINGS + IMPRESSION only (DA-08 #73).** Raw report .txt
  files are split into sections with the vendored MIT-LCP `section_parser.py` (§8);
  only FINDINGS and IMPRESSION are kept (joined in that order), de-id `___` placeholders are
  stripped, and a study with neither section is dropped from the manifest (fail-closed, logged
  as `n_no_section`) rather than silently kept with an unrelated section (e.g. just the
  preamble/history).
- **I. MIMIC-CXR discordant swaps exclude same-study siblings and prefer a different
  CheXpert profile (DA-09 #75).** `build_manifest` drops non-frontal `ViewPosition` rows
  (kept: `PA`/`AP`; logged as `n_non_frontal`) so a swap is always like-for-like on view.
  `mimic_cxr.build_pairs_for_mimic_cxr` wraps the generic `pairing.build_pairs` with a
  `group_key` derived from the study id encoded in `Case.image_id`, so a same-patient swap
  can never pick a sibling image from the same study/exam; among the remaining same-patient
  candidates it prefers one with a different primary CheXpert finding (the cleanest signal)
  and falls back to any other same-patient image otherwise. `Pair.swap_source` values are
  unchanged (`same_patient`/`different_label`/`random`); not exposed on the shared
  `modalens pair` CLI (dataset-agnostic) -- call `build_pairs_for_mimic_cxr` directly.
- **J. MIMIC-CXR `Case.label` is the full CheXpert positive set, and `Pair.discordant_answer`
  scores the swap (GL-06 #135).** `Case.label` is the `|`-joined positive findings in
  `CHEXPERT_LABELS` order (primary first, so `label.split("|")[0]` is the question's finding),
  not just the primary -- it round-trips through the manifest and lets a discordant swap be
  scored against the swapped image's real findings. `build_pairs_for_mimic_cxr` sets
  `Pair.discordant_answer` (`yes`/`no`) by testing the question's finding against the swapped
  image's full positive set, so "did the model track the swapped image" is scoreable;
  `eval.condition_accuracy` reports concordant vs discordant accuracy against each condition's
  own truth. Deriving this from the primary finding alone mislabels multi-positive images.
  *Corrected 2026-12-09.* "The question's finding" was implemented as the case's primary
  finding (`label.split("|")[0]`). That is the asked finding only in the one-question design.
  A per-finding manifest keeps `label` and changes the question, so every per-finding pairs
  file (`mimic_<split>_<finding>.json`) carried the one-question value of
  `discordant_answer` unchanged: one value per pair for all findings. The function now reads
  the asked finding from the case's question, or takes `finding=`. For pairs files and
  per-trial outputs written before that date, do not read the field in a per-finding design:
  call `mimic_cxr.substitute_asked_label` (file handling in `scripts/asked_label.py`). The
  rule is pinned by `tests/test_per_finding_substitute_label.py`.

### Layer convention

Hugging Face returns embeddings plus 62 decoder states. The renderer drops
the embedding entry, uses the final valid generation-prompt token, and stores 62 rows so index
41 is the output of decoder layer 41 under the zero-based MODALENS/NLA convention. The NPZ
records model id/revision, prompt version, answer labels, and readout method.

**Inner-decoder unwrap and the last entry (GL-05 #65).** `TunedLensReadout._unwrap_text_decoder`
returns `model.model.language_model` on transformers 5.x (`model.language_model` on 4.5x): the
`Gemma3TextModel` with 62 `Gemma3DecoderLayer` blocks and width 5376, both read from
`text_config`. Never the `Gemma3ForConditionalGeneration` wrapper, never the text-only `-text-it`
checkpoint. `output_hidden_states` on the wrapper is collected by hooks on those same blocks, so
the wrapper and the inner decoder return the same 63-entry tuple: entry 0 is the scaled token
embedding and entry i+1 is block i's own output for i in 0..60. Entry 62 is not block 61's
output: transformers' `capture_outputs` (`tie_last_hidden_states=True`) replaces it with
`last_hidden_state`, the post-final-norm tensor. Stored row 61 is therefore the post-norm state,
for the renderer and for `scripts/train_medgemma_tuned_lens.py` alike (both take
`hidden_states[1:]`), so the lens's translator 61 is trained and applied on the same tensor. The
logit-lens final row uses the model's own logits and is unaffected. Any reader that treats row
61 as block 61's raw residual is off by one RMSNorm at that single index. Pinned from the config
alone by `tests/test_decoder_unwrap.py`; measured on the real checkpoint by
`scripts/verify_decoder_unwrap_and_residual_convention.py`
(`results/mimic-cxr/20260905T225759Z-mimic-cxr-decoder-unwrap-check-a04742a-seed0`).

### GL-03: MedGemma tuned lens

Train a verified tuned lens for the MedGemma-27B **inner text decoder**. The logit-lens
baseline under `results/vqa-rad/` is plumbing only and must not be reported as a tuned lens.

**Decision:**

| Option | Status |
|---|---|
| (A) Train a MedGemma lens | **Selected.** No verified MedGemma checkpoint exists. |
| (B) Transfer a Gemma-3 lens | Rejected without quantitative validation. `uzaymacar/gemma-3-27b-tuned-lens` targets `google/gemma-3-27b-it` and documents `d_model=4096`; our MedGemma residual stream is `(62, 5376)`. Shape mismatch alone is enough to refuse silent transfer. |
| (C) Keep logit lens only | Temporary baseline only; not the scientific readout. |

Pinned multimodal evaluation model: `google/medgemma-27b-it`, revision
`2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`, decoder unwrapped `language_model`
(`TunedLensReadout._unwrap_text_decoder`), 62 layers / 5376 width.

Training may load the multimodal wrapper and attach the lens to the unwrapped decoder, or load
an architecture-matched text decoder after proving identical `num_hidden_layers`, `hidden_size`,
and unembedding hash. Prefer the multimodal unwrap so the lens is trained against the same
weights used at evaluation time.

Upstream gap: `tuned_lens.model_surgery.get_final_norm` does not recognize
`Gemma3TextModel`, so `TunedLens.from_model(decoder)` fails on the MedGemma unwrap. Build the
lens from the decoder `norm` + multimodal `get_output_embeddings()` (same path as the logit-lens
baseline; see `modalens.lens.build_medgemma_unembed`) until upstream surgery is extended or we
vendor a thin adapter.

**Dataset ownership vs lens corpus.** Per team assignment, Max owns VQA-RAD evaluation for
this workstream (and SLAKE). Do not take OmniMedVQA or MEDSYN. Lens training needs a separate
**text corpus** (next-token KL against the frozen decoder): that corpus is infrastructure for
GL-03, not a new MODALENS evaluation dataset and not a claim on someone else's dataset.

**Data split (no leakage):**

| Split | Purpose | Rule |
|---|---|---|
| Train | Fit affine translators | Independent public text corpus (e.g. WikiText); hashed and recorded |
| Validation | Checkpoint selection | Held-out text from that corpus; never the VQA-RAD pilot pairs |
| Evaluation | Trajectory / flip metrics | The recorded 52-case VQA-RAD pairs only |

Do not use the 52 VQA-RAD evaluation pairs for training or early stopping.

**Profile before full train.** Run `scripts/profile_tuned_lens_memory.py` on one H100 and
record: (1) peak memory to load the frozen model; (2) peak memory + tokens/s for a training
step on layers `{0, 31, 61}` only; (3) peak memory + tokens/s for a training step on all 62
translators. Use the measured numbers to size `tokens_per_step`, sequence length, and whether
multi-GPU / FSDP is required. Do not guess H100-hours before this profile.

**Full training** reuses upstream `python -m tuned_lens train` where possible. Required run
record fields are in §10. At minimum log: model name + immutable revision; corpus name/revision
+ train/val SHA-256; optimizer, LR, weight decay, tokens/step, steps, seed; checkpoint cadence
and selected checkpoint hash; held-out CE / KL vs logit lens; environment capture.

**Acceptance (from #50), and the convergence + non-inferiority criterion posted on #50
2026-07-22:**

- [x] Lens loads only via explicit `lens_resource` / `--lens` (enforced; Gemma3 Unembed adapter)
- [x] Per-layer readout shape `(n_layers, n_answers)` on real VQA-RAD cases (`52x62x2`)
- [ ] Val KL improving less than ~2% over the last 500 training steps (plateau)
- [ ] Non-inferior to the logit lens on VQA-RAD concordant accuracy
- [x] Source, license, revision pinned in §8 (interim; checkpoint on cluster storage)

**Interim status (2026-07-22):**

1. Memory profile on one free H100: load ~51 GiB; all-62-layer step ~72 GiB (detached teacher).
2. Smoke train: 100 steps WikiText-2 -> val KL 829; VQA-RAD flip 15% / acc 58%.
3. Longer train: 1000 steps WikiText-103 -> val KL **233**; VQA-RAD flip **31%** / acc **65%**.
4. Extended train: 2000 steps WikiText-103 -> val KL **195** (best @1700); VQA-RAD flip **35%** /
   acc **67%** on the same 52-case full image-decisive yield.
5. Still below the logit-lens baseline (flip 62% / acc 73%): not yet promoted to the scientific
   readout. Neither acceptance box above is checked yet; training continues against the #50
   criterion, not a fixed step count.

## 7. Datasets (one owner each)

Each dataset has an owner and one adapter file in `modalens/datasets/`. Implement your
`build_manifest` (raw -> shared `Case` rows), produce even a 1-row real manifest, and get
your smoke green.

| Dataset | Owner | Data | Smoke env var |
|---|---|---|---|
| mimic-cxr | @felipeocampoos | `/orcd/pool/006/lceli_shared/data` (mimic-cxr-images/ + mimic-cxr-reports/ + mimic-cxr-gemma/ labels+split; ready, keep in place) | `MODALENS_MIMIC_CXR_MANIFEST` |
| probmed | @PeterLi-jpg | HF/GitHub | `MODALENS_PROBMED_MANIFEST` |
| vqa-rad / slake | @maximinl | OSF / HF | `MODALENS_VQA_RAD_MANIFEST` / `MODALENS_SLAKE_MANIFEST` |
| omnimedvqa | @sebasmos | HF `foreverbeliever/OmniMedVQA` (unzip: `Images/` + `QA_information/{Open,Restricted}-access/*.json`); open-access split ships images | `MODALENS_OMNIMEDVQA_MANIFEST` |
| medsyn | @duckyquang | `github.com/jianing-lab/MEDSYN` (arXiv:2602.21950; **unreleased** -- "Coming soon" placeholder, no license) | `MODALENS_MEDSYN_MANIFEST` |

Roles in the current paper: **mimic-cxr** is the primary cohort; **vqa-rad** and **slake**
are used only to test retention after fine-tuning; **probmed**, **omnimedvqa** and **medsyn**
belong to the earlier study (their records stay under `results/`). The external cohort,
**IU X-Ray** (NLM Open-i), has no adapter in `modalens/datasets/` and is not listed by
`modalens datasets`: its pairs are built by `scripts/build_iuxray_pairs.py` and its records
are under `results/iu-xray/`.

### Causal swap / manipulation types (do not conflate)

`build_pairs` always emits concordant/discordant image ids, but **how those ids are chosen
differs by dataset**. When reporting WR-01 results, label the manipulation type per dataset;
a shared `Pair` schema does not imply a shared causal claim.

| Dataset | What `patient_id` means | Discordant construction | Causal claim it supports |
|---|---|---|---|
| MIMIC-CXR | Real patient id | Same-patient image swap (DA-09 excludes same-study siblings); random-fallback excluded from primary analysis | Within-patient image change with report held fixed |
| ProbMed | Study / case grouping per adapter | Same image, question / label perturbation (text side changes) | Text-side control with image held fixed |
| VQA-RAD / SLAKE (cross-image pilot) | Deterministic *swap-group id* = hash of the normalized question (**not** a real patient id) | Two **different** real images that share the same English yes/no question with opposite answers; each source image used in at most one pair | Cross-image, image-decisive yes/no flip under a fixed question |
| OmniMedVQA (#15) | *Swap-group id* = the question + its option set (**not** a real patient id) | Same question + same options, swap in a **different image whose correct answer differs** (`Pair.swap_source=cross_image_counterfactual`); readout is the MCQ letter, `Case.label` keeps the modality. `build_pairs_for_omnimedvqa` | Cross-image, image-decisive MCQ flip under a fixed question, measured per modality (GE-03 #39) |
| SLAKE (region mask, #121) | N/A for this path (`build_region_mask_pairs` emits `Pair`s directly) | Same case / same question; discordant image blacks out the annotated organ (`Pair.swap_source=region_mask`) via `mask.png` or `detection.json` | In-case spatial lesion: answer should change if the model used that region |
| MEDSYN (#113) | The clinical case id (groups a case's many CE images) | **Cross-case, modality-matched** swap: same CE type (CT↔CT) from a *different* case, FDx MCQ held fixed (`Pair.swap_source=cross_case_same_modality`); within-case swaps are omitted (a case's images share one diagnosis → no-op), cross-modality fallback off by default. `build_pairs_for_medsyn` | Multi-evidence external validity: does the commitment layer hold when a case carries many images (GE-03 #39) |

VQA-RAD's and SLAKE's cross-image pilots are deliberate and leakage-resistant (see
`modalens/datasets/vqarad.py` and `slake.py`), but they are **not** MIMIC's within-patient
swap and **not** ProbMed's same-image text control. SLAKE's region-mask path
(`slake.build_region_mask_pairs`) is the fourth manipulation: concordance is the same
image with/without the annotated organ, removing the cross-case confound.

### Smoke test (1 sample, real data preferred)

Each owner implements `modalens/datasets/<name>.build_manifest`, then runs it through the
shared CLI (`modalens datasets` lists names/owners/env vars; `modalens ingest` dispatches to
the adapter) to produce even a 1-row real manifest, then points the smoke at it:

```bash
modalens datasets                                             # names, owners, smoke env vars
modalens ingest --dataset mimic-cxr --raw "$RAW" --out mimic_1row.csv --limit 1
MODALENS_MIMIC_CXR_MANIFEST=mimic_1row.csv pytest tests/test_dataset_smoke.py -k mimic
```

Green means your ingest is pipeline-compatible. The full offline chain smoke runs on a real
1-case `ReadoutStore`:

```bash
MODALENS_SMOKE_READOUTS=/path/to/one_case_store.npz pytest tests/test_dataset_smoke.py -k offline
```

Tiny synthetic arrays are acceptable only for pure-shape contract checks; anything measuring
behavior uses real data.

### GPU baseline smoke

The model is gated. Accept its Hugging Face terms and authenticate on the GPU box first.
The model and revision are pinned by default:

```bash
modalens pair --manifest vqarad.csv --out pairs.json --no-random-fallback
modalens cache --dataset vqa-rad --pairs pairs.json --answers yes no \
  --out vqarad_logit_smoke.npz --limit 1
MODALENS_SMOKE_READOUTS=vqarad_logit_smoke.npz \
  pytest tests/test_dataset_smoke.py -k offline
```

## 8. Reuse and licenses (RE-06)

MODALENS is deliberately thin: the interpretability machinery is borrowed, and only three
pieces are genuinely ours (the concordant/discordant pairing, the per-layer probe, and the
difference-of-means steering direction). This section records what we reuse so the paper's
reuse statement (WR-03) is exact. Fill the commit/version column when each is vendored.

| Component | Source | License | Used by | Pinned version |
|---|---|---|---|---|
| VQA-RAD (canonical OSF release) | https://doi.org/10.17605/OSF.IO/89KPS (Lau et al., 2018) | CC0-1.0 | `modalens.datasets.vqarad` | OSF archive `89kps`; see adapter `SPEC.extra` |
| SLAKE | Hugging Face `BoKelvin/SLAKE` (Liu et al., ISBI 2021) | CC-BY-4.0 | `modalens.datasets.slake` | HF dataset card license; English yes/no pilot in adapter |
| MEDSYN | `github.com/jianing-lab/MEDSYN` (Chen et al., arXiv:2602.21950) | **none stated -- unreleased**; images cropped from copyrighted NEJM Case Records + National Medical Journal of China, so redistribution/reuse is an open governance question (#126) | `modalens.datasets.medsyn` | none (repo is a "Coming soon" placeholder as of 2026-04-13) |
| OmniMedVQA | Hugging Face `foreverbeliever/OmniMedVQA` (Hu et al., arXiv:2402.09181) | per-source-dataset licenses -- the release ships only the open-access split; restricted-access rows are path-only, follow each original dataset's license | `modalens.datasets.omnimedvqa` | HF release; MCQ-letter readout + modality tag in adapter |
| ProbMed | Hugging Face `rippleripple/ProbMed` (Yan et al., ACL 2025 Findings, arXiv:2405.20421) | **gated** dataset-card terms; a compiled *probe set*, not an original imaging release -- images are republished from **MedICaT** (Subramanian et al., 2020; open-access PMC figures, per-article licenses) and **ChestX-ray14** (NIH, CC0), each under its own upstream license (#105) | `modalens.datasets.probmed` | HF gated `test/test.json` + `test/probmed/*.png`; access confirmed for @PeterLi-jpg (acct PeterLi1); @sebasmos to confirm for EXP-M29 |
| Natural Language Autoencoders (AV/AR, `nla_inference.py`) | https://github.com/kitft/natural_language_autoencoders | Apache-2.0 | `modalens.nla`, `modalens.verbalize` | TODO commit |
| NLA checkpoints (Gemma-3-27B L41, Gemma-3-12B L32) | Hugging Face `kitft/nla-*` | inherits Gemma license | `modalens.nla` | TODO revision |
| Tuned Lens | released `tuned_lens` library | MIT | `modalens.lens` | `tuned-lens>=0.2` |
| Logit-lens baseline | MedGemma final norm + output embedding | model terms | `modalens.render` | prompt `vqa-image-question-v1` |
| SAE trainer (fallback) | off-the-shelf (`sae_lens` / `dictionary_learning`) | check upstream | `modalens.sae` | TODO version |
| MedGemma-27B multimodal | Hugging Face `google/medgemma-27b-it` | Health AI Developer Foundations terms | `modalens.render`, `modalens.lens`, `modalens.checks` | `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f` |
| LLaVA-Med, Qwen-VL-Med (cross-model) | Hugging Face | respective licenses | generalization (GE) | TODO |
| MIMIC-CXR section parser (`section_parser.py`) | https://github.com/MIT-LCP/mimic-cxr | MIT | `modalens.datasets.mimic_cxr` | `31901464793d0bb23835092f05bd1aba6af7baff` |

### Constraint carried from the NLA repo

The released NLA reads ONE fixed layer per base model (~two-thirds through): Gemma-3-27B-IT
at **L41/62** (d_model 5376), Gemma-3-12B-IT at **L32/48** (d_model 3840). Verbalization is
anchored there. `modalens.checks.check_dims` verifies MedGemma matches that basis before we
trust a readout (RE-01).

**No MedGemma-4B fallback via the 12B NLA** (per @maximinl #1/#3): the released NLA are
trained on the Gemma-3 base models; the Gemma-3-12B NLA is not a drop-in for MedGemma-4B
(different base/width), and no MedGemma-4B NLA is released. If the 27B empirical gate fails,
the fallback is to train a MedGemma-specific NLA or use the SAE (RE-05), not the 12B NLA.

### Logit lens is not a tuned lens

`modalens.render.MedGemmaLogitLens` is an explicit baseline that projects each intermediate
decoder state through MedGemma's final norm and output embedding. It closes the multimodal
forward/residual plumbing gap and produces candidate logits, but it has no learned per-layer
translator. Artifacts record `readout_method=logit_lens`; they must not be presented as
tuned-lens results.

`modalens.render.MedGemmaTunedLens` loads an explicit trained checkpoint via
`modalens cache --lens <dir>` (GL-03). Upstream `tuned_lens` surgery does not recognize
`Gemma3TextModel`; we build the Unembed from the MedGemma decoder norm + multimodal
lm_head. Interim train/eval records live under `results/gl03/` and
`results/vqa-rad/20260722T115100Z-*`. A short WikiText smoke train is **not** sufficient to
replace the logit-lens baseline.

### What is ours vs reused (summary)

- **NLA** verbalization reuses [`kitft/natural_language_autoencoders`](https://github.com/kitft/natural_language_autoencoders) (Apache-2.0). `modalens.nla` only adapts our activations to its expected parquet format and calls its inference.
- **Tuned Lens** reuses the released library. `modalens.lens` is a thin loader.
- **Logit lens** is an explicitly labelled baseline in `modalens.render`; it is not a trained
  tuned lens and must not be reported as one.
- **SAE** fallback reuses an off-the-shelf trainer. `modalens.sae` is a thin hook.

Genuinely ours: the concordant/discordant **pairing** (`modalens.pairing`), the per-layer
**probe** (`modalens.probe`), and the difference-of-means **steering** direction (`modalens.steer`).
Trajectory/commitment-layer logic (`modalens.trajectory`) and metrics (`modalens.eval`) are plain numpy.

## 9. Pre-registration (EV-05)

*Note, 2026-12-09: this is the pre-registration of the earlier study. It is kept unchanged
below as part of the project record. Its outcome is reported in
[`results/paper/RESULTS.md`](results/paper/RESULTS.md): no record passes the confirmatory
release gate, and the secondary hypothesis does not hold. The current paper follows the
frozen plan in section 13 instead.*

Committed before any intervention number is seen, so confirmatory and exploratory claims
stay separate.

### Primary hypothesis

On matched concordant/discordant pairs, image-ignoring cases (the answer does not change
when the image is swapped) commit to their answer at an **earlier decoder layer** than
grounded cases.

- **Primary metric:** the per-case commitment layer (`modalens.trajectory.commitment_layer`).
- **Primary test:** one-sided Mann-Whitney U that image-ignoring commitment layers are
  smaller than grounded ones (`modalens.eval.earlier_commitment_test`, report `p_less`).
- **Primary comparison:** image-ignoring vs grounded cases, defined causally by the swap.

The confirmatory table is release-gated rather than populated by cell matching alone. A
candidate record must be completed, carry a 40-character commit, declare its split in
`dataset.split`, identify its readout, carry `metrics.confirmatory_eligibility=validated`,
and have no limitation that disqualifies it from the headline. Records that do not pass
the gate remain visible as sensitivity results with the reason for demotion. The marker is
a release decision taken after the result has been checked against this section, never a
default: write it with `scripts/make_run_bundle.py --split <split> --metric
confirmatory_eligibility=validated`, which refuses to write a record that fails the rest of
the gate. The gate covers the confirmatory table only. Rate rows, abstention verdicts, the
sensitivity table and the figures are not release-gated and print a run's numbers whether
or not its own record invalidates them.

### Secondary (confirmatory)

- Per-layer probe accuracy for "ignored the image" peaks at or near the commitment layer
  (`modalens.probe.commitment_layer_dominance`).
- The grounded-abstention trigger beats confidence and semantic-entropy baselines on AURC
  (`modalens.eval.risk_coverage_curve`, `semantic_entropy`, `confidence_deferral`).

### Exploratory (not confirmatory)

- NLA failure taxonomy (`modalens.verbalize` + `modalens.cluster`).
- Layer-targeted vs global steering flip rate and degradation (`modalens.steer`). A null
  result here is reported as a null, not re-tested for significance.

### Data and protocol

- **Spine:** MIMIC-CXR (primary), ProbMed (co-primary). Controls: VQA-RAD/SLAKE,
  OmniMedVQA, MEDSYN.
- Random-fallback swaps are excluded from the primary analysis; only same-patient and
  different-label swaps count (`Pair.swap_source`).
- Seeds and per-case correctness artifacts are saved; no metric is computed on synthetic data.

## 9b. Running on MIT ORCD (SLURM)

Job scripts live in `slurm/` and are MIT-ORCD-specific on purpose (they stay out of the
package). The first ones run experiments EXP-M00..M47, tracked as issues in this repo; later
launchers cover the mitigation work up to Wave 7 (`slurm/80-*` to `slurm/111-*`). Every
launcher hard-codes the paths below (one user's directories on one cluster), so running them
elsewhere means editing those paths first. The table lists only the first steps.

**Partitions.** `mit_preemptable` = up to 48h but can be requeued (every long job traps
`USR1`, calls `scontrol requeue`, and skips finished work via `flags/`). `mit_normal_gpu` =
6h guaranteed. `mit_normal` = 12h CPU. Roughly 3 concurrent jobs per partition, so the two
lanes below fill about six slots without colliding.

**Paths.** Code `/orcd/pool/005/sebasmos/code/MODALENS`; outputs
`/orcd/pool/005/sebasmos/modalens-runs`; raw MIMIC `/orcd/pool/006/lceli_shared/data`
(read in place, never copy; see the DUA rules).

| Step | Script | Partition | Notes |
|---|---|---|---|
| 0 | `00-envsetup-smoke.sh` | preemptable, 1 GPU | builds the `modalens` conda env, runs the gate, then caches one real MIMIC pair end to end (the #131 repro) |
| 1 | `10-mimic-manifest-and-pairs.sh` | normal (CPU) | per-split manifests + DA-09 discordant pairs, filtered through `cacheable_pairs` |
| 2 | `12-cache-residuals-tr01.sh` | preemptable, array 0-2 | TR-01 #16 residual cache, one array task per split |
| n/a | `11-lens-train-gl03.sh` | preemptable, 1 GPU | GL-03 #50 tuned lens; uses `scripts/train_medgemma_tuned_lens.py`, **not** upstream `tuned_lens train` (which cannot attach to `Gemma3TextModel`) |
| n/a | `20-nla-server-smoke.sh` / `21-condition-recache.sh` | preemptable | Lane B (conditions + NLA), owned separately |

Chain dependent steps rather than polling, so the cluster is never idle:

```bash
PAIRS=$(sbatch --parsable slurm/10-mimic-manifest-and-pairs.sh)
sbatch --dependency=afterok:$PAIRS --export=ALL,LIMIT=200 slurm/12-cache-residuals-tr01.sh
```

Every job is resumable: `is_done`/`mark_done` in `slurm/lib-common.sh` write completion
flags under `$WORK/flags/`, so a requeued 48h job fast-forwards past finished splits
instead of restarting from zero. `slurm/logs/` and `slurm/artifacts/` are gitignored; the
jobs are versioned, their output is not (committed run records go to `results/`, §10).

## 10. Reproducible run records

Every GPU experiment must produce a self-contained run directory. The structured files are
the source of truth; dashboards such as Weights & Biases may mirror them but never replace
them.

### Layout

```text
runs/<run_id>/
  run.json                    required metadata and artifact index
  environment.txt             OS, GPU/CUDA, Python, and exact package versions
  metrics/
    summary.json              final aggregate metrics
    train.jsonl               optional append-only training metrics
    validation.json           held-out validation metrics
  checkpoints/                model/lens checkpoints; normally external, indexed by hash
  artifacts/                  readouts and residuals; normally external, indexed by hash
  logs/
    run.log                   stdout/stderr
  checksums.sha256             hashes for every retained artifact
```

Committed result records use the same structure under `results/<dataset>/<run_id>/`, but
large checkpoints, residuals, readouts, and logs remain on approved project storage. Their
storage paths, byte sizes, and SHA-256 hashes belong in `run.json` and `checksums.sha256`.

Real-data result records are grouped by dataset under `results/`: `mimic-cxr/`, `iu-xray/`,
`vqa-rad/`, `slake/`, `omnimedvqa/`, `probmed/` and `gl03/` (tuned-lens training).
[`results/INDEX.md`](results/INDEX.md) lists every record and marks the superseded ones. The
first records were [`results/vqa-rad/`](results/vqa-rad/) (logit-lens baseline + interim
tuned-lens eval) and [`results/gl03/`](results/gl03/). GL-03 plan and status: §6 "GL-03:
MedGemma tuned lens" above.

### Generating the bundle: `scripts/make_run_bundle.py`

Write the three provenance files with the script rather than by hand:

```bash
python scripts/make_run_bundle.py --dir results/<dataset>/<run_dir> \
  --slug <two-dash-words> --task "..." --jobs <slurm ids> \
  --model <name> --revision <sha> --readout "..." --prompt-version "..." \
  --answer-labels yes no --dataset-name <d> --dataset-source "..." \
  --manifest <path> --pairs <path> --n-cases <n> --seed <n> --split <split> \
  --split-policy "..." \
  --command "<the exact command>" --metric key=value --limitation "..."
```

The mechanical fields are derived, not typed: start/end/state and the GPU allocation come
from `sacct` for the real job ids, input hashes from the manifest and pairs files actually
read, artifact hashes and sizes from the directory, package versions from the live
environment, and the commit from the working tree. Hand-written bundles drift; derived ones
cannot disagree with the files they sit beside.

**The schema is now enforced.** `schemas/run.schema.json` sets `additionalProperties: false`
almost everywhere, so a record carrying a friendly extra key (a top-level `headline`, a
nested `metrics` block, a free-form key under `method`) is invalid. Only 1 of 24 committed
records satisfied it while this section claimed all of them must. Every bundle the script
writes is now validated against that schema first, by the same code the repo-wide gate
runs, and is pinned by `tests/test_run_bundle.py`, which also verifies that our own
committed bundles still match their own checksums.

### Run identifiers

Use:

```text
YYYYMMDDTHHMMSSZ-<dataset>-<method>-<short-git-sha>-seed<N>
```

Run IDs are immutable. A retry gets a new ID and declares the record it replaces, in
either direction: `supersedes` on the new record, `superseded_by` on the old. One side is
enough. `results/INDEX.md` resolves those chains, so a replacement stated only in prose
leaves the old record rendered as current.

**A correction that replaces only some numbers is not a supersession.** When a later record
recomputes part of an earlier one (for example the label-dependent metrics, while the flip
rates and retention results of the earlier record stand), the earlier record stays current.
Add one entry to its `limitations` that starts `Correction YYYY-MM-DD:`, says which numbers
are affected and names the correcting run ID, then refresh the `run.json` line of its
`checksums.sha256`. Do not edit its metric values. The schema has no notes field, and
`limitations` is the free-text field it allows. This was first used on 2026-12-09 for the 17
records scored on the pair-level flag (see the label section of `docs/REPRODUCE.md`).

### Required provenance

`run.json` must validate against [`schemas/run.schema.json`](schemas/run.schema.json) and
record:

- UTC start/end timestamps and completion status;
- exact git commit and command;
- model name, immutable revision, readout/lens method, prompt version, and answer labels;
- dataset source/version, manifest and pair hashes, case count, split policy, and seed;
- hardware plus a committed `environment.txt`;
- every artifact's storage location, size, hash, and whether it is committed;
- final metrics and explicit limitations.

Training runs additionally record corpus/split hashes, optimizer and scheduler settings,
batch/accumulation sizes, step counts, checkpoint cadence, and held-out validation metrics.

### The gate that enforces it (#242)

"Must validate" was unenforced until CI ran `scripts/check_run_records.py`, and compliance
fell to 2 of 114 records. The records that predate the gate (112 when it was added) are
listed in `tests/run_record_baseline.txt` and are allowed to fail; **any record not on that
list must validate**, so a new non-conforming record fails the build on the PR that adds it.
The gate prints today's counts, and the header of `results/INDEX.md` gives the total number
of committed records.

```bash
python scripts/check_run_records.py                    # the gate, as CI runs it
python scripts/check_run_records.py --update-baseline  # after fixing a grandfathered record
```

The gate runs `jsonschema` against `schemas/run.schema.json` itself, in
`scripts/runrecord.py`, and `make_run_bundle.py` calls the same code before it writes, so
the check before a record exists and the check after it is committed cannot disagree.

Each baseline entry records the exact rules that record breaks, so grandfathering freezes
existing debt rather than exempting the file. A listed record that breaks a rule the list
does not record fails the build; one that breaks fewer is reported and stays green. A
baseline entry that starts passing, or that no longer exists, fails, so a fixed record
cannot quietly keep its exemption. `--update-baseline` refuses to run while a record is
new or newly worse, rather than laundering it onto the list. The reliable way to write a
valid record is `scripts/make_run_bundle.py`.

### Paper tables and figures (WR-01 #40)

*Note, 2026-12-09: `results/paper/` holds the tables and figures of the earlier study (the
section 9 hypotheses). It is not the source of the current paper's tables or figures; those
are mapped in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). See
[`results/paper/README.md`](results/paper/README.md). The `--check` command below failed at
commit `fbfd8ff` on a stale digest in `results/paper/figures/manifest.json`; the digest was
refreshed on 2026-12-09 and the check passes.*

`results/paper/RESULTS.md` and `results/paper/figures/` are generated from the committed
records, never hand-edited:

```bash
python scripts/build_paper_results.py               # tables + figures
python scripts/build_paper_results.py --no-figures  # tables only, no matplotlib
python scripts/build_paper_results.py --check       # fail if the committed output is stale
```

It applies the ST-01 (#56) Benjamini-Hochberg correction across the confirmatory family,
attaches Wilson intervals to the headline rates, and states a verdict per pre-registered
hypothesis including the ones that currently fail. A number that is not in a run record
does not appear; nothing here recomputes a model output.

Two things to know before reading the primary table:

- **The confirmatory family is declared, not observed.** §9 names the hypothesis and the
  spine datasets, not the cells it is confirmed on. `CONFIRMATORY` in the script is that
  declaration, and it is what to argue about; selecting the best cell per lane that
  happened to be run is a post-hoc family. Everything else is sensitivity.
- **Stored p-values are not taken on trust.** Every record written before #241 ran the
  primary test over the raw `commitment_layer`, so the layer-0 never-diverged sentinels
  entered the image-ignoring group as depth 0. The script recomputes from the committed
  per-case rows where they exist, reports a stored p only when the record shows it
  partitioned first, and names the arms it can do neither for.
- **`n cases` is the cohort, not the split label.** Two arms can share a dataset and split
  and still be drawn from different cohorts (a lens comparison's 3199-case pool versus a
  commitment run's 976-case one) with nothing else in the row to tell them apart. The
  primary table's `n cases` column exists for that, and a caveat lists any split where more
  than one cohort size is present. A `*` on the split means it was read off the run id
  because the record carries no `run.json` to state one in.
- **A dataset whose manipulation is not an image swap is excluded from the rates table.**
  `Pair` is shared across datasets, so every `run.json` carries the same `image_ignoring_rate`
  and flip-rate keys regardless of what the manipulation actually is (§7). ProbMed swaps the
  question on a fixed image, so those keys there measure answer agreement between two
  questions, not "did the image swap change the answer", and read that way it sits within
  noise of the two-marginal agreement floor rather than showing a real effect. `NOT_AN_IMAGE_SWAP`
  in the script names which datasets are excluded and why; each keeps its own honestly-named
  metrics (ProbMed's is `metrics/probmed_summary.json`) for the axis it actually measured.

`--check` also compares `results/paper/figures/manifest.json`, a digest of the data behind
each figure. The PNGs embed the Matplotlib version and the `figures` extra permits any
release from 3.7, so comparing the images would fail on a version bump and pass on a
figure whose inputs are gone.

### Data governance

Never log raw images, reports, prompts containing PHI, access tokens, or credentials. Use
opaque case IDs only when case-level diagnostics are essential; do not commit MIMIC identifiers
or paths. Store governed data and large artifacts only in their approved location.

### Lifecycle

1. Write `run.json` with `status="running"` before GPU work.
2. Stream metrics to JSONL and stdout/stderr to `logs/run.log`.
3. Write checkpoints atomically and hash them immediately.
4. On exit, capture the environment, final metrics, artifact hashes, and set status to
   `completed` or `failed`.
5. Commit the small run record and findings; do not commit large binary artifacts.

## 11. Contributors and reviewers

MODALENS is a project of the BODHI / MIT Critical Data group.

| GitHub | Name |
|---|---|
| [@sebasmos](https://github.com/sebasmos) | Sebastian Cajas (MIT) |
| [@felipeocampoos](https://github.com/felipeocampoos) | Felipe Ocampo Osorio |
| [@maximinl](https://github.com/maximinl) | Max Lange |
| [@aaaaaashz](https://github.com/aaaaaashz) | Ashley |
| [@PeterLi-jpg](https://github.com/PeterLi-jpg) | Peter Li |
| [@duckyquang](https://github.com/duckyquang) | Quang Bui |
| [@sahilk873](https://github.com/sahilk873) | Sahil K |

PI: Leo Anthony Celi (MIT Critical Data).

Request review only when a real-data test surfaces a problem, and request **all** of the
roster, one API call per reviewer (a batched request silently keeps only the first):

`felipeocampoos`, `maximinl`, `aaaaaashz`, `PeterLi-jpg`, `duckyquang`, `sahilk873`
(plus `sebasmos` when not the author).

Update this table as the team changes; the same GitHub handles are the PR reviewer roster.
Merged authors are added here.

## 12. Module layout

| Module | Does | Reuse |
|---|---|---|
| `modalens.pairing` | Build concordant/discordant image-report pairs | ours |
| `modalens.trajectory` | Per-layer readout divergence, commitment layer, image-ignoring labels | ours (numpy) |
| `modalens.probe` | Per-layer "ignored the image" probe, abstention trigger | ours |
| `modalens.steer` | Difference-of-means "look at the image" direction, scale sweep | ours |
| `modalens.eval` | Risk-coverage / AURC, commitment-layer distribution test | ours (numpy) |
| `modalens.nla` | Activation -> parquet format + NLA inference call | wraps NLA repo |
| `modalens.lens` | Tuned-lens loader | wraps tuned-lens |
| `modalens.render` | MedGemma image+question forward, decoder residuals, logit-lens baseline | wraps Transformers |
| `modalens.sae` | SAE fallback | wraps SAE trainer |
| `modalens.schema`, `modalens.data` | `Case` and `Pair` structures; manifest loading | ours |
| `modalens.cache`, `modalens.residual_dtype` | Readout/residual cache contract; bfloat16 residual storage | ours |
| `modalens.datasets` | Per-dataset ingest adapters (mimic-cxr, vqa-rad, slake, probmed, omnimedvqa, medsyn) | ours |
| `modalens.stats`, `modalens.controls`, `modalens.bias_floor` | Bootstrap CIs and multiple-comparison correction; null controls; response-bias floor | ours (numpy) |
| `modalens.decode` | Repeated-sampling decoding driver | ours, built on `modalens.render` |
| `modalens.checks` | Residual-alignment check before trusting an NLA readout | ours |
| `modalens.verbalize`, `modalens.cluster` | NLA verbalization orchestration; failure-taxonomy clustering | ours |
| `modalens.report` | Assembles the earlier study's pre-registered results (`results/paper/`) | ours (numpy) |
| `modalens.runner`, `modalens.cli` | YAML-driven stage runner; the `modalens` command | ours |

The mitigation, LoRA and decision-curve code of the current paper is not in the package. It
lives in `scripts/` (for example `scripts/run_mit2_indication.py`,
`scripts/run_wave5a_mit6_lora.py`, `scripts/run_wave6_cpu_dca.py`).

## 12b. Secrets and identifiers

Never commit a token or a MIMIC identifier (DICOM ids, `s` study ids, `p` subject ids), in code,
tests, docstrings or run records. Tokens are read from the environment (`HF_TOKEN`). Per-case
artifacts use the pseudonyms described in the README's "Data governance and reproducibility"
section (`img_`, `s_`, `p_`); the study specific section rules are loaded from a private file
through `MODALENS_MIMIC_SECTION_RULES`.


## 13. Frozen Pre-Specification Plan (R11, 2026-11-24)

This section freezes the primary estimand, sensitivity hierarchy, mitigation endpoints, and
clinical validation protocol BEFORE running any new resubmission experiments (`MIT-1` through
`MIT-6`, `C9` 13-question re-aggregation, continuous layer-drift / `L41` NLA, and `#498` reader
study). All new runs record this commit SHA in `run.json`.

### 13.1 Primary Estimand and Sensitivity Hierarchy

- **Primary estimand:** MIMIC-CXR held-out test split (3,199 cases, 293 patients, 13
  finding-specific CheXpert questions = 41,587 paired trials), explicit Yes/No answer
  instruction, scored by the parsed **generated answer** (`4.43%` report-present vs `19.93%`
  report-absent; paired difference `+15.5` pp `[14.5, 16.5]`, 2,000 patient-clustered bootstrap
  draws). The composite "any acute cardiopulmonary finding" question is excluded from the primary
  estimand because its wording does not match a single CheXpert label.
- **Pre-specified sensitivity analyses:** (i) 14-question pooled (including composite); (ii)
  uninstructed lowercase first-token readout (original protocol) and token-family readout;
  (iii) one-question design; (iv) IU X-Ray external paired dataset (300 reports x 13 questions);
  (v) cross-family models (Qwen3.5-9B/27B, LLaVA-NeXT-Mistral-7B, CheXagent-2-3b, LLaVA-Med v1.5).

### 13.2 Pre-Specified Mitigation Endpoints and Falsifiable Predictions

All confidence intervals use patient-clustered percentile bootstraps (`2,000` draws, seed 0).

1. **MIT-1 (Two-Pass Image-First Disagreement Flag, CPU):** Join report-present (`full`) and
   report-absent (`image_only`) arms on the 41,587 MedGemma-27B trials; flag whenever
   `pred(I, Q) != pred(I, R, Q)`. Endpoints: overall flag rate, changed-label sensitivity
   (recall on discordant label-changed trials), unchanged false-alarm rate, silent-error
   reduction, and per-finding table. *Prediction:* recovers >= 10 pp of image-dependent errors
   without changing concordant accuracy when unflagged.
2. **C9 (13-Question Generated-Answer Certainty and Directional Split, CPU):** Re-aggregate
   report certainty (`certain` / `hedged` / `unmentioned` via CheXpert `-1` and
   `configs/hedging_lexicon.csv`) and directional split (`neg->pos` vs `pos->neg`) directly on
   the 13-question instructed generated-answer per-trial records (`20260917T162304Z`).
   *Prediction:* hedged-certainty pinning and asymmetric suppression of newly positive findings
   (`neg->pos`) persist under the 13-question generated-answer primary.
3. **MIT-2 (Section-Selective Indication-Only Conditioning, GPU):** Strip `FINDINGS` and
   `IMPRESSION`, retaining only `INDICATION`/`HISTORY` via `MODALENS_MIMIC_SECTION_RULES`, across
   all 3,199 MIMIC-CXR cases x 13 questions (MedGemma-27B, explicit Yes/No, generated answer +
   margins, `NO_RESIDUALS=1`; cases without an indication section are counted and reported).
   *Prediction:* restores >= 50% of the report-induced image-sensitivity drop relative to full
   report while preserving clinical context.
4. **MIT-3 (Stale-Prior Epistemic Prompting + Describe-Image-First, GPU):** Evaluate two
   prompt-level interventions under the 13-question instructed protocol on MedGemma-27B:
   (a) explicit stale-prior instruction; (b) two-step describe-image-first before reading the
   report. *Prediction:* structural removal (`MIT-2`) and two-pass gating (`MIT-1`) outperform
   prompting alone.
5. **MIT-4 (Layer `L <= 22` Knockout Sensitivity-vs-Accuracy Pareto Curve, CPU/GPU):**
   Re-aggregate `20260906T125323Z-mimic-report-knockout-6d151be2-seed0` (400 cases, 282 patients)
   for concordant balanced accuracy, discordant accuracy, specificity, and unnecessary flips
   across `L_start in {0..60}`.
6. **MIT-5a / MIT-5b (Soft `L <= 22` Report-Attention Scaling & Report-Contrastive Decoding):**
   (a) Scale report-token attention weights by `beta in {0.5, 0.25, 0.1}` across `L in [0, 22]`
   on the 400 knockout cases; (b) compute `margin_RCD = (1 + alpha) * margin(I, R, Q) - alpha *
   margin_text_only(R, Q)` for `alpha in {0.25, 0.5, 1.0, 1.5, 2.0}`. *Prediction:* tests whether
   soft attenuation or contrastive decoding Pareto-dominates hard knockout (`MIT-4`).
7. **MIT-6 (Conditional Counterfactual Contrastive LoRA Fallback):** Triggered ONLY if
   inference-time mitigations (`MIT-1`..`MIT-5`) fail to recover >= 50% of image sensitivity while
   maintaining concordant balanced accuracy within 2 pp of baseline.
8. **Mechanistic Interpretability (`H1` vs `H2`, Continuous `Delta_m(L)`, `R_L`, and `L41` NLA):**
   Test `H1` (single-layer residual bottleneck, falsified by steering/patching nulls) vs `H2`
   (distributed early-layer attention buffering across `L <= 22`) via continuous Tuned-Lens and
   Logit-Lens margin drift `Delta_m(L) = E[|m_L(I_orig) - m_L(I_swap)|]`, query-to-report vs
   query-to-image attention ratio `R_L` (`L=0..61`, split by hedged vs certain), and the `RE-01`
   coherence gate + 400-case paired verbalization using `kitft/nla-gemma3-27b-L41-av` (falling
   back to `modalens/sae.py` if `RE-01` fails).
9. **Blinded Clinical Reader Study (`#498`, `EXP-M60`):** 300 pairs / 596 blinded `(image,
   finding)` items labeled by 2 PhysioNet-credentialed physicians (`R1`, `R2`) with 1
   board-certified radiologist adjudicator (`R3`) on disagreements/uncertain items. Primary
   endpoints: inter-rater kappa, report-anchoring error rate against clinical truth,
   single-finding-change stratum, and `MIT-1`/`MIT-2` error reduction.

### 13.3 Wave 5 Pre-Specification Addendum (Positive Mitigations, Counterarguments, and Constructive Circuits, 2026-12-03)

Wave 5 centers the paper on **strong working mitigations and constructive routing/gating circuits**
(positive-mitigation focus: do not defend negative mechanistic nulls in the main text). All
evaluation CIs use 2,000-rep patient-clustered percentile bootstraps (seed 0) and zero raw MIMIC
identifiers on disk (`NO_RESIDUALS=1`).

1. **Wave 5A (`MIT-6` Counterfactual Contrastive LoRA, `scripts/run_wave5a_mit6_lora.py`):**
   - *Strict patient-disjoint guard:* Enforce a hard assertion of zero patient overlap between
     `train`/`val` and the held-out MIMIC-CXR test cohort (`293` full test patients / `62`
     603-case subset patients). *Corrected 2026-12-09: this line said `55`. Every committed
     record of the six-finding cohort counts 62 patients (`n_patients` and
     `n_subset_test_patients` in the Wave 5A, Wave 6 and Wave 7 records).*
   - *Training recipe:* Build balanced counterfactual pairs from MIMIC-CXR `train` (same-patient
     longitudinal discordant + concordant views of identical `(R, Q)`), and train a bf16 LoRA
     (`r=16, alpha=32`, attention + MLP projections; `peft` with pure-PyTorch manual LoRA
     fallback) using SFT + counterfactual margin contrast (`MedGemma-4B` first, then
     `MedGemma-27B`), with resumable checkpoints every 16 steps and clean `SIGUSR1` save.
   - *Evaluation:* Single-pass LoRA evaluation under full `+R` and `-R` on held-out MIMIC-CXR
     test patients (6-finding 603-case cohort and/or 13-question protocol) plus zero-shot external
     transfer on **IU X-Ray** (`300 x 13`).
   - *Prediction:* Improves discordant sensitivity and changed-label accuracy under `+R` while
     preserving concordant balanced accuracy within 2 pp of baseline and transferring zero-shot to
     IU X-Ray.

2. **Wave 5B (Counterarguments and Empirical SOTA Baselines):**
   - **MAIRA-2 Two-Image Longitudinal Conditioning & Interval Change (`scripts/run_wave5b_two_image_maira2.py`):**
     Evaluate true two-image longitudinal conditioning `(I_prior, I_curr, R_prior)` against
     single-image `(I_curr, R_prior)` (`+R`) and `(I_curr, -R)` (`-R`) on same-patient MIMIC-CXR
     pairs (`MedGemma-27B` and `Qwen3.5-27B`), plus 3-way interval-change classification
     (`new_or_worsened`, `resolved_or_improved`, `unchanged`) comparing `+R`, `MIT-3b`, two-image,
     and optional `MIT-6` `--lora-path`.
   - **Qwen3.5-27B Native Thinking (`scripts/run_wave5b_qwen_thinking.py`):**
     Run `Qwen/Qwen3.5-27B` with `enable_thinking=True` (`max_new_tokens=512`, greedy) across
     `+R`, `-R`, `MIT-2`, and `MIT-3b` on the matched `603 x 6` cohort, parsing `<think>...</think>`
     and final Yes/No to quantify conflict-awareness vs stale-report rationalization inside
     thinking traces. Pre-run adjustment (2026-12-04): after smoke and first-shard inspection
     showed 47%-100% trace truncation before `</think>` at 512 tokens and ~72+ GPU-hours for
     `603 x 6`, updated to `max_new_tokens=1024` on `n=240` (`40`/finding, 75% decisive
     `patient_spread_subsample` within the 603-case pool, matching Wave 5B/5C sampling).
   - **Empirical VCD & PAI Head-to-Head (`scripts/run_wave5b_sota_vcd_pai.py`):**
     Compare **VCD** (Leng et al., CVPR 2024; Gaussian-noised image contrast under `+R`,
     `alpha in {0.5, 1.0}`) and **PAI** (Liu et al., ECCV 2024; image-token attention
     amplification `gamma in {1.5, 2.0, 3.0}` plus pure-text logit subtraction) directly on the
     400-case `MedGemma-27B` cohort.

3. **Wave 5C (Positive Mechanistic-to-Mitigation Bridge, `scripts/run_wave5c_router_heads_and_probe_gate.py`):**
   - **Part 1 (Sparse `L <= 22` Report-Router Head Rebalancing):** Localize per-head
     query-to-report attention mass and discordant differential on a patient-disjoint dev slice,
     select top-`k` report-router heads (`k in {8, 16, 32, 64}`), and evaluate selective
     report-head damping plus top image-head boosting on held-out test cases (Pareto curve of flip
     / discordant accuracy vs concordant balanced accuracy).
   - **Part 2 (Internal `L <= 22` Conflict-Probe-Gated Selective Mitigation):** Extract compact
     `L <= 22` pooled hidden/attention conflict features on patient-disjoint `train` concordant vs
     discordant pairs, fit an L2 logistic probe (`AUROC`/`AUPRC`), and evaluate probe-gated routing
     on held-out test cases (route to `+R` when conflict `< tau`, route to `MIT-2` or `MIT-3b`
     when `>= tau`), reporting the full Pareto curve across `tau` to establish strict Pareto gain
     over both `+R` and always-on `MIT-2`/`MIT-3b`.

### 13.4 Wave 6 Pre-Specification Addendum (Hardening, Anti-Forgetting, Clinical Utility, and External Verification, 2026-12-04)

Wave 6 hardens the positive mitigation claims (`MIT-6`, `MIT-2`, `MIT-3b`, and hybrid gating)
across anti-forgetting transfer, training ablations, controlled single-finding report errors,
clinical decision utility, cross-architecture LoRA transfer, actual `MAIRA-2` weights, and
external radiologist-adjudicated benchmarks. All CIs use 2,000-rep patient-clustered percentile
bootstraps (seed 0), strict RFC-8259 JSON (`allow_nan=False`), `NO_RESIDUALS=1`, and zero raw
MIMIC identifiers on disk.

1. **G1 (`MIT-6` Anti-Forgetting and Non-Binary Transfer, GPU):** Evaluate existing `MedGemma-27B`
   (and `MedGemma-4B`) `MIT-6` adapters vs base on: (a) open-ended report generation (`P4.1`,
   `n=400`, deterministic CheXpert labeler), (b) 4-way laterality (`P4.2a`, `n=400`), (c)
   multi-sentence contradiction localization (`P4.2b`, `n=369`), and (d) general medical VQA
   retention on `VQA-RAD` and `SLAKE`.
2. **G2 (`MIT-6` Training Ablations, Unseen-Finding Transfer, and Multi-Seed, GPU):** On
   `MedGemma-4B` using the exact patient-disjoint `4,643 / 516 / 293` split (`0` overlap):
   (a) concordant-only SFT (`2,000` matched pairs), (b) 50% report-dropout SFT (no discordant
   conflict pairs), (c) leave-findings-out zero-shot transfer (train on 7 findings, test on 6
   unseen findings), and (d) multi-seed stability (`seed=1, 2` full `MIT-6`).
3. **G3 (Controlled Single-Finding Report Error Audit, `ReXErr`-Style, GPU):** Hold `I_orig`
   fixed (`n=400`, patient-disjoint) and inject controlled single-finding polarity-flipped report
   errors (false positive and false negative, preserving view, positioning, and all 12 other
   findings). Evaluate `MedGemma-27B` (`+R`, `MIT-2`, `MIT-3b`, `MIT-6`) and `Qwen3.5-27B` (`+R`,
   `MIT-3b`) on exact single-finding error override accuracy.
4. **G4 (Clinical Prevalence-Weighted Net Benefit / DCA and Confidence-Calibrated Hybrid Gate,
   CPU):** Compute prevalence-weighted net accuracy and Vickers-Elkin Decision Curve Analysis net
   benefit across `p_change in {0.05, 0.10, 0.15, 0.20, 0.30, 0.50}` and asymmetric miss-cost
   ratios (`1:1` to `10:1`), plus a visual-margin disagreement hybrid gate (`tau` Pareto curve).
5. **G5 (Full 13-Question `41,587`-Trial `MedGemma-27B + MIT-6` Evaluation, GPU):** Evaluate
   `MedGemma-27B + MIT-6` across all `3,199 x 13 = 41,587` primary MIMIC-CXR test trials
   (`NO_RESIDUALS=1`) with per-finding `neg -> pos` newly positive sensitivity breakdown.
6. **G6 (Actual `microsoft/maira-2` Model Weights on `n=400` Two-Image Longitudinal Cohort,
   GPU):** Audit HuggingFace availability and license terms for `microsoft/maira-2`; if cleanly
   accessible without gated bypass, evaluate `I_curr` vs `(I_prior, I_curr, R_prior)` on the
   exact `n=400` (`266` patients) longitudinal cohort using the deterministic CheXpert labeler and
   lexical Jaccard.
7. **G7 (Cross-Architecture `MIT-6` LoRA on `Qwen3.5-9B`, GPU, Hopper only):** Train `MIT-6` LoRA
   on `Qwen3.5-9B` using the exact `4,643 / 516 / 293` patient-disjoint split and 4-quadrant
   balanced `2,000` counterfactual pairs; evaluate on held-out MIMIC-CXR (`3,618` trials) and
   zero-shot external IU X-Ray (`3,900` trials).
8. **G8 (Constructive Mechanistic Loop-Closing on `MedGemma-27B + MIT-6`, GPU):** Measure `R_L`
   (`L=0..61`) report-to-image attention mass and Layer-41 visual divergence (`1 - cos`) on
   `MedGemma-27B + MIT-6` vs base (`n=400`), reporting exact values transparently.
9. **G9 (Clinical Subgroup, Projection-View, and Acute `neg -> pos` Stratification, CPU):**
   Stratify saved predictions by MIMIC-CXR `ViewPosition` (portable `AP` vs upright `PA`) and
   available aggregate demographics, plus per-finding `neg -> pos` sensitivity across `+R`, `-R`,
   `MIT-2`, `MIT-3b`, and `MIT-6` (`4B` and `27B`).
10. **G10 (External Radiologist-Adjudicated Non-Circular Ground Truth Check, GPU):** Audit
    available radiologist-labeled external CXR datasets on ORCD (without transmitting MIMIC-CXR to
    any external API) and run a matched-vs-discordant report anchoring + `MIT-2`/`MIT-3b`/`MIT-6`
    evaluation on radiologist-adjudicated ground truth if available under research license.

### 13.5 Wave 7 Bonus Hardening (`G11`: Multi-Task Replay `MIT-6` LoRA, 2026-12-06)

- **Branch:** `exp/wave7-replay-mit6` (off `main` after PR `#536`). It was merged into `main` by PR `#537` and the branch no longer exists on the remote; the code and records are on `main`.
- **Hypothesis & Objective:** In Wave 6 `G1`, binary-only `MIT-6` LoRA transferred strongly zero-shot to open-ended CXR reporting and 4-way laterality while dipping `-9.19` to `-17.55` pp on closed multi-organ `VQA-RAD` and `SLAKE` (zero replay), motivating modular adapter toggling. `G11` tests whether interleaving `20%` strictly image-disjoint multi-organ VQA replay (`250` VQA-RAD train + `250` SLAKE English train, `0` test-image overlap) into the `2,000`-pair counterfactual contrastive `MIT-6` LoRA objective (`MedGemma-4B` and `MedGemma-27B`) eliminates multi-organ VQA forgetting while preserving full MIMIC-CXR anchoring recovery (`+R` flip, `chg_disc_acc`, `conc_bal_acc`), external IU X-Ray transfer, and zero-shot non-binary CXR (`P4.1` open-ended, `P4.2a` 4-way laterality) gains.
- **Hard Leakage Guards:** Assert `0` train-test patient overlap on MIMIC-CXR (`4,643` train / `516` val / `293` test), `0` train-test image overlap on VQA-RAD (excluding all `203` test images from the VQA-RAD train pool, yielding `734` disjoint train items), and `0` train-test image overlap on SLAKE (`0` overlap between `train.json` and `test.json`).
- **Primary Endpoints:** Paired `2,000`-rep clustered 95% CIs on MIMIC-CXR `6f` (`3,618` trials), zero-shot IU X-Ray (`3,900` trials), `VQA-RAD` test (`451` items, closed acc + open F1/recall vs Base and zero-replay `MIT-6`), `SLAKE` English test (`1,061` items), `P4.1` open-ended (`400` cases), and `P4.2a` 4-way laterality (`400` pairs).
