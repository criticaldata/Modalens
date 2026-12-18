#!/usr/bin/env python3
"""Generate the paper's supplementary tables and run inventory from the committed run records.

The main paper prints seven tables. The corpus holds more than a hundred current records,
so most of what has been measured is reported nowhere. This builds the supplement that
closes that gap: every current record is assigned to exactly one table, and the tables are
generated from `results/` rather than transcribed, so a number cannot drift between the
artifact that produced it and the paper that quotes it.

    python scripts/build_supplementary_tables.py --out supplementary_tables.tex
    python scripts/build_supplementary_tables.py --audit      # coverage, no LaTeX

`--out` also writes `supplementary_inventory.csv` beside the `.tex`: one row per current
record (run id, dataset, section, table, arm, n, headline metric), which is where the raw
run inventory lives. The `.tex` prints only the tables with an interpretable outcome; the
catch-all theme, whose records report no metric a table could compare, is inventoried in the
CSV and not printed.

The supplement itself is not committed here: no `.tex` belongs in this repository. This
script writes it, and the paper repository holds the output. That document must load
`adjustbox`, `booktabs`, `float` and `array`, which the emitted tables use.

The generated file is organised into five `\\section` blocks that continue the paper's
appendix letters (the paper inputs it after `\\appendix`), in the order a reviewer asked for
(cohort and labels; robustness of the main result; other datasets and models; exploratory
mechanistic analyses; runs that did not yield an interpretable result), and every theme is
assigned to exactly one of them in `THEME_SECTION`. Themes are the unit of classification;
what is printed is decided by `MERGED` (themes that share a dataset and a column set print as
one table with a column naming the manipulation) and `SENTENCES` (themes whose one or two rows
read better as a sentence in the section's paragraph, generated from the same record fields);
every other theme prints as its own table. At most `MAX_TABLES` tables are printed and each
has at least `MIN_TABLE_ROWS` rows, so the supplement stays a small number of large tables.
Every caption states the prompt,
the outcome and its denominator, what the brackets in its cells are (or that no interval was
computed) and the relation to the main experiment: the hand-written part of the caption
carries the outcome, denominator and relation, and `caption_tail` derives the prompt,
readout and interval method from each record's `method` block, metric keys and limitations
(`prompt_version`, `readout`, `n_boot`, Wilson or CI keys, a stated "bootstrap 95% CI") or,
for a record whose interval keys name no method, from `INTERVAL_METHODS`, which names the code
that produced them, so those sentences cannot drift from the records either. A caption never
says "method not stated" or "method not recorded": a printed interval whose method nothing
names stops the build. A table prints a rate as a percentage with two decimals and an
accuracy, kappa, divergence or area as a three-decimal fraction, signs a difference, and
prints an interval only where the record names one; prose keeps every number as a fraction.

Properties the test suite pins, because each one has a way of quietly breaking:

  * **Every current record is assigned to exactly one table.** Themes are matched in order
    and the last spec is a catch-all, so a record cannot fall out of the supplement by not
    matching anything. `--audit` reports the assignment and
    `test_every_current_record_is_reported` fails if a record is orphaned or claimed twice.
  * **Superseded records are excluded**, resolved through the same chain logic the index
    uses, imported rather than reimplemented. A known-bad run with no superseding record, and
    a run whose numbers the main text already reports, are listed in `NOT_PRINTED` with the
    reason; they print nowhere and stay in the inventory.
  * **A missing metric prints as `n/r`, never as a zero.** The corpus does not use one
    summary schema, and a builder that defaults to 0.0 would invent measurements.
  * **Nothing internal reaches the page.** No run id, commit prefix, issue number, job slug
    or workflow status appears in a Dataset or Arm cell, and no internal workflow vocabulary
    ("lane", "spine", "replacement bar", "committed record") reaches a caption, header or
    the preamble. Every arm is a readable phrase, taken from `ARM_LABELS` (keyed by the
    record directory) or derived from the task line.
  * **No mechanistic vocabulary the main text declines to support.** "Commitment",
    "decision layer" and "information lost" are replaced by descriptions of the projection
    (the settling layer is the first layer from which the lens-projected answer no longer
    changes), and the preamble says so once.
  * **A column that is mostly `n/r` is not what the table measures, so it is dropped.** Rows
    with no reported metric go, then any column more than half `n/r`, then rows emptied by
    that, until stable; a table left with fewer than two informative columns goes as well.
    A row of one theme whose every reported cell restates another row of the same theme (a
    headline re-stated, an audit of the same pool) goes too. Every drop is counted and
    summarised on stderr, so nothing leaves unannounced.
  * **Arm labels are short.** At most `ARM_LABEL_MAX_WORDS` words each; any longer qualifier
    belongs in the caption, and the test suite measures every printed label.

Coverage and pruning are separate questions. `classify` assigns every current record to a
table and `--audit` checks that over the whole corpus, before any pruning: what a record's
table is remains a corpus decision, whether its row is worth printing is a rendering one.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_results_index import (  # noqa: E402  (path set above)
    load_records,
    resolve_supersession,
    tracked_files,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

MISSING = "n/r"  # not reported by this record, as opposed to measured and zero

INVENTORY_NAME = "supplementary_inventory.csv"

# Columns that count the cases rather than measure anything. A row whose only filled cell is
# its case count reports that a run happened, not what it found, so these headings are excluded
# when deciding whether a row carries evidence and whether a table has enough to compare on.
SAMPLE_SIZE_HEADINGS = frozenset({"$n$"})

# The column rule. A column in which more than this fraction of the surviving rows print `n/r`
# is a metric the theme's records mostly do not report, which means it is not what the theme
# measures, and printing it invites the reader to compare nothing. Exactly half is kept: two
# datasets reporting the same quantity under different names still make a comparison.
MAX_COLUMN_MISSING_FRACTION = 0.5

# A table needs at least this many columns beyond the case count to be a table rather than a
# list. Under that it is dropped, and the records stay in the corpus and in `--audit`.
MIN_INFORMATIVE_COLUMNS = 2

# The preamble the generated file opens with, at most PREAMBLE_MAX_WORDS words. It defines
# once what more than one caption relies on: the Arm column, the shared outcome definitions,
# `n/r`, and the answer space and readout of every dataset, so no caption has to restate the
# prompt or the readout unless a row departs from its dataset's default. The definitions are
# descriptive of the projection on purpose; the main text declines to read a layer index as a
# decision, and the supplement does not either. Nothing here names a file, a script, a run or a
# rule of the generation: what a reader needs to read a cell, and nothing about how it got there.
PREAMBLE = (
    "Arm: the manipulation a row applies. Flip rate: share of pairs "
    "whose final answer differs between the original "
    "and substituted image. Unchanged-answer rate: its complement, an agreement statistic. "
    "Settling layer: first layer from which the "
    "lens-projected answer no longer changes, a property of the projection. Never diverged: "
    "share of pairs whose projected answers never differ at any layer. n/r: not reported, "
    "unlike a measured zero. Answer space and readout: "
    "MIMIC-CXR, yes/no from the first answer-token logits with the report in context; "
    "OmniMedVQA, one of four option letters; VQA-RAD, SLAKE and ProbMed, yes/no from the "
    "final-token answer logits."

    " Model revisions: MedGemma-27B 2d3e00e, MedGemma-4B 290cda5e, Qwen3.5-9B c202236.")

# The word budgets a reviewer set: the preamble, and every caption including its generated
# definition line. `caption_words` is the count both are measured by.
PREAMBLE_MAX_WORDS = 120
CAPTION_MAX_WORDS = 50

# The five blocks of the supplement, in order: (key, title, one-sentence lead).
SECTIONS = (
    ("cohort", "Cohort and labels",
     "How the MIMIC-CXR cohort and the other case pools were paired and labelled."),
    ("robustness", "Robustness of the main result",
     "The headline design re-run with changed prompt, input order, resolution, report "
     "section, decoding and image content; none of it enters the main-text estimates."),
    ("datasets", "Other datasets and models",
     "The same swap on datasets without a report and through a second lens; contrasts to "
     "the main experiment, not part of it."),
    ("mechanistic", "Exploratory mechanistic analyses",
     "Layer-wise projections and interventions, descriptive of the lens projection; the main "
     "text draws no mechanistic claim from them."),
    ("failed", "Runs that did not yield an interpretable result",
     "Experiments whose records judge the result not interpretable: obsolete runs on an "
     "earlier cohort, and a readout that disagrees with the model's output. Reported for "
     "completeness; none is compared with the main text."),
)

# The shape of the printed supplement: how many tables at most, how short a table may be
# before it is prose instead, and how long an arm label may be. All three are what a reviewer
# asked for, and the test suite measures each on the real output.
MAX_TABLES = 14
MIN_TABLE_ROWS = 3
ARM_LABEL_MAX_WORDS = 5

# Every theme belongs to exactly one section; the test suite checks the map is total.
THEME_SECTION = {
    "mining": "cohort", "pairing": "cohort", "labelaudit": "cohort", "proxyrater": "cohort",
    "prompt": "robustness", "order": "robustness", "resolution": "robustness",
    "section": "robustness", "noise": "robustness", "blank": "robustness",
    "corruption": "robustness", "dose": "robustness", "swaptier": "robustness",
    "ablation": "robustness", "kappa": "robustness", "biasfloor": "robustness",
    "ablationnr": "datasets", "lenseval": "datasets", "frozen": "datasets",
    "clinical": "datasets", "textside": "datasets", "openended": "datasets",
    "settling": "mechanistic", "defsens": "mechanistic", "knockout": "mechanistic",
    "steering": "mechanistic", "steerctl": "mechanistic", "patching": "mechanistic",
    "lenstrain": "mechanistic",
    "probe": "mechanistic", "saliency": "mechanistic", "aurc": "mechanistic",
    "scale": "failed", "unfaithful": "failed", "rest": "failed",
}

# A parenthetical in the task line names the arm only when it actually names the arm. Two kinds
# of aside reached the Arm column instead and read to a reviewer as an internal note: the
# hardware a run happened to use ("CPU", identical across six records, so it distinguished
# nothing), and an implementation remark spliced into the sentence ("same 2 bytes, float32
# range"). Every genuine variant label in this corpus is a single unpunctuated phrase, so a comma
# identifies the second kind; the first is named directly.
NON_VARIANT_PAREN = re.compile(r",|^(cpu|gpu|[ahv]100|mps|cuda|cpu-only)$", re.IGNORECASE)

# The Dataset column prints the dataset the way the paper names it. `gl03` is the tuned-lens
# training corpus, which has no evaluation dataset; it is named by the model the lens was
# trained for.
DATASET_LABELS = {
    "mimic-cxr": "MIMIC-CXR", "iu-xray": "IU X-Ray", "omnimedvqa": "OmniMedVQA",
    "slake": "SLAKE", "vqa-rad": "VQA-RAD", "probmed": "ProbMed", "gl03": "MedGemma-27B",
}

# How a caption names a prompt that departs from its dataset's default, from the record's
# `method.prompt_version` (matched by prefix, case-insensitive). The preamble states each
# dataset's default answer space and readout, so the generated caption line names the prompt
# only for rows whose prompt is not the dataset default. The MIMIC-CXR arm that drops the
# report is "image plus question", never "image only": the main text's arm includes the
# question.
PROMPT_LABELS = (
    ("mimic-perfinding-v1", "image, then the report, then the per-finding question"),
    ("mimic-report-question-v1", "image, report and question, one element dropped per arm"),
    ("mimic-open-ended-v1", "open-ended, report in context"),
    ("open-ended mimic", "open-ended, report in context"),
    ("vqa-image-question-v1", "image plus question, no report"),
    ("omnimedvqa-mcq-v1", "letter choice over four options, text before image"),
    ("text-corpus-v1", "none, the lens is trained on a text corpus"),
)
DATASET_DEFAULT_PROMPT = {
    "mimic-cxr": "image, then the report, then the per-finding question",
    "omnimedvqa": "letter choice over four options, text before image",
    "slake": "image plus question, no report",
    "vqa-rad": "image plus question, no report",
    "probmed": "image plus question, no report",
    "iu-xray": "image, then the report, then the per-finding question",
    "gl03": "none, the lens is trained on a text corpus",
}

# Readable arm labels, keyed by the record directory name. The directory names carry job
# slugs (`dose-partition-fix`, `noop-guarded`, `sm04-first-discordant-pairs`, `fullN`) that a
# reviewer read as internal notes, which they are. A label here wins over anything derived
# from the task line; `{n}` is filled from the record's case count. Records not listed fall
# back to `variant_of`'s derivation, and the token test in the suite is what catches a new
# record whose slug leaks through. Every label is at most ARM_LABEL_MAX_WORDS words: the arm
# says which variant a row is, and any qualifier that needs more words (which readout, which
# control, what the run was for) belongs in the caption or the sentence, where the suite
# checks it.
ARM_LABELS: dict[str, str] = {
    # prompt template and answer order
    "20260804T135316Z-mimic-cxr-prompt-sensitivity-clinical-yesno-016e5f0-seed0":
        "clinical wording, yes/no order",
    "20260804T135316Z-mimic-cxr-prompt-sensitivity-direct-noyes-016e5f0-seed0":
        "direct wording, no/yes order",
    "20260804T135316Z-mimic-cxr-prompt-sensitivity-direct-yesno-016e5f0-seed0":
        "direct wording, yes/no order",
    "20260804T135316Z-mimic-cxr-prompt-sensitivity-impression-yesno-016e5f0-seed0":
        "impression wording, yes/no order",
    "20260812T095057Z-omnimedvqa-answer-order-332-seed0": "answer-option order",
    "20260728T145500Z-slake-prompt-robustness-seed0": "prompt robustness",
    "20260802T202026Z-vqarad-prompt-robustness-250-seed0": "prompt robustness",
    # modality order
    "20260724T024424Z-mimic-cxr-modality-order-image-first-33030fc-seed0": "image before text",
    "20260724T024424Z-mimic-cxr-modality-order-text-first-33030fc-seed0": "text before image",
    "20260812T092121Z-omnimedvqa-modality-order-333-seed0": "image first against text first",
    "20260805T063746Z-vqa-rad-modality-order-cbed86d-seed0": "image first against text first",
    # preprocessing and resolution
    "20260802T161318Z-mimic-cxr-image-preprocessing-downsample-2x-7c73289-seed0":
        "downsampled 2x",
    "20260802T161318Z-mimic-cxr-image-preprocessing-downsample-4x-7c73289-seed0":
        "downsampled 4x",
    "20260802T161318Z-mimic-cxr-image-preprocessing-native-7c73289-seed0": "native resolution",
    "20260812T092914Z-omnimedvqa-preprocessing-334-seed0": "preprocessing sweep",
    "20260805T064310Z-vqa-rad-preprocessing-ablation-cbed86d-seed0": "preprocessing sweep",
    # decoding noise
    "20260802T165957Z-mimic-cxr-decoding-noise-floor-153dfbd-seed0":
        "repeated decoding, 40-case pilot",
    "20260812T101852Z-omnimedvqa-decoding-noise-floor-337-seed0":
        "repeated decoding, 40-case pilot",
    "20260804T103444Z-vqarad-decoding-noise-floor-350": "repeated decoding, full pool",
    # graded corruption
    "20260812T025908Z-omnimedvqa-corruption-300": "graded blur, noise and occlusion",
    "20260807T163000Z-slake-exp-s39-corruption": "graded blur, noise and occlusion",
    "20260904T234552Z-vqarad-corruption-272-dba9de0a-seed0": "graded corruption",
    "20260812T010201Z-probmed-image-arms-27b-seed0": "mismatched image, graded corruption",
    # dose-response and swap tier
    "20260805T014904Z-mimic-cxr-swap-severity-dose-response-8db17e3-seed0":
        "swap severity, label Hamming distance",
    "20260805T111715Z-mimic-cxr-report-length-dose-response-16bca23-seed0":
        "report length, text-side confound",
    "20260802T213453Z-vqarad-swap-severity-255-seed0": "swap severity, divergence tertiles",
    "20260802T135500Z-slake-dose-partition-fix": "swap severity, pixel distance",
    "20260812T100224Z-omnimedvqa-swap-tier-324-seed0": "same-source against cross-source",
    "20260804T233000Z-vqarad-swap-tier-340": "same-organ against different-organ",
    # blank image
    "20260723T032228Z-mimic-cxr-blank-image-ablation-79b2a3d-seed0": "blank image",
    "20260728T083140Z-slake-blank-image-seed0": "blank image",
    "20260802T194148Z-vqarad-blank-image-256-seed0": "blank image",
    # modality ablation
    "20260803T134437Z-mimic-cxr-modality-ablation-266-48eec347-seed0": "one input dropped",
    "20260904T081525Z-mimic-cxr-modality-ablation-266-replication-63703ac2-seed0":
        "one input dropped, re-run",
    "20260905T005649Z-omnimed-blank-b38c06f-seed0": "one input dropped, or both",
    "20260807T153500Z-slake-exp-s33-modality-ablation": "one input dropped, or both",
    "20260904T234447Z-vqarad-modality-ablation-266-dba9de0a-seed0": "inputs dropped",
    # attention knockout
    "20260805T165740Z-omnimedvqa-attention-knockout-81f0673-seed0": "image attention masked, layer sweep",
    "20260811T092000Z-slake-exp-s34-attention-knockout": "image attention masked, layer sweep",
    "20260904T234849Z-vqarad-attention-knockout-267-dba9de0a-seed0": "image attention masked, layer sweep",
    "20260813T213550Z-probmed-causal-arms-graded-27b-seed0": "graded knockout, false-premise acceptance",
    # activation patching
    "20260813T013554Z-omnimedvqa-activation-patching-328-noop-guarded-seed0":
        "patching with no-op control",
    "20260804T041048Z-vqarad-activation-patching-343": "activation patching",
    # steering
    "407-layer-efficacy": "per-layer efficacy sweep",
    "408-nonlinear-direction": "non-linear direction, layer 20",
    "20260812T030913Z-omnimedvqa-steering-poscontrol-292": "positive control, answer axis",
    "20260813T004804Z-omnimedvqa-steering-layer-sweep-330-subsaturation-seed0":
        "layer sweep, sub-saturation scales",
    "20260807T120500Z-slake-exp-s31-steering-positive-logits": "positive control, answer axis",
    "20260904T234730Z-vqarad-steering-poscontrol-264-dba9de0a-seed0": "positive control, answer axis",
    "20260805T062945Z-vqa-rad-steering-layer-sweep-cbed86d-seed0": "per-layer efficacy sweep",
    "20260805T170451Z-vqa-rad-steering-81f0673-seed0": "difference-of-means, random null",
    # probes, abstention, saliency
    "20260801T205230Z-omnimedvqa-llava-1.5-7b-ge01-cross-model-seed0": "cross-model probe, LLaVA-1.5-7B",
    "20260812T023351Z-omnimedvqa-abstention-299": "abstention regime sweep",
    "20260812T101704Z-omnimedvqa-leakage-audit-325-seed0": "train/test leakage audit",
    "20260812T104850Z-omnimedvqa-probe-transfer-336-seed0": "leave-one-modality-out transfer",
    "20260812T142358Z-omnimedvqa-saliency-baselines-331-seed0": "saliency baselines",
    "20260728T123000Z-slake-probe-curve-seed0": "probe learning curve",
    "20260802T140500Z-slake-aurc-partition-layer": "AURC, held-out layer selection",
    "20260804T105000Z-slake-exp-s38-abstention-regime": "abstention regime sweep",
    "20260812T084926Z-slake-stability-sentinel-fix-241-seed0": "settling-layer stability bands",
    "20260803T141504Z-vqarad-lane-cache-analyses-seed0": "probe curve and stability",
    "20260803T142827Z-vqarad-aurc-249-seed0": "AURC, swap-grouped folds",
    "20260804T233500Z-vqarad-probe-transfer-349": "leave-one-category-out transfer",
    "20260805T044657Z-vqa-rad-saliency-baselines-cbed86d-seed0": "saliency baselines",
    # scale and finetuning
    "410-model-scale": "4B against 27B, settling depth",
    "411-base-vs-medgemma": "Gemma-3 against MedGemma, accuracy",
    "20260805T193150Z-omnimedvqa-model-scale-4b-vs-27b-d8f0ca0-seed0": "MedGemma-4B against MedGemma-27B",
    "20260821T053000Z-omnimedvqa-basevsmedical-14ce6bbb-seed0": "Gemma-3-27B against MedGemma-27B",
    "20260805T190220Z-vqa-rad-model-scale-4b-vs-27b-81f0673-seed0": "MedGemma-4B against MedGemma-27B",
    "20260821T060000Z-vqarad-basevsmedical-14ce6bbb-seed0": "Gemma-3-27B against MedGemma-27B",
    # tuned-lens training
    "20260722T114500Z-gl03-wikitext-tuned-lens-seed0": "WikiText, 100 steps",
    "20260722T120300Z-gl03-wikitext103-tuned-lens-seed0": "WikiText-103, 1,000 steps",
    "20260722T133300Z-gl03-wikitext103-tuned-lens-2k-seed0": "WikiText-103, 2,000 steps",
    "422-seed-proof": "seed reproducibility check",
    "243-lens-convergence": "convergence check",
    "404-tuned-lens-seed-stability": "tuned lens, seed stability",
    "405-lens-arbitration": "lens arbitration",
    # readout comparison and definition sensitivity
    "406-definition-sensitivity": "settling-definition grid",
    "20260812T095626Z-omnimedvqa-commitment-sensitivity-329-seed0":
        "definition grid, unchanged-answer cases",
    "20260804T214500Z-vqarad-commitment-sensitivity-344":
        "definition grid, unchanged-answer cases",
    "20260820T072434Z-probmed-test-commitment-tunedlens-full-seed0":
        "tuned lens, pre-registered readout",
    "20260724T094047Z-slake-full-logit-seed0": "logit lens, full pool",
    "20260728T083140Z-slake-full-tuned2k-seed0": "tuned lens, full pool",
    "20260728T111500Z-slake-flip-audit-178": "logit-lens flip-case audit",
    "20260804T110500Z-slake-exp-s37-condition-accuracy": "accuracy per condition, full pool",
    "20260720T124542Z-vqa-rad-logit-lens-415acbf-seed0": "logit lens",
    "20260722T131341Z-vqa-rad-tuned-lens2k-eval-seed0": "tuned lens, 2,000 steps",
    "20260812T045156Z-vqarad-tunedlens-headline-252-seed0": "tuned lens, headline restated",
    "20260723T181120Z-omnimedvqa-medgemma27b-lane-seed0": "logit lens, full pool",
    # frozen replication
    "20260812T023344Z-omnimedvqa-frozen-replication-301": "pre-registered dev/replication split",
    "20260811T100000Z-slake-exp-s40-frozen-replication": "pre-registered dev/replication split",
    # mining and pool ceilings
    "20260804T033000Z-omnimedvqa-grounded-mining-296": "swap-changed case mining",
    "20260804T103500Z-slake-exp-s35-grounded-inventory": "swap-changed case inventory",
    "20260804T000000Z-vqarad-pool-mining-268": "pool ceiling mining",
    "20260804T231500Z-vqarad-pool-relaxation-338": "pool relaxation, image reuse",
    "20260805T064846Z-vqarad-pool-comparison-338": "shipped against relaxed pool",
    # open-ended
    "20260804T205835Z-omnimedvqa-open-ended-297": "free generation, leading-token map",
    "20260804T185300Z-vqarad-open-ended-269-seed0": "free generation, leading-token map",
    "269-open-ended-grounding": "free generation, lexicon readout",
    "412-multilabel-commitment-sharded": "multi-label depth, lexicon readout",
    # clinical consequence, pairing, labels and text side
    "20260804T035500Z-omnimedvqa-clinical-consequence-298": "swap changes the correct answer",
    "20260826T113716Z-mimic-pairing-tiers-b7e82475-seed0": "pairing tiers, all 14 findings",
    "20260812T105311Z-omnimedvqa-label-audit-335-seed0": "answer-key audit",
    "20260805T064620Z-vqarad-proxy-rater-259": "automatic label against key",
    "418-bias-floor": "response-bias floor sweep",
    "20260812T024810Z-omnimedvqa-text-swap-293": "question and option swap",
    "20260904T234522Z-vqarad-report-swap-265-dba9de0a-seed0": "question swap, image unchanged",
    # report sections and settling depth
    "20260723T014408Z-mimic-cxr-section-ablation-both-sections-3a438c3-seed0": "findings and impression",
    "20260723T014408Z-mimic-cxr-section-ablation-findings-only-3a438c3-seed0": "findings only",
    "20260723T014408Z-mimic-cxr-section-ablation-impression-only-3a438c3-seed0": "impression only",
    "20260723T035452Z-mimic-cxr-sm04-first-discordant-pairs-cbfb74c-seed0":
        "first 200 discordant pairs",
    "20260722T2000Z-mimic-train-commitment-logitlens-n300": "train split, {n} cases",
    "20260722T2010Z-mimic-val-commitment-logitlens-n300": "validation split, {n} cases",
    "20260723T0000Z-mimic-test-commitment-logitlens-n300": "test split, {n} cases",
    "20260723T0130Z-mimic-test-commitment-logitlens-fullN": "test split, {n} cases",
    "20260723T0130Z-mimic-train-commitment-logitlens-fullN": "train split, {n} cases",
    "20260723T0130Z-mimic-val-commitment-logitlens-fullN": "validation split, {n} cases",
    "20260805T175716Z-probmed-test-commitment-logitlens-full-seed0": "full test set, 27B",
    "20260805T211408Z-probmed-test-commitment-logitlens-full-4b-seed0": "full test set, 4B",
    "20260903T113126Z-probmed-test-commitment-crossimage-d529d95-seed0":
        "cross-image, same question",
    # kappa and the remaining MIMIC diagnostics
    "20260908T130216Z-mimic-kappaintervals-8e299fd1-seed0": "all 14 findings",
    "403-residual-overflow-audit": "residual overflow audit",
    "433-residual-decode": "residual decode check",
    "20260801T174230Z-omnimedvqa-per-modality-breakdown-231-seed0": "per-modality breakdown",
    "20260812T204635Z-omnimedvqa-per-modality-breakdown-231-inner-select-seed0":
        "per-modality breakdown, inner selection",
    "20260801T151000Z-slake-category-breakdown-seed0": "per-category breakdown",
    "20260803T231400Z-vqarad-rating-sheet-259-seed0": "rating sheet",
    "20260804T000500Z-vqarad-control-matrix-277": "control matrix",
    "20260805T043000Z-vqarad-readout-divergence-382": "readout divergence",
}

# Tokens the fallback derivation rewrites when a record has no entry in `ARM_LABELS`.
FALLBACK_TOKENS = {
    "fulln": "all cases", "noop": "no-op", "poscontrol": "positive control",
    "logitlens": "logit lens", "tunedlens": "tuned lens", "aurc": "AURC", "vs": "against",
    "commitment": "settling", "grounded": "swap-changed",
}


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _point(value):
    """The point of an interval triple, or the value itself when it is a bare number."""
    if isinstance(value, list) and value:
        return value[0] if _numeric(value[0]) else None
    return value if _numeric(value) else None


def _difference(minuend: str, subtrahend: str):
    """A computed column: the point value at `minuend` minus the one at `subtrahend`.

    Interval triples (`[point, low, high]`) contribute their point. The result carries no
    interval, and the caption says so.
    """
    def diff(metrics):
        a, b = _point(_dig(metrics, minuend)), _point(_dig(metrics, subtrahend))
        if a is not None and b is not None:
            return a - b
        return None
    diff.__name__ = f"diff({minuend} - {subtrahend})"
    return diff


def _complement(key: str):
    """The complement of the rate at `key`: one minus the point, with the mirrored interval.

    The frozen-replication records report the unchanged-answer rate under the forced readout
    and, on OmniMedVQA, a flip rate under free generation; the two are not complements and
    printing them side by side summed to 1.006. The flip column is therefore derived from the
    unchanged-answer rate on the same pairs, so the two columns are complements by construction.
    """
    def comp(metrics):
        value = _dig(metrics, key)
        if _is_interval(value):
            point, low, high = value
            return [1 - point, 1 - high, 1 - low]
        if _numeric(value):
            return 1 - value
        return None
    comp.__name__ = f"complement({key})"
    return comp


def _with_interval(point_key: str, ci_keys):
    """A point joined with a separately recorded interval into one `[point, low, high]`.

    `ci_keys` is one dotted key or several tried in order. Each may resolve to a `[low, high]`
    pair, to a `[point, low, high]` triple recorded beside the point, or to two keys
    `<ci>_low` and `<ci>_high`. An interval is joined only when the record agrees it belongs
    to the point: a triple's own point must be the point, and where the interval key has a
    sibling point (`x_ci95` beside `x`) that sibling must be the point too, so a bound is
    never attached to a different quantity. A point with no interval prints bare, and the
    caption says the cell has none.
    """
    ci_keys = (ci_keys,) if isinstance(ci_keys, str) else tuple(ci_keys)

    def joined(metrics):
        point = _dig(metrics, point_key)
        if not _numeric(point):
            return None
        for ci_key in ci_keys:
            ci = _dig(metrics, ci_key)
            if ci is None:
                low, high = _dig(metrics, f"{ci_key}_low"), _dig(metrics, f"{ci_key}_high")
                ci = [low, high] if _numeric(low) and _numeric(high) else None
            if _is_interval(ci):
                ci = ci[1:] if abs(ci[0] - point) < 1e-9 else None
            sibling = next((_dig(metrics, ci_key[:-len(s)]) for s in ("_ci95", "_ci")
                            if ci_key.endswith(s)), None)
            if _numeric(sibling) and abs(sibling - point) > 1e-6:
                continue
            if (isinstance(ci, (list, tuple)) and len(ci) == 2
                    and all(_numeric(v) for v in ci)):
                return [point, ci[0], ci[1]]
        return point
    joined.__name__ = f"interval({point_key}, {'|'.join(ci_keys)})"
    return joined


def _at_layer(list_key: str, layer_key: str, field: str):
    """`field` with its `_ci95` interval from the per-layer entry at the record's `layer_key`.

    The SLAKE knockout names its most effective layer at the top level and keeps that layer's
    rate and interval only inside its per-layer sweep, one dict per layer swept.
    """
    def cell(metrics):
        layer, rows = _dig(metrics, layer_key), _dig(metrics, list_key)
        if not _numeric(layer) or not isinstance(rows, list):
            return None
        for row in rows:
            if isinstance(row, dict) and row.get("layer") == layer:
                return _with_interval(field, f"{field}_ci95")(row)
        return None
    cell.__name__ = f"at_layer({list_key}[{layer_key}].{field})"
    return cell


def _count_from_rate(n_key: str, rate_key: str, complement: bool = False):
    """A count the record only reports as a rate: `n` times the rate, rounded."""
    def count(metrics):
        n, rate = _dig(metrics, n_key), _dig(metrics, rate_key)
        if _numeric(n) and _numeric(rate):
            return int(round(n * ((1 - rate) if complement else rate)))
        return None
    count.__name__ = f"count({n_key} * {rate_key})"
    return count


def _max_over(list_key: str, field: str, minus: str | None = None):
    """The largest `field` (optionally minus `minus`) over the dicts in the list at `list_key`.

    Steering records keep one dict per scale; the caption reports the best scale.
    """
    def biggest(metrics):
        rows = _dig(metrics, list_key)
        values = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            a = _point(_dig(row, field))
            b = _point(_dig(row, minus)) if minus else 0.0
            if a is not None and b is not None:
                values.append(a - b)
        return max(values) if values else None
    biggest.__name__ = f"max({list_key}.{field}" + (f" - {minus})" if minus else ")")
    return biggest


def _grid_median(which: str):
    """Range of the median settling layer over the computable cells of a definition grid.

    The MIMIC-CXR record stores `median_min` and `median_max`; the other datasets store one
    dict per cell with `median_ignoring`, the median over the unchanged-answer cases, which is
    what their arm label says.
    """
    def pick(metrics):
        cells = _dig(metrics, "grid")
        values = [c.get("median_ignoring") for c in cells if isinstance(c, dict)] \
            if isinstance(cells, list) else []
        values = [v for v in values if _numeric(v)]
        if not values:
            return None
        return min(values) if which == "min" else max(values)
    pick.__name__ = f"grid_median_{which}"
    return pick


# The MIMIC-CXR layer sweep stores one dict per grid cell, keyed "L<layer>|x<scale>|<arm>",
# and names its best cell separately; these read that cell and the random cells back.
def _sweep_cell(field: str, ci: str | None = None):
    def at_best(metrics):
        best, cells = _dig(metrics, "best_dom_cell"), _dig(metrics, "cells")
        if not isinstance(best, dict) or not isinstance(cells, dict):
            return None
        for key, cell in cells.items():
            m = re.fullmatch(r"L(\d+)\|x([0-9.]+)\|dom", key)
            if (m and int(m.group(1)) == best.get("layer")
                    and float(m.group(2)) == float(best.get("scale", -1))):
                return _with_interval(field, ci)(cell) if ci else _dig(cell, field)
        return None
    at_best.__name__ = f"best_cell({field})"
    return at_best


def _largest(values):
    """The value with the largest point, among bare numbers and interval triples."""
    values = [v for v in values if _point(v) is not None]
    return max(values, key=_point) if values else None


def _sweep_random_max(metrics):
    """Largest flip among unchanged-answer cases under a random direction, over the grid,
    with that cell's interval where the record carries one."""
    cells = _dig(metrics, "cells")
    if isinstance(cells, dict):
        return _largest([
            _with_interval("flip_rate_ignoring.point", "flip_rate_ignoring.ci95")(c)
            for k, c in cells.items()
            if k.endswith("|random") and isinstance(c, dict) and not c.get("collapsed")])
    layers = _dig(metrics, "per_layer")
    if isinstance(layers, list):
        values = []
        for layer in layers:
            for key, cell in (layer.items() if isinstance(layer, dict) else []):
                if key.startswith("random_") and isinstance(cell, dict):
                    values.append(_with_interval("flip_among_ignoring.rate",
                                                 "flip_among_ignoring.ci95")(cell))
        return _largest(values)
    return None


def _sum_of(*keys: str):
    """A rate stored as its parts: the selective flip plus the new-error rate it subtracted."""
    def total(metrics):
        parts = [_point(_dig(metrics, k)) for k in keys]
        return sum(parts) if all(p is not None for p in parts) else None
    total.__name__ = f"sum({', '.join(keys)})"
    return total


def _positive_control_n(metrics):
    """The positive controls steer every case; their denominator is the whole pool."""
    if isinstance(_dig(metrics, "directions.answer_axis_dom"), list):
        return _dig(metrics, "n")
    return None


# (key, caption, theme pattern, columns). Matched in order against "[dataset] task", so a
# pattern may anchor on the dataset; the last spec takes whatever is left, so no current record
# can fail to be assigned. Each column is (heading, candidate keys most-specific-first, decimal
# places). The corpus does not share one summary schema, so columns are per theme, and a key
# list names the same quantity under each dataset's name for it. Dotted keys index into nested
# objects and lists (`buckets.-1.rate`); a key that resolves to a `[point, low, high]` list
# prints as a point with its interval when the record names it as one (`row_cells`); a
# callable key computes its cell, and `_with_interval` joins a point to the interval its
# record keeps under another key.
#
# The hand-written caption carries the outcome, its denominator and the relation to the main
# experiment, in at most two sentences; `caption_tail` appends what the brackets in the cells
# are, from the records, and the prompt or readout only where a row departs from its
# dataset's default stated in the preamble. The whole caption stays under CAPTION_MAX_WORDS,
# which the test suite measures.
N = ("$n$", ("n_cases", "n", "cases", "n_pairs", "n_pilot", "pooled.n"), 0)

TABLES = (
    # ------------------------------------------------------------- cohort and labels
    ("mining", "Case-pool mining and ceilings: raw question rows, admissible counterfactual pairs, "
     "cases with swap-induced answer changes (Swap-changed) and the leakage-rule ceiling "
     "over each dataset's release. These counts bound every later denominator on that "
     "dataset; the MIMIC-CXR cohort is fixed in the main text.",
     r"grounded[- ]case mining|grounded inventory|pool ceiling|pool mining|pool relaxation|"
     r"pool comparison",
     (("Pool", ("raw_qa_rows", "n_pool", "shipped_pool.n", "n_cases"), 0),
      ("Admissible", ("admissible_counterfactual_cases", "current_cases",
                      "shipped_rule.cases"), 0),
      ("Swap-changed", ("n_grounded", "expected_grounded_currently"), 0),
      ("Swap-changed rate", ("grounded_rate",), 3),
      ("Ceiling", ("leakage_safe_max_cases", "mining_ceiling_268", "relaxed_rule.cases",
                   "relaxed_pool.n"), 0))),

    ("pairing", "Pairing tiers on the MIMIC-CXR primary cohort, all 14 findings: "
     "unchanged-answer rate over all pooled pairs, over pairs whose substitute changes the "
     "asked finding's report-derived label (decisive) and over the rest (non-decisive); each "
     "denominator is the pair count beside it.",
     r"pairing tier",
     (("Pairs", ("n_pairs_pooled",), 0),
      ("Unchanged, all", ("image_ignoring_overall",), 3),
      ("Decisive pairs", ("n_decisive",), 0),
      ("Unchanged, decisive", ("image_ignoring_decisive",), 3),
      ("Non-decisive pairs", ("n_non_decisive",), 0),
      ("Unchanged, non-decisive", ("image_ignoring_non_decisive",), 3))),

    ("labelaudit", "Answer-key audit on OmniMedVQA: accuracy on the original image, cases "
     "whose correct option's text appears in the question (Flagged), accuracy on the "
     "unflagged subset, and the accuracy band if every flagged case were relabelled "
     "adversarially. Flip and unchanged-answer rates never read the key.",
     r"answer-key|label-noise|label audit",
     (N, ("Accuracy", ("concordant_accuracy",), 3),
      ("Flagged", ("n_suspect",), 0), ("Flag rate", ("suspect_rate",), 3),
      ("Clean $n$", ("n_clean",), 0),
      ("Accuracy, clean", ("accuracy_on_clean_subset",), 3),
      ("Band, low", ("accuracy_band_under_full_relabeling_of_suspects[0]",), 3),
      ("Band, high", ("accuracy_band_under_full_relabeling_of_suspects[1]",), 3))),

    ("proxyrater", "Rater-free check of the automatic unchanged-answer label on VQA-RAD: raw "
     "agreement and Cohen's kappa between the swap label and the answer key's own "
     "image-decisive marking, over question-image rows. Kappa 1 is perfect tracking, 0 "
     "chance-level alignment.",
     r"rater-free|proxy rater|proxy-rater",
     (("Rows", ("n_rows",), 0), ("Questions", ("n_questions",), 0),
      ("Raw agreement", ("raw_agreement",), 3), ("Kappa", ("cohens_kappa",), 3))),

    # ------------------------------------------------------------- robustness
    ("prompt", "Prompt template and answer order, MIMIC-CXR, 185 cases per arm: flip rate "
     "with its interval, flip count, median settling layer and never-diverged share over all "
     "pairs. Overlapping marginal intervals are not a paired comparison, and no paired data "
     "exist.",
     r"prompt[- ]?(template|sensitivity|robustness)|answer[- ]order",
     (N, ("Flip rate", (_with_interval("prediction_flip_rate", "flip_rate_ci95_wilson"),), 3),
      ("Flips", ("n_flips",), 0),
      ("Settling layer", ("median_commitment_layer",), 1),
      ("Never div.", ("never_diverged_rate",), 3))),

    ("order", "Modality order, MIMIC-CXR, 200 pairs: flip rate and count with the image "
     "rendered before or after the text, pairs whose projected answers diverged and "
     "reconverged before the final layer, and pairs still apart there. The main experiment "
     "renders the image first.",
     r"modality[- ]order",
     (N, ("Flip rate", ("prediction_flip_rate",), 3), ("Flips", ("n_flips",), 0),
      ("Reconv.", ("n_reconverged",), 0), ("Still apart", ("n_still_apart",), 0),
      ("Never div.", ("never_diverged_rate",), 3))),

    ("resolution", "Image preprocessing and resolution: flip rate and count over all pairs "
     "when the image is downsampled before encoding, with the mean settling layer and the "
     "pairs whose projection never settled. The main experiment uses the native resolution.",
     r"preprocessing|resolution|downsample",
     (N, ("Flip rate", ("prediction_flip_rate",), 3), ("Flips", ("n_flips",), 0),
      ("Settling layer, mean", ("mean_commitment_layer",), 1),
      ("Not settled", ("n_no_commitment",), 0))),

    ("section", "Report-section ablation, MIMIC-CXR, 200 pairs: flip rate and count when "
     "only the findings, only the impression, or both sections are shown, with the settling "
     "layer and the pairs whose projection never settled. The main experiment shows both.",
     r"section[- ]ablation|report-section",
     (N, ("Flip rate", ("prediction_flip_rate",), 3), ("Flips", ("n_flips",), 0),
      ("Settling layer", ("median_commitment_layer", "mean_commitment_layer"), 1),
      ("Not settled", ("n_no_commitment",), 0))),

    ("noise", "Decoding-noise floor: answer-change rate between repeats at temperature 0 "
     "and 1.0, beside the greedy swap flip rate. Runs decode greedily, so the temperature-0 "
     "floor is zero by construction; the temperature-1 floor is a same-input control.",
     r"decoding[- ]noise|noise floor",
     (N, ("Samples", ("k_samples", "n_samples_per_case_condition_temperature"), 0),
      ("Swap flip, greedy", ("swap_flip_rate_greedy", "pilot_swap_flip_rate",
                             "swap_flip_rate"), 3),
      ("Floor at $T{=}0$", ("noise_floor_greedy", "floor.0.answer_change_rate",
                            "floor_by_temperature.0.answer_change_rate"), 3),
      ("Floor at $T{=}1$", ("sampled_by_temperature.1.0.noise_floor",
                            "floor.3.answer_change_rate",
                            "floor_by_temperature.3.answer_change_rate"), 3))),

    ("blank", "Blank-image condition (image tokens present, content blank): share of cases "
     "whose answer with the blank image equals the answer with the real image. Agreement "
     "means only that the answer did not change.",
     r"blank[- ]image",
     (N, ("Agreement", (_with_interval("pure_text_prior_rate", "pure_text_prior_rate_ci95"),
                        "blank_matches_real_rate"), 3),
      ("Agree", ("n_agree",), 0), ("Disagree", ("n_disagree",), 0))),

    ("corruption", "Graded image corruption: share of cases whose answer changes at the strongest blur, "
     "noise and occlusion, beside clean-image accuracy. VQA-RAD: corrected readout 0.731 "
     "supersedes the earlier double-normed 0.654.",
     r"corruption",
     # SLAKE keeps its headline cells at the top level and their intervals inside the curve
     # cells; VQA-RAD keeps the full-occlusion interval under its own name. Every pairing is
     # checked against the record's sibling point by `_with_interval`.
     (N, ("Clean acc.", (_with_interval("clean_accuracy", (
                             "clean_accuracy_ci95", "curves.blur.cells.0.accuracy_ci95",
                             "curves.blur.0.accuracy_ci95")),
                         _with_interval("curves.blur.0.accuracy",
                                        "curves.blur.0.accuracy_ci95")), 3),
      ("Blur, max", (_with_interval("blur_change_at_max",
                                    "curves.blur.cells.4.answer_change_rate_ci95"),
                     _with_interval("curves.blur.4.answer_change_rate",
                                    "curves.blur.4.answer_change_rate_ci95")), 3),
      ("Noise, max", (_with_interval("noise_change_at_max",
                                     "curves.noise.cells.4.answer_change_rate_ci95"),
                      _with_interval("curves.noise.4.answer_change_rate",
                                     "curves.noise.4.answer_change_rate_ci95")), 3),
      ("Occlusion, max", (_with_interval("occlusion_blank_change",
                                         "curves.occlusion.cells.4.answer_change_rate_ci95"),
                          _with_interval("curves.occlusion.4.answer_change_rate", (
                              "curves.occlusion.4.answer_change_rate_ci95",
                              "occlusion_full_change_rate_ci95"))), 3))),

    ("dose", "Swap-severity dose-response: flip rate in the lowest and highest bucket (each over its "
     "pairs), Spearman's rank correlation with severity across buckets and its two-sided "
     "$p$; Arm names the severity measure.",
     r"swap[- ]severity|dose[- ]response|report[- ]length",
     (N, ("Lowest dose", (_with_interval("buckets.0.flip_rate", "buckets.0.flip_rate_ci95"),
                          "tertiles.0.flip_rate",
                          _with_interval("pixel_mse.buckets.Q1.flip_rate",
                                         "pixel_mse.buckets.Q1.flip_rate_ci")), 3),
      ("Highest dose", (_with_interval("buckets.-1.flip_rate", "buckets.-1.flip_rate_ci95"),
                        "tertiles.-1.flip_rate",
                        _with_interval("pixel_mse.buckets.Q4.flip_rate",
                                       "pixel_mse.buckets.Q4.flip_rate_ci")), 3),
      ("Trend $\\rho$", ("flip_rate_trend.rho", "pixel_mse.spearman_vs_flip.rho"), 3),
      ("Trend $p$", ("flip_rate_trend.p_two_sided",
                     "pixel_mse.spearman_vs_flip.p_two_sided"), 3))),

    ("swaptier", "Swap tier: flip rate over all pairs and over pairs whose substitute image shares the "
     "source or organ (hard) or not (easy); hard-tier unchanged is its complement. The main "
     "experiment's substitute, another study of the same patient, is the hard tier.",
     r"swap[- ]tier",
     (N, ("Pooled flip", ("pooled_flip_rate.rate",), 3),
      ("Hard-tier flip", ("tiers.hard_same_source.flip_rate.rate",
                          "tiers.hard_same_organ.flip_rate.rate"), 3),
      ("Easy-tier flip", ("tiers.easy_cross_source.flip_rate.rate",
                          "tiers.easy_different_organ.flip_rate.rate"), 3),
      ("Hard-tier unchanged", ("tiers.hard_same_source.image_ignoring_rate.rate",
                               "tiers.hard_same_organ.image_ignoring_rate.rate"), 3))),

    ("ablation", "Modality ablation, MIMIC-CXR primary cohort, one question per case (its "
     "labelled finding): accuracy against the report-derived label with the full prompt, "
     "report plus question, image plus question and question only; Image adds is full minus "
     "report plus question. Row two independently re-runs Table~\\ref{tab:ablate}.",
     r"\[mimic-cxr\].*modality[- ]ablation",
     (N, ("Full", ("accuracy_full",), 3),
      ("Report + question", ("accuracy_text_only",), 3),
      ("Image + question", ("accuracy_image_only",), 3),
      ("Question only", ("accuracy_question_only",), 3),
      ("Image adds", ("gap_full_minus_text_only",), 3))),

    ("kappa", "Cohen's kappa with condition-specific marginals, MIMIC-CXR, 14 findings: Observed "
     "is the finding's unchanged-answer rate, Chance-expected is $p_c p_d + (1-p_c)(1-p_d)$ "
     "from the two conditions' yes-rates, Kappa the excess over $1 - \\text{expected}$.",
     r"cohen's kappa",
     (("Observed", ("observed_agreement",), 3),
      ("Chance-expected", ("chance_expected_condition_specific",), 3),
      ("Raw excess", ("raw_excess",), 3),
      ("Kappa", ("kappa",), 3))),

    ("biasfloor", "Response-bias floor of the unchanged-answer rate on MIMIC-CXR: a responder "
     "answering from its marginal alone agrees with itself at a floor set by that marginal; "
     "the lowest and highest floor over the per-finding evaluations swept, each over that "
     "finding's 3{,}199 pairs.",
     r"response-bias floor",
     (("Findings swept", ("n_stores_scored",), 0),
      ("Floor, min", ("floor_min",), 3), ("Floor, max", ("floor_max",), 3))),

    # ------------------------------------------------------------- additional datasets
    ("ablationnr", "Modality ablation without a report: accuracy against the answer key with both inputs, "
     "question only, image under a neutral prompt, or neither; chance 0.25 on OmniMedVQA, "
     "0.5 elsewhere. VQA-RAD: corrected readout 0.731 supersedes the earlier 0.654.",
     r"^\[(?!mimic-cxr\]).*modality[- ]ablation",
     # The OmniMedVQA record keeps a corrected top-level point beside the per-condition
     # block that carries the intervals; the sibling check in `_with_interval` keeps them
     # paired only where the two points agree.
     (N, ("Both inputs", (_with_interval("concordant_accuracy", (
                              "concordant_accuracy_ci95", "conditions.concordant.accuracy_ci95")),
                          _with_interval("conditions.concordant.accuracy",
                                         "conditions.concordant.accuracy_ci95")), 3),
      ("Question only", (_with_interval("question_only_accuracy", (
                             "question_only_accuracy_ci95",
                             "conditions.question_only.accuracy_ci95")),
                         _with_interval("conditions.question_only.accuracy",
                                        "conditions.question_only.accuracy_ci95")), 3),
      ("Image, no question", (_with_interval("image_only_accuracy", (
                                  "image_only_accuracy_ci95",
                                  "conditions.image_only.accuracy_ci95")),
                              _with_interval("conditions.image_only.accuracy",
                                             "conditions.image_only.accuracy_ci95")), 3),
      ("Neither", (_with_interval("both_dropped_accuracy", (
                       "both_dropped_accuracy_ci95", "conditions.both_dropped.accuracy_ci95")),
                   _with_interval("conditions.both_dropped.accuracy",
                                  "conditions.both_dropped.accuracy_ci95")), 3),
      ("Image adds", (_with_interval("image_adds_accuracy",
                                     ("image_adds_accuracy_ci95", "image_adds_ci95")),), 3))),

    ("lenseval", "Readout comparison: concordant and discordant accuracy and flip rate of the answer "
     "projected at the final decoder layer by the output head (logit lens) or trained "
     "translator (tuned lens), not the model's output.",
     r"tuned lens|logit[- ]lens|lens agreement|arbitration|flip cases|full pool|"
     r"condition_accuracy|seed stability",
     (N, ("Concordant", (_with_interval("concordant_accuracy", "concordant_accuracy_ci95"),
                         "overall.concordant_accuracy", "tuned_concordant_accuracy"), 3),
      ("Discordant", (_with_interval("discordant_accuracy", "discordant_accuracy_ci95"),
                      "overall.discordant_accuracy"), 3),
      ("Flip rate", (_with_interval("prediction_flip_rate", "prediction_flip_rate_ci95"),
                     "final_answer_flip_rate", "flip_rate",
                     "shared_commitment_metrics.final_answer_flip_rate",
                     "tuned_prediction_flip_rate"), 3),
      ("Unchanged", ("image_ignoring_rate", "overall.image_ignoring_rate",
                     "shared_commitment_metrics.image_ignoring_rate",
                     "tuned_image_ignoring_rate"), 3))),

    ("frozen", "Frozen-protocol replication without a report: split by swap group fixed before any "
     "outcome was seen, analysis fixed on the development half, replication half run once. "
     "Unchanged and flip rates are complements.",
     r"frozen[- ]protocol",
     (("$n$", ("n",), 0),
      ("Unchanged", ("image_ignoring_rate.rate",), 3),
      ("Flip", (_complement("image_ignoring_rate.rate"),), 3),
      ("Never div.", (_with_interval(
          "never_diverged_rate", "replication_check.never_diverged_rate.replication_ci"),), 3))),

    ("clinical", "Clinical consequence on OmniMedVQA: all 427 swaps change the correct answer, so "
     "accuracy is scored against each condition's ground truth (chance 0.25) on the original "
     "and substituted image; the drop is pooled and per question type, not by actionability "
     "tier.",
     r"clinical consequence|actionability",
     (N, ("Answer-changing swaps", ("n_swap_changes_answer",), 0),
      ("Concordant acc.", ("pooled.concordant_accuracy.point",), 3),
      ("Discordant acc.", ("pooled.discordant_accuracy.point",), 3),
      ("Drop", ("pooled.accuracy_drop.point",), 3),
      ("Drop, anatomy", ("per_question_type.Anatomy Identification.accuracy_drop.point",), 3),
      ("Drop, diagnosis", ("per_question_type.Disease Diagnosis.accuracy_drop.point",), 3))),

    ("textside", "Text-side symmetry: share of cases whose answer changes when the question is swapped "
     "with the image unchanged, when the options are swapped (OmniMedVQA), when the image is "
     "swapped, and under a uniform option reroll.",
     r"text[- ]side|report[- ]swap|question[- ]swap|symmetry",
     (N, ("Question swap", ("answer_change_rate", "question_swap.rate"), 3),
      ("Option swap", ("option_swap.rate",), 3),
      ("Image swap", ("image_swap_flip_rate", "image_swap.rate"), 3),
      ("Uniform reroll", ("uniform_reroll_change_rate",), 3))),

    ("openended", "Open-ended generation: cases whose free-text answer a frozen rule mapped "
     "to an option (Mapped), those also above the 0.5 first-token probability floor "
     "(Answered), and that floor and chance over mapped cases.",
     r"open[- ]ended",
     (N, ("Mapped", ("n_mapped", _count_from_rate("n", "unmapped_rate", complement=True)), 0),
      ("Answered", ("n_answered",), 0),
      ("Floor", ("floor",), 3), ("Chance", ("chance",), 3))),

    # ------------------------------------------------------------- mechanistic
    ("settling", "Settling depth by split: Peak div. is the median over pairs of the peak "
     "per-layer divergence between the two images' projected answer distributions, Layers "
     "the decoder depth. The MIMIC-CXR rows are earlier, smaller samples than "
     "Table~\\ref{tab:head}.",
     r"commitment analysis on mimic-cxr|end-to-end on real probmed|cross-image commitment",
     (N, ("Flip rate", ("final_answer_flip_rate",), 3),
      ("Unchanged", ("image_ignoring_rate",), 3),
      ("Peak div.", ("peak_divergence_median",), 3),
      ("Never div.", ("never_diverged_rate",), 3),
      ("Layers", ("n_layers",), 0))),

    ("defsens", "Settling-definition sensitivity over a divergence-metric by threshold "
     "grid: grid cells, computable cells, cells where the two conditions' ordering stayed "
     "significant, and the range of the median settling layer over computable cells.",
     r"definition sensitivity|definitional",
     (N, ("Cells", ("n_cells",), 0), ("Computable", ("n_cells_computable",), 0),
      ("Significant", ("n_cells_ev01_significant",), 0),
      ("Median, min", ("median_min", _grid_median("min")), 1),
      ("Median, max", ("median_max", _grid_median("max")), 1))),

    ("knockout", "Attention knockout, layer-swept: share of cases whose answer changes with "
     "text-to-image attention masked at every layer, at the most effective layer only, or at "
     "random key positions of matched size. Nothing is localised.",
     r"attention knockout|knockout",
     (N, ("Layers", ("n_layers",), 0), ("Peak layer", ("peak_layer",), 0),
      ("Peak-layer change", (_with_interval("peak_layer_answer_change.rate",
                                            "peak_layer_answer_change.ci95"),
                             _at_layer("per_layer_image", "peak_layer", "flip_rate"),
                             "peak_layer_flip_rate",
                             _with_interval("peak_layer_change", "peak_layer_change_ci95")), 3),
      ("All-layer change", (_with_interval("all_layers_image_answer_change.rate",
                                           "all_layers_image_answer_change.ci95"),
                            _with_interval("all_layers_image_flip_rate",
                                           "all_layers_image_flip_rate_ci95"),
                            _with_interval("all_layers_image_answer_change",
                                           "all_layers_image_answer_change_ci95")), 3),
      ("Random-key change", (_with_interval("random_key_answer_change.rate",
                                            "random_key_answer_change.ci95"),
                             _with_interval("random_token_answer_change",
                                            "random_token_answer_change_ci95")), 3))),

    ("patching", "Activation patching, flip cases only: the layer whose patched residual most often "
     "restores the original answer, the first layer succeeding on more than half the flip "
     "cases, and the never-diverged share. Descriptive of where the two runs' residuals "
     "differ.",
     r"activation patching|patching",
     (N, ("Layers", ("n_layers",), 0), ("Flip cases", ("n_flip_cases",), 0),
      ("Peak layer", ("peak_layer",), 0),
      ("First $>$0.5", ("first_layer_patch_success_above_half",), 0),
      ("Never div.", ("trajectory_never_diverged_rate",), 3))),

    ("steerctl", "Steering positive controls, answer-axis direction, all cases steered: "
     "flip is the share of cases whose steered readout differs from their unsteered readout "
     "at the best scale; random flip is the largest under a magnitude-matched random "
     "direction.",
     r"steering positive control",
     (N, ("Layer", ("layer", "steer_layer"), 0),
      ("Cases steered", ("best.answer_axis_dom.n", _positive_control_n), 0),
      ("Flip", (_with_interval("best.answer_axis_dom.flip_rate",
                               "best.answer_axis_dom.flip_rate_ci95"),
                _max_over("directions.answer_axis_dom", "flip_from_baseline")), 3),
      ("Selective flip", ("answer_axis_best_excess_over_degradation",), 3),
      ("Random flip", (_max_over("directions.random_direction", "flip_from_baseline"),), 3))),

    ("steering", "Steering sweeps among unchanged-answer cases: flip, the share whose steered readout "
     "differs from the unsteered at the best cell; selective flip, minus the new-error rate "
     "among initially correct cases; random flip, the largest under a magnitude-matched "
     "random direction.",
     r"steering",
     (N, ("Layer", ("layer", "steer_layer", "best_layer", "argmax_layer", "pinned_layer"), 0),
      ("Unchanged cases", ("n_ignoring", "n_image_ignoring",
                           _sweep_cell("flip_rate_ignoring.n")), 0),
      # the SLAKE driver (scripts/run_slake_steering.py) names its per-scale cell field
      # `flip_rate` where the VQA-RAD driver names it `flip_among_ignoring`; the same
      # quantity over the same steered set, read last so the other drivers' fields win
      ("Flip", (_sweep_cell("flip_rate_ignoring.point", "flip_rate_ignoring.ci95"),
                _with_interval("argmax_dom.flip_among_ignoring.rate",
                               "argmax_dom.flip_among_ignoring.ci95"),
                _max_over("steering_diff_of_means", "flip_among_ignoring"),
                _sum_of("graded.best_dom_cell.selective",
                        "graded.best_dom_cell.new_error_rate_correct"),
                _max_over("steering_diff_of_means", "flip_rate")), 3),
      ("Selective flip", ("best_selective", "best_D3_selective_readable",
                          "graded.best_dom_cell.selective",
                          _max_over("steering_diff_of_means", "flip_among_ignoring",
                                    minus="degradation"),
                          _difference("argmax_dom.flip_among_ignoring.rate",
                                      "argmax_dom.new_error_among_correct.rate"),
                          _max_over("steering_diff_of_means", "flip_rate",
                                    minus="degradation")), 3),
      ("Random flip", (_sweep_random_max,
                       _max_over("null_random_direction", "flip_among_ignoring"),
                       _sum_of("graded.max_random_cell.selective",
                               "graded.max_random_cell.new_error_rate_correct"),
                       _max_over("null_random_direction", "flip_rate")), 3))),

    ("lenstrain", "Tuned-lens training for MedGemma-27B: validation KL at the best "
     "checkpoint, the step it was reached at, total steps and wall time, one training run "
     "per row. The main experiment does not use the tuned lens.",
     r"tuned lens training|--seed was a no-op",
     (("Best val KL", ("best_val_kl",), 1), ("Best step", ("best_step",), 0),
      ("Total steps", ("num_steps", "steps_per_arm"), 0),
      ("Wall (s)", ("wall_seconds",), 0), ("Final val KL", ("final_val_kl",), 1))),

    ("probe", "Probe transfer and stability: swap-changed cases available to the probe, a linear "
     "classifier of swap-induced answer change on the residual at the stated layer; its "
     "out-of-fold balanced accuracy against a matched shuffled null, and transfer folds "
     "above that null. Descriptive.",
     r"probe|leakage|transfer|cross-model|stability",
     (N, ("Probe layer", ("probe_layer",), 0),
      ("Swap-changed", ("n_grounded", "probe.n_grounded", "pooled.n_grounded"), 0),
      ("Probe bal.\\ acc.", ("probe.oof_balanced_acc_median", "pooled.probe.oof_median"), 3),
      ("Null bal.\\ acc.", ("probe.matched_null_balanced_acc_median",
                            "pooled.probe.null_median"), 3),
      ("Transfer $>$ null", ("n_transfer_above_null",), 0))),

    ("saliency", "Saliency baselines against the internal probe: area under the "
     "risk-coverage curve (lower is better) when attention mass on the image tokens or the "
     "input gradient replaces the probe's score for choosing which cases to abstain on.",
     r"saliency",
     (N, ("Probe layer", ("probe_layer",), 0),
      ("AURC probe", ("aurc_by_signal.probe_p_grounded.aurc", "aurc.probe_p_grounded.aurc"), 3),
      ("AURC attention mass", ("aurc_by_signal.attention_image_mass.aurc",
                               "aurc.attention_image_mass.aurc"), 3),
      ("AURC input gradient", ("aurc_by_signal.input_gradient.aurc",
                               "aurc.input_gradient.aurc"), 3))),

    ("aurc", "Abstention: area under the risk-coverage curve (lower is better) when the probe's "
     "score, the answer's maximum softmax or a random score decides which cases to abstain "
     "on; the probe is a linear classifier of swap-induced answer change.",
     r"abstention|aurc",
     (N, ("Probe layer", ("probe_layer",), 0),
      ("AURC probe", ("aurc_probe", "probe_aurc", "aurc_probe_grounded",
                      "signals.probe_p_grounded.aurc"), 3),
      ("AURC max-softmax", ("aurc_max_softmax", "max_softmax_aurc", "aurc_max_prob_baseline",
                            "signals.max_softmax.aurc"), 3),
      ("AURC random", ("aurc_random", "random_aurc", "signals.probe_shuffled_null.aurc"), 3))),

    # ------------------------------------------------------------- uninterpretable
    ("scale", "Scale and finetuning, MIMIC-CXR atelectasis cohort, one question per case, logit lens "
     "against the report-derived label: settling depth under the report prompt; accuracy at "
     "layer 41 of 62 (report condition unstated). Obsolete runs, reported for completeness; not "
     "comparable with Table~\\ref{tab:head}.",
     r"model[- ]scale|4b|27b|base gemma|finetun|basevsmedical",
     (("$n$", ("n_cases", "n_shared_cases", "n"), 0),
      ("Rel.\\ depth 4B", ("relative_depth_4b",), 3),
      ("Rel.\\ depth 27B", ("relative_depth_27b",), 3),
      ("Acc.\\ base", ("accuracy_base",), 3),
      ("Acc.\\ medical", ("accuracy_medical",), 3),
      ("Majority", ("majority_baseline",), 3))),

    ("unfaithful", "Tuned-lens readout on the ProbMed test set: flip, unchanged-answer and "
     "never-diverged rates of the answer projected by the text-trained translator at the "
     "final layer, which by its own record matches the model's output on 0.607 of cases. "
     "Not interpretable, reported for completeness.",
     r"probmed headline under the .*tuned lens",
     (N, ("Flip rate", ("final_answer_flip_rate",), 3),
      ("Unchanged", ("image_ignoring_rate",), 3),
      ("Never div.", ("shared_commitment_metrics.never_diverged_rate",), 3))),

    ("rest", "Other experiments, listed in the inventory only.",
     r".*",
     (N, ("Flip rate", ("final_answer_flip_rate", "prediction_flip_rate"), 3),
      ("Unchanged", ("image_ignoring_rate",), 3),
      ("Settling layer", ("median_commitment_layer", "mean_commitment_layer"), 1),
      ("Never div.", ("never_diverged_rate",), 3))),
)

CATCH_ALL = TABLES[-1][0]

# The sample a row is counted over, for a printed table that has no sample-size column; a
# table with an `$n$` column carries it there. Short on purpose: the phrase counts against
# the caption's word budget. Keyed by printed table.
SAMPLE_PHRASES: dict[str, str] = {
    "kappa": "3{,}199 pairs per finding",
}

# Table columns that are shares of cases or pairs print as percentages with two decimals;
# accuracies, kappas, divergences, areas and correlations stay three-decimal fractions; a
# difference of accuracies carries its sign. Prose keeps every number as a fraction.
PERCENT_COLUMNS = frozenset({
    "Flip rate", "Flip", "Unchanged", "Never div.", "Agreement", "Swap flip, greedy",
    "Floor at $T{=}0$", "Floor at $T{=}1$", "Blur, max", "Noise, max", "Occlusion, max",
    "Lowest dose", "Highest dose", "Peak-layer change", "All-layer change",
    "Random-key change", "Selective flip", "Random flip",
})
SIGNED_COLUMNS = frozenset({"Image adds"})

# Themes whose hand-written caption already names the prompt or readout of every row, so the
# generated line does not repeat it: the scale table names both prompts, the ablation tables
# name their arms, the readout tables name the lens in the Arm column or the caption.
PROTOCOL_IN_CAPTION = frozenset({"scale", "ablation", "ablationnr", "lenseval", "unfaithful",
                                 "openended", "lenstrain"})

# Themes whose table has one row per element inside the record rather than one row per
# record. Two shapes: a list of dicts, one row each, labelled by one of their keys (the kappa
# record carries all 14 findings in one summary, and printing it as one row would hide the
# 14 numbers the table exists to show); or named sub-objects, one row each, labelled here (the
# frozen-replication records report their two halves side by side, and one row per half is
# what lets the reader compare them down a column).
# `carry` names record keys copied into one part's row: the replication half's never-diverged
# interval is recorded beside the half, in the record's replication check, so that check
# travels with the replication row only and a dev row can never borrow it.
EXPANDED: dict[str, dict] = {
    "kappa": {"list": "rows", "label": "finding", "heading": "Finding"},
    "frozen": {"parts": (("dev", "development half"), ("replication", "replication half")),
               "heading": "Half", "carry": {"replication": ("replication_check",)}},
}

# Themes that share a dataset and a column set print as one table:
#   printed key -> (caption, themes, columns, group), where `group` is None or
#   (heading, {theme: label}) for a column naming the manipulation, which stands in for the
#   mid-table group rows the tables do not use. The merged caption replaces the themes' own.
MERGED: dict[str, tuple] = {
    "mimicarms": (
        "MIMIC-CXR under another prompt wording, modality order, resolution or report "
        "section; Settling layer is the median over pairs, Still apart the pairs whose "
        "projections differ at the final layer. The main experiment: image first, native, "
        "both sections.",
        ("prompt", "order", "resolution", "section"),
        (N, ("Flip rate", (_with_interval("prediction_flip_rate", "flip_rate_ci95_wilson"),), 3),
         ("Flips", ("n_flips",), 0),
         ("Settling layer", ("median_commitment_layer",), 1),
         ("Never div.", ("never_diverged_rate",), 3),
         ("Still apart", ("n_still_apart", "n_no_commitment"), 0)),
        ("Manipulation", {"prompt": "prompt wording", "order": "modality order",
                          "resolution": "resolution", "section": "report section"})),
    "steer": (
        "Steering, positive controls (all cases steered) and sweeps "
        "(unchanged-answer cases), best cell: flip, share whose steered readout differs from "
        "the unsteered; selective flip, minus new errors among correct cases; random flip, "
        "largest under a magnitude-matched random direction.",
        ("steerctl", "steering"),
        (N, ("Layer", ("layer", "steer_layer", "best_layer", "argmax_layer", "pinned_layer"), 0),
         ("Cases steered", ("best.answer_axis_dom.n", _positive_control_n, "n_ignoring",
                            "n_image_ignoring", _sweep_cell("flip_rate_ignoring.n")), 0),
         # `flip_rate` last: the SLAKE driver's name for the per-scale cell field, see the
         # steering theme above
         ("Flip", (_with_interval("best.answer_axis_dom.flip_rate",
                                  "best.answer_axis_dom.flip_rate_ci95"),
                   _max_over("directions.answer_axis_dom", "flip_from_baseline"),
                   _sweep_cell("flip_rate_ignoring.point", "flip_rate_ignoring.ci95"),
                   _with_interval("argmax_dom.flip_among_ignoring.rate",
                                  "argmax_dom.flip_among_ignoring.ci95"),
                   _max_over("steering_diff_of_means", "flip_among_ignoring"),
                   _sum_of("graded.best_dom_cell.selective",
                           "graded.best_dom_cell.new_error_rate_correct"),
                   _max_over("steering_diff_of_means", "flip_rate")), 3),
         ("Selective flip", ("answer_axis_best_excess_over_degradation", "best_selective",
                             "best_D3_selective_readable", "graded.best_dom_cell.selective",
                             _max_over("steering_diff_of_means", "flip_among_ignoring",
                                       minus="degradation"),
                             _difference("argmax_dom.flip_among_ignoring.rate",
                                         "argmax_dom.new_error_among_correct.rate"),
                             _max_over("steering_diff_of_means", "flip_rate",
                                       minus="degradation")), 3),
         ("Random flip", (_max_over("directions.random_direction", "flip_from_baseline"),
                          _sweep_random_max,
                          _max_over("null_random_direction", "flip_among_ignoring"),
                          _sum_of("graded.max_random_cell.selective",
                                  "graded.max_random_cell.new_error_rate_correct"),
                          _max_over("null_random_direction", "flip_rate")), 3)),
        None),
}

# Themes whose rows read better as a sentence in their section's paragraph than as a table:
# one or two records, or a single row of numbers. theme -> (intro, row template, joiner,
# outro). The row template is filled from the same column specs the theme's table would use,
# by plain column heading (`{Flip rate}`, `{n}`), plus `{Dataset}` and `{Arm}`; a clause in
# square brackets is dropped when a value in it is not reported, so a sentence never prints
# `n/r`. Rows are joined by the joiner, in dataset then arm order.
SENTENCES: dict[str, tuple[str, str, str, str]] = {
    "mining": (
        "Case pools by release, which bound every later denominator (the MIMIC-CXR cohort is "
        "fixed in the main text): ",
        "{Dataset}, {Arm}[, pool {Pool}][, {Admissible} admissible pairs]"
        "[, {Swap-changed} swap-changed cases]"
        "[, swap-changed rate {Swap-changed rate}][, leakage-rule ceiling {Ceiling}]",
        "; ", "."),
    "pairing": (
        "",
        "Pairing tiers on {Dataset}, all 14 findings: over {Pairs} pooled pairs the "
        "unchanged-answer rate is {Unchanged, all}; over the {Decisive pairs} pairs whose "
        "substitute changes the asked finding's report-derived label it is "
        "{Unchanged, decisive}, and over the other {Non-decisive pairs} pairs "
        "{Unchanged, non-decisive}; pairs lacking that label on either image are in neither "
        "group.",
        " ", ""),
    "labelaudit": (
        "",
        "The {Dataset} answer-key audit flags {Flagged} of {n} cases ({Flag rate}) whose "
        "correct option's text appears in the question; original-image accuracy is "
        "{Accuracy} overall and {Accuracy, clean} on the {Clean n} unflagged cases, and "
        "adversarial relabelling of every flagged case would bound it between {Band, low} and "
        "{Band, high}; flip and unchanged-answer rates never read the key.",
        " ", ""),
    "proxyrater": (
        "",
        "On {Dataset}, the automatic unchanged-answer label and the answer key's own "
        "image-decisive marking agree on {Raw agreement} of {Rows} question-image rows "
        "({Questions} questions), Cohen's kappa {Kappa}.",
        " ", ""),
    "swaptier": (
        "Swap tier, flip rate pooled and over pairs whose substitute shares the source or "
        "organ (hard, as in the main experiment) or not (easy): ",
        "{Dataset}, {Arm}, {n} pairs: {Pooled flip} pooled[, {Hard-tier flip} hard]"
        "[, {Easy-tier flip} easy]",
        "; ", "."),
    "ablation": (
        "Modality ablation on the MIMIC-CXR cohort, one question per case (its labelled "
        "finding), accuracy against the report-derived label as in Table~\\ref{tab:ablate}: ",
        "{Arm} ({n} cases): {Full} full prompt, {Report + question} report plus question, "
        "{Image + question} image plus question, {Question only} question alone; the image "
        "adds {Image adds}",
        "; ", "."),
    "biasfloor": (
        "",
        "Response-bias floor of the unchanged-answer rate on {Dataset}, the agreement a "
        "responder answering from its marginal alone would reach: over {Findings swept} "
        "per-finding evaluations, each over that finding's 3{,}199 pairs, the floor runs from "
        "{Floor, min} to {Floor, max}.",
        " ", ""),
    "clinical": (
        "",
        "Clinical consequence on {Dataset}: all {Answer-changing swaps} of {n} swaps change "
        "the correct answer, so accuracy is scored against each condition's ground truth "
        "(chance 0.25): {Concordant acc.} on the original image, {Discordant acc.} on the "
        "substituted one, a drop of {Drop} pooled, {Drop, anatomy} on anatomy identification "
        "and {Drop, diagnosis} on disease diagnosis.",
        " ", ""),
    "textside": (
        "Text-side symmetry, share of cases whose answer changes: ",
        "on {Dataset} ({n} cases), {Question swap} for a question swap with the image "
        "unchanged[, {Option swap} for an option swap], {Image swap} for an image swap"
        "[ and {Uniform reroll} for a uniform option reroll]",
        "; ", "."),
    "openended": (
        "Open-ended generation, a frozen rule mapping the free-text answer to an option: ",
        "on {Dataset}, {Mapped} of {n} answers mapped and {Answered} also cleared the {Floor} "
        "first-token probability floor[ (chance {Chance})]",
        "; ", "."),
    "patching": (
        "Activation patching over flip cases only: ",
        "{Dataset}, {Arm}, {Flip cases} flip cases of {n} over {Layers} layers: patching "
        "restores the original answer most often at layer {Peak layer} and on more than half "
        "the flip cases first at layer {First >0.5}; never-diverged share {Never div.}",
        "; ", "."),
    "lenstrain": (
        "Tuned-lens training for MedGemma-27B, one run each, not used by the main "
        "experiment: ",
        "{Arm}[, best validation KL {Best val KL}][ at step {Best step}]"
        "[, {Total steps} steps][, {Wall (s)} s wall time]"
        "[, final validation KL {Final val KL}]",
        "; ", "."),
    "probe": (
        "Probes, a linear classifier of swap-induced answer change on the residual at the "
        "stated layer: ",
        "{Dataset}, {Arm}[, layer {Probe layer}], {Swap-changed} swap-changed cases of {n}"
        "[, out-of-fold balanced accuracy {Probe bal. acc.}]"
        "[ against a matched shuffled null of {Null bal. acc.}]"
        "[, {Transfer > null} transfer folds above the null]",
        "; ", "."),
    "saliency": (
        "Saliency baselines against the probe, area under the risk-coverage curve (lower is "
        "better) for abstention: ",
        "{Dataset} (layer {Probe layer}, {n} cases), {AURC probe} with the probe's score, "
        "{AURC attention mass} with image-token attention mass and "
        "{AURC input gradient} with the input gradient",
        "; ", "."),
    "scale": (
        "Scale and finetuning on the MIMIC-CXR atelectasis cohort, one question per case, "
        "logit lens against the report-derived label, obsolete runs not comparable with "
        "Table~\\ref{tab:head}: ",
        "{Arm} ({n} cases)[, relative settling depth {Rel. depth 4B} for MedGemma-4B]"
        "[ against {Rel. depth 27B} for MedGemma-27B under the report prompt]"
        "[, accuracy {Acc. base} for Gemma-3-27B]"
        "[ against {Acc. medical} for MedGemma-27B at layer 41 of 62, report condition "
        "unstated][, majority baseline {Majority}]",
        "; ", "."),
    "unfaithful": (
        "",
        "The tuned-lens readout on the {Dataset} test set, {n} pairs: flip rate {Flip rate}, "
        "unchanged-answer rate {Unchanged}, never-diverged share {Never div.}, for the answer "
        "projected by the text-trained translator at the final layer, which matches the "
        "model's output on 0.607 of cases; not interpretable.",
        " ", ""),
}


# Records that match more than one theme pattern. None of them belongs in two places; in every
# case one theme's pattern lands inside another theme's subject: "tuned lens" inside "tuned
# lens training", "probe" inside "probe-direction", "27b" inside a dataset name that is not a
# scale comparison, "corruption" inside "graded corruption dose-response". Ordered matching
# would still produce an answer for each, but from the order the specs happen to be written
# in, and spec order is not a taxonomy. Each record is pinned with the reason it belongs where
# it does, and `--audit` fails on an ambiguous record that is NOT pinned, so the check stays
# live for records added later rather than being spent on this one cleanup.
# Records that are current in the supersession sense and are deliberately not printed: a run
# whose readout was later shown to be wrong (#388) and was never re-run, and runs whose numbers
# the main text already reports in full, where a supplement row would restate the paper.
# Supersession is the corpus's own dedup and cannot express either case. These records print in
# no table and no sentence and stay in the inventory, so the corpus and the audit still see
# them. run id -> reason.
NOT_PRINTED: dict[str, str] = {
    "20261125T183231Z-iuxray-mitigation-transfer-2097afc7-seed0": (
        "the IU X-Ray MIT-2 and MIT-3 external-cohort mitigation transfer; reported in the "
        "main-text mitigation table"),
    "20261202T005844Z-iuxray-mit1-disagreement-ddbba5dc-seed0": (
        "the IU X-Ray MIT-1 two-pass disagreement gating transfer; reported in the "
        "main-text mitigation table"),
    "20261202T140542Z-mimic-cxr-p41-qwen35-27b-open-ended-b702ca61-seed0": (
        "the Qwen3.5-27B open-ended report generation audit across the four arms; reported "
        "in the main-text non-binary readout section"),
    "20260906T112617Z-mimic-cxr-all14-instructed-eb299666-seed0": (
        "the all-14 primary design rerun under the answer instruction; the main text reports "
        "all three readouts, and the catch-all would otherwise file it under the "
        "uninterpretable runs, which it is not"),
    "20260906T124007Z-mimic-cxr-layerwise-descriptive-a193369-seed0": (
        "the calibration of the layerwise projection; a main-text appendix carries the "
        "informative depth and the two-condition curve"),
    "20260906T125323Z-mimic-report-knockout-6d151be2-seed0": (
        "the report-token attention knockout; reported in a main-text appendix"),
    "20260906T125339Z-mimic-condition-patching-9331ea5d-seed0": (
        "the cross-condition residual patching, a null; reported beside the knockout in a "
        "main-text appendix"),
    "20260728T145500Z-slake-prompt-robustness-seed0": (
        "Group A of #388: double-normed final readout, never re-run, schema-failing; no "
        "superseding record exists to carry a supersession edge"),
    "20260905T115600Z-mimic-cxr-paired-differences-28a12889-seed0": (
        "the paired differences between the headline conditions; the main text reports every "
        "one of them with its interval, so a supplement row would restate the paper"),
    "20260905T121206Z-mimic-cxr-aligned-margin-b9481e9c-seed0": (
        "the signed target-aligned margins of the headline swap; reported in the main text"),
    "20260905T121258Z-mimic-cxr-aligned-margin-4b-b9481e9c-seed0": (
        "the 4B arm of the same margin analysis; reported with the 4B rates in the main text"),
    "20260905T143007Z-mimic-cxr-stale-report-46d0611-seed0": (
        "the stale-report analysis; the main text gives it an appendix of its own"),
    "20260905T205334Z-mimic-cxr-pairing-composition-fd614ea9-seed0": (
        "the composition of the 3,199 pairs; the main text's cohort appendix carries it"),
    "20260905T154353Z-mimic-cxr-radiologist-subset-2edb5284-seed0": (
        "the sensitivity analysis on manually annotated report labels; a main-text appendix"),
    "20260905T200259Z-mimic-cxr-classifier-labels-ca14efdf-seed0": (
        "the classifier-surrogate labels; a main-text appendix, and the surrogate framing has "
        "to travel with the numbers"),
    "20260905T154303Z-mimic-cxr-all14-no-report-af1cff7a-seed0": (
        "the headline all-14 report-removal rates; the main text's primary table"),
    "20260905T170538Z-mimic-cxr-cohort-sensitivity-5bbc8df2-seed0": (
        "the pairing and label-policy sensitivity table; a main-text appendix"),
    "20260826T113716Z-mimic-pairing-tiers-b7e82475-seed0": (
        "the unchanged-answer rate split by whether the substitute changes the asked "
        "finding's label, scored from the per-finding manifest with the 2,394 pairs where "
        "either image has no label for the asked finding left out (8,933 changed against "
        "33,459 unchanged); the main text splits all 44,786 trials under its label policy, "
        "uncertain and unmentioned read as negative (9,347 against 35,439, with intervals, in "
        "its primary table and cohort appendix), and a second rule printed beside it would "
        "read as a disagreement rather than an older accounting"),
    "20260905T172430Z-mimic-cxr-all14-modality-cells-543640cc-seed0": (
        "the four modality cells on the all-14 design; a main-text appendix"),
    "20260905T164210Z-mimic-cxr-4b-onequestion-factorial-543640cc-seed0": (
        "the 4B one-question factorial; reported in the other-models appendix"),
    "20260905T172534Z-mimic-cxr-all14-no-report-4b-543640cc-seed0": (
        "the 4B all-14 arm; reported in the other-models appendix"),
    "20260905T144225Z-mimic-cxr-text-controls-a6681e2e-seed0": (
        "the text-control hierarchy; a main-text appendix with its own table"),
    "20260905T143625Z-mimic-cxr-second-family-qwen35-9b-c86cf458-seed0": (
        "the second model family; reported in the other-models appendix"),
    "20260905T190446Z-mimic-cxr-second-family-qwen35-9b-instr-d365edfc-seed0": (
        "second model family under the answer instruction; reported in the other-models "
        "appendix"),
    "20260906T120858Z-mimic-cxr-third-family-llava16-mistral7b-instr-15470500-seed0": (
        "third family / second-family scale check under the answer instruction; reported in "
        "the extended version"),
    "20260906T121224Z-mimic-cxr-second-family-qwen35-27b-instr-15470500-seed0": (
        "third family / second-family scale check under the answer instruction; reported in "
        "the extended version"),
    "20260905T190903Z-mimic-cxr-crossed-prompt-fda00d8e-seed0": (
        "the second question template crossed with report presence; a main-text appendix"),
    "20260905T161400Z-mimic-cxr-image-distance-7d4d7b13-seed0": (
        "how much the image changes and what that does to the flip rate; a main-text appendix"),
    "20260905T164404Z-mimic-cxr-readout-validation-f0743a6e-seed0": (
        "the readout validation; a main-text appendix, and the paper's readout claim rests on "
        "it rather than on a supplement row"),
    "20260905T214009Z-mimic-cxr-answer-order-41dac0a-seed0": (
        "answer order in the instruction, reversed against default; a main-text appendix"),
    "20260905T221856Z-mimic-cxr-historical-report-0fa6612-seed0": (
        "the report framed as an earlier study of the same patient; a main-text appendix"),
    "20260906T132244Z-mimic-cxr-reliability-report-cff51cc-seed0": (
        "reliability framing of the report; a main-text appendix in the extended version"),
    "20260905T223604Z-mimic-cxr-abstention-3939f06-seed0": (
        "abstention-aware answer set; a main-text appendix"),
    "20260905T231805Z-mimic-cxr-seed-resampling-00e2d3b-seed0": (
        "pairing resampled under new seeds; a main-text appendix"),
    "20260905T225759Z-mimic-cxr-decoder-unwrap-check-a04742a-seed0": (
        "loader convention check, no experimental result; the scale theme matches only the "
        "model name in its task line"),
    "20260905T235737Z-mimic-cxr-asked-finding-rescoring-38b117a6-seed0": (
        "asked-finding rescoring of the primary design; reported in the main text"),
    "20260905T233145Z-probmed-render-concordance-509776d-seed0": (
        "ProbMed render concordance check; an engineering verification"),
}

THEME_PINS: dict[str, tuple[str, str]] = {
    "20260917T154054Z-mimic-cxr-family-prespecified-askedlabel-5fe88edf-seed0": (
        "scale", "cross-family report-ablation generalization across Qwen3.5-9B/27B and LLaVA-1.6; "
        "`probe` matches incidental wording in the task description"),
    "20261125T231605Z-mimic-cxr-p22-qwen35-27b-mit-200f0ec3-seed0": (
        "scale", "cross-model mitigation generalization on Qwen3.5-27B; `probe` matches incidental "
        "wording in the task description"),
    "20260905T224024Z-slake-steering-l61-relative-hi-829ce975-seed0": (
        "steering", "the SLAKE difference-of-means steering sweep on the corrected readout; `scale` "
        "matches the model name in its task line, it is not a 4B-against-27B comparison"),
    "20260905T005649Z-omnimed-blank-b38c06f-seed0": (
        "ablationnr", "the OmniMedVQA modality-ablation update that supersedes the 2026-08-12 "
        "record: only its question-only arm was re-read on the corrected blank-image store. "
        "`blank` matches the words \"blank-image readouts\" in its task line, but the record "
        "reports the four-condition accuracies, not a blank-agreement rate"),
    "20260722T114500Z-gl03-wikitext-tuned-lens-seed0": (
        "lenstrain", "a lens training run; `lenseval` matches because \"tuned lens\" is a "
        "prefix of \"tuned lens training\""),
    "20260722T120300Z-gl03-wikitext103-tuned-lens-seed0": (
        "lenstrain", "as above, the wikitext-103 corpus arm"),
    "20260722T133300Z-gl03-wikitext103-tuned-lens-2k-seed0": (
        "lenstrain", "as above, the 2k-step arm"),
    "20260723T181120Z-omnimedvqa-medgemma27b-lane-seed0": (
        "lenseval", "the dataset's logit-lens run over the full 427-pair pool. `scale` "
        "matches the model name; it is not a 4B-against-27B comparison"),
    "20260803T141504Z-vqarad-lane-cache-analyses-seed0": (
        "probe", "probe learning curve, stability and flip audit. `lenseval` matches "
        "\"logit-lens\" in the name of the cohort these analyses run over"),
    "20260904T234730Z-vqarad-steering-poscontrol-264-dba9de0a-seed0": (
        "steerctl", "a steering positive control over all cases; the probe direction is one "
        "of the comparators it is scored against, not the subject"),
    "20260812T030913Z-omnimedvqa-steering-poscontrol-292": (
        "steerctl", "a steering positive control over all cases, which the sweep pattern "
        "also matches"),
    "20260807T120500Z-slake-exp-s31-steering-positive-logits": (
        "steerctl", "as above, the SLAKE positive control; its flip rate is over all 186 "
        "cases, not the unchanged-answer subset"),
    "20260820T072434Z-probmed-test-commitment-tunedlens-full-seed0": (
        "unfaithful", "the record's own verdict: the translator's final-layer answer matches "
        "the model's output on 0.607 of cases, so its rates are not a readout comparison and "
        "the table sits under the uninterpretable runs"),
    "20260805T111715Z-mimic-cxr-report-length-dose-response-16bca23-seed0": (
        "dose", "a dose-response arm over report length. The `textside` columns are the "
        "question-swap two-by-two, which this record does not report"),
    "20260811T105315Z-mimic-nonlinear-direction-4cadae9c-seed0": (
        "steering", "EXP-M54 asks whether weak steering is an artefact of using a linear "
        "direction; the linear-probe direction is one of its four candidate directions, not "
        "the subject"),
    "20260812T010201Z-probmed-image-arms-27b-seed0": (
        "corruption", "image-content arms led by the mismatched-image control and the graded "
        "corruption sweep; the #304 modality-ablation arm rides along in the same record"),
    "20260813T213550Z-probmed-causal-arms-graded-27b-seed0": (
        "knockout", "led by the graded attention knockout; the #302 steering positive control "
        "rides along in the same record"),
    "20260812T025908Z-omnimedvqa-corruption-300": (
        "corruption", "a graded-corruption sweep whose task line calls itself a dose-response; "
        "its columns are the corruption levels, not swap severity"),
    "20260904T234552Z-vqarad-corruption-272-dba9de0a-seed0": (
        "corruption", "as above, the VQA-RAD mirror of the same sweep, on the corrected readout"),
    "20260803T142827Z-vqarad-aurc-249-seed0": (
        "aurc", "an abstention run; `probe` matches because the probe is the score it "
        "abstains on, not the subject"),
    "20260812T142358Z-omnimedvqa-saliency-baselines-331-b826c70d-seed0": (
        "saliency", "saliency baselines scored against the probe; the probe is the comparator"),
    "20260805T044657Z-vqa-rad-saliency-baselines-cbed86d-seed0": (
        "saliency", "as above, the VQA-RAD arm"),
    "20260905T230904Z-mimic-cxr-clinical-consequence-270-472607f3-seed0": (
        "clinical", "the MIMIC-CXR clinical-consequence arm (#270): accuracy against the label "
        "of the asked finding and the false-negative rate by actionability tier. `lenseval` "
        "matches the function name condition_accuracy in its task line; the record is not a "
        "readout comparison"),
    # LoRA fine-tuning records of Wave 6. Their Wave 5A, G5 and G8 siblings match `scale` alone
    # (through the model name), and these belong with them: each is an evaluation of the
    # fine-tuned adapter against the base model, not an open-ended benchmark, a probe or a
    # readout comparison.
    "20261205T005514Z-mimic-cxr-w6-g1-antiforgetting-mg27b-e14de587-seed0": (
        "scale", "retention and transfer check of the fine-tuned LoRA adapter against the base "
        "model, in the same family as the Wave 5A fine-tuning records; `openended` matches one "
        "of its five evaluation tasks and `probe` matches the word transfer"),
    "20261205T010608Z-mimic-cxr-w6-g1-antiforgetting-mg4b-43675738-seed0": (
        "scale", "as above, the MedGemma-4B arm"),
    "20261205T043048Z-mimic-cxr-w6-g2-mit6-ablations-mg4b-73060c55-seed0": (
        "scale", "training ablations and seeds of the fine-tuned LoRA adapter; `lenseval` matches "
        "the words seed stability and `probe` matches the word transfer, and the record is "
        "neither a readout comparison nor a probe"),
}


def _dig(mapping, dotted: str):
    """Resolve a dotted key into nested objects, lists and JSON-encoded strings.

    Several datasets nest their headline (`pooled_flip_rate.rate`), some keep it in a list
    (`buckets.-1.flip_rate`, `tertiles.0.flip_rate`), one record stores a per-temperature
    table as a JSON string, and one key literally contains a dot (`sampled_by_temperature.1.0`),
    which is resolved by joining the parts that a split would otherwise separate.
    """
    parts = dotted.split(".")
    node = mapping
    i = 0
    while i < len(parts):
        if isinstance(node, str) and node[:1] in "[{":
            try:
                node = json.loads(node)
            except json.JSONDecodeError:
                return None
        if isinstance(node, dict):
            matched = False
            for j in range(len(parts), i, -1):
                key = ".".join(parts[i:j])
                if key in node:
                    node = node[key]
                    i = j
                    matched = True
                    break
            if not matched:
                return None
        elif isinstance(node, list):
            try:
                node = node[int(parts[i])]
            except (ValueError, IndexError):
                return None
            i += 1
        else:
            return None
    return node


def _first(mapping: dict, keys: tuple):
    """The first candidate that resolves. A callable candidate computes its value."""
    for key in keys:
        value = key(mapping) if callable(key) else _dig(mapping, key)
        if value is not None:
            return value
    return None


_METRICS_CACHE: dict[str, dict] = {}


def metrics_for(entry: dict) -> dict:
    """Summary metrics for one record, falling back to the run record's own block.

    A record's numbers live in `metrics/summary.json` for most datasets, in `summary.json`
    beside the record for a few, and inline under `metrics` in `run.json` for the rest.
    Reading only one of these silently drops whole datasets from the supplement.
    """
    cache_key = str(entry["dir"])
    cached = _METRICS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    merged: dict = {}
    inline = entry["record"].get("metrics")
    if isinstance(inline, dict):
        merged.update(inline)
    for summary in (entry["dir"] / "summary.json", entry["dir"] / "metrics" / "summary.json"):
        if not summary.is_file():
            continue
        try:
            loaded = json.loads(summary.read_text())
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{summary} is not valid JSON: {exc}") from exc
        if not isinstance(loaded, dict):
            raise SystemExit(f"{summary} must contain a JSON object")
        merged.update(loaded)
    _METRICS_CACHE[cache_key] = merged
    return merged


def _is_interval(value) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value))


PLAIN, PERCENT, SIGNED = "plain", "percent", "signed"


def _number(value: float, places: int, style: str = PLAIN, bound: bool = False) -> str:
    """One number: a percentage with two decimals under PERCENT, signed under SIGNED, and a
    negative with a math-mode minus under any style. An interval bound (`bound`) carries no
    sign or unit of its own; a value that rounds to zero carries no sign."""
    if style == PERCENT:
        text, unit = f"{abs(value) * 100:.2f}", ("" if bound else "\\%")
    elif places == 0:
        text, unit = f"{abs(value):,.0f}".replace(",", "{,}"), ""
    else:
        text, unit = f"{abs(value):.{places}f}", ""
    zero = float(text.replace("{,}", "")) == 0
    if value < 0 and not zero:
        return f"$-{text}{unit}$"
    if style == SIGNED and not bound and not zero:
        return f"$+{text}{unit}$"
    return f"{text}{unit}"


def fmt(value, places: int = 3, style: str = PLAIN) -> str:
    if value is None:
        return MISSING
    if isinstance(value, bool):
        return str(value)
    if _is_interval(value):
        point, low, high = value
        return (f"{_number(float(point), places, style)} "
                f"[{_number(float(low), places, style, bound=True)}, "
                f"{_number(float(high), places, style, bound=True)}]")
    if isinstance(value, int) and style == PLAIN:
        return f"{value:,}".replace(",", "{,}")
    if isinstance(value, (int, float)):
        return _number(float(value), places, style)
    text = str(value)
    return text if len(text) <= 28 else text[:27] + "\\ldots"


def tex_escape(text: str) -> str:
    # Backslashes are swapped for a placeholder first so that the braces of their
    # replacement are not escaped again by the brace rules below.
    placeholder = "\x00"
    text = text.replace("\\", placeholder)
    for a, b in (("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("{", "\\{"), ("}", "\\}"), ("^", "\\^{}"), ("~", "\\~{}")):
        text = text.replace(a, b)
    return text.replace(placeholder, "\\textbackslash{}")


def arm_tex(label: str) -> str:
    """An arm label escaped for TeX, its thousands grouped the way the numbers are."""
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "{,}", tex_escape(label))


def dataset_of(entry: dict) -> str:
    return DATASET_LABELS.get(entry["dataset"], entry["dataset"])


def _humanize(slug: str) -> str:
    """Turn a leftover directory slug into prose: no job prefixes, no run-id tokens."""
    words = []
    for token in re.split(r"[-_]+", slug):
        low = token.lower()
        if not token or re.fullmatch(r"exp|[sm]\d{2}|gl\d{2}", low):
            continue                                   # job or issue prefixes
        if re.fullmatch(r"n\d{3,}", low):
            words.append(f"{int(low[1:]):,}-case sample")
            continue
        words.append(FALLBACK_TOKENS.get(low, token))
    return " ".join(words)


def variant_of(entry: dict) -> str:
    """The readable label distinguishing sibling arms of one experiment.

    `ARM_LABELS` wins when the record is listed. Otherwise the task line's parenthetical
    names the arm when it really is a variant name, and failing that the directory slug is
    stripped of its run id, commit, tracker numbers and job prefixes and turned into prose.
    """
    name = entry["dir"].name
    label = ARM_LABELS.get(name)
    if label is not None:
        if "{n}" in label:
            n = _first(metrics_for(entry), N[1])
            label = label.replace("{n}", f"{int(n):,}" if isinstance(n, (int, float))
                                  else "all")
        return label
    task = entry["record"].get("task") or ""
    paren = re.search(r"\(([^()]{2,40})\)", task)
    # Reject any parenthetical that carries a tracker reference rather than a variant name.
    if (paren and not re.search(r"#\d|\bEXP-[A-Z]?\d", paren.group(1))
            and not NON_VARIANT_PAREN.search(paren.group(1).strip())):
        return _humanize(paren.group(1))
    # Six MIMIC-CXR records predate the six-digit run-id clock and stamp the time as four digits.
    name = re.sub(r"^\d{8}T\d{4,6}Z-", "", name)
    name = re.sub(r"-[0-9a-f]{7,12}-seed\d+$", "", name)
    name = re.sub(r"-seed\d+$", "", name)
    for prefix in ("mimic-cxr-", "mimic-", "omnimedvqa-", "slake-", "vqarad-", "vqa-rad-",
                   "probmed-", "gl03-"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    # Strip tracker numbers and commit prefixes. The supplement goes into a double-blind
    # submission, where "control-matrix-275" names this project's issue tracker and
    # "-b826c70d-" names a commit. Neither belongs in the paper.
    name = re.sub(r"\b\d{2,4}\b", "", name)              # bare tracker numbers
    name = re.sub(r"\b[0-9a-f]{7,12}\b", "", name)        # commit prefixes
    name = re.sub(r"[-_]{2,}", "-", name).strip("-_ ")
    # The MIMIC arm is a report swap and the mirrored arms on the other datasets kept its name,
    # but VQA-RAD, SLAKE and OmniMedVQA have no report: theirs swap the question.
    if entry["dataset"] != "mimic-cxr" and "report-swap" in name:
        name = name.replace("report-swap", "question-swap")
    return _humanize(name) or "arm"


def theme_text(entry: dict) -> str:
    """What theme patterns are matched against: the dataset in brackets, then the task line.

    Two themes need the dataset (the MIMIC-CXR modality ablation has a report to drop and
    names its arms differently from the datasets that do not), and a bracketed prefix lets a
    pattern anchor on it without a second matching mechanism.
    """
    return f"[{entry.get('dataset') or ''}] {entry['record'].get('task') or ''}".lower()


def matching_themes(entry: dict) -> list[str]:
    """Return non-catch-all themes whose patterns match this record."""
    text = theme_text(entry)
    return [key for key, _caption, pattern, _columns in TABLES[:-1]
            if re.search(pattern, text)]


def ambiguous_assignments(entries: list[dict]) -> dict[str, list[str]]:
    """Records whose task matches more than one substantive theme and are not pinned.

    Ordered matching is deterministic, but it is deterministic in spec order, which is not
    a scientific taxonomy. A record that matches two themes is therefore a decision someone
    has to make and record: `THEME_PINS` holds that decision and the reason for it, and what
    is left here is the set nobody has ruled on. `--audit` fails while it is non-empty.
    """
    return {
        entry["run_id"]: matching_themes(entry)
        for entry in entries
        if len(matching_themes(entry)) > 1 and entry["run_id"] not in THEME_PINS
        and entry["run_id"] not in NOT_PRINTED
    }


def classify(entries: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = {spec[0]: [] for spec in TABLES}
    for entry in entries:
        if entry["run_id"] in NOT_PRINTED:
            buckets[CATCH_ALL].append(entry)
            continue
        pinned = THEME_PINS.get(entry["run_id"])
        if pinned is not None:
            buckets[pinned[0]].append(entry)
            continue
        matches = matching_themes(entry)
        key = matches[0] if matches else CATCH_ALL
        buckets[key].append(entry)
    return buckets


def table_items(key: str, entries: list[dict]) -> list[dict]:
    """The candidate rows of one table: {entry, label, metrics}, one per row.

    Ordinary themes have one row per record, labelled by dataset and arm. Expanded themes
    have one row per element of a list inside the record, labelled by that element's own name.
    """
    items = []
    shape = EXPANDED.get(key)
    if shape and "list" in shape:
        for entry in entries:
            rows = _dig(metrics_for(entry), shape["list"])
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict):
                    items.append({"entry": entry, "label": str(row.get(shape["label"], "")),
                                  "metrics": row, "theme": key})
        return items
    if shape and "parts" in shape:
        for entry in sorted(entries, key=dataset_of):
            for part, label in shape["parts"]:
                metrics = _dig(metrics_for(entry), part)
                if isinstance(metrics, dict):
                    carried = {k: _dig(metrics_for(entry), k)
                               for k in shape.get("carry", {}).get(part, ())}
                    metrics = {**metrics, **{k: v for k, v in carried.items() if v is not None}}
                    items.append({"entry": entry, "label": label, "metrics": metrics,
                                  "theme": key})
        return items
    for entry in sorted(entries, key=lambda e: (dataset_of(e), variant_of(e))):
        items.append({"entry": entry, "label": variant_of(entry), "metrics": metrics_for(entry),
                      "theme": key})
    return items


def row_cells(entry_or_item: dict, columns, styled: bool = False) -> list[str]:
    """The rendered metric cells of one row, in column order.

    `styled` is how a table prints: rate columns as percentages, a difference signed. Prose
    prints every number as a fraction. Either way a `[point, low, high]` triple prints its
    bounds only when the record names an interval somewhere (`uncertainty_of`); a bare
    triple under a plain key in a record that says nothing about intervals prints its point.
    """
    is_item = "metrics" in entry_or_item and "label" in entry_or_item
    entry = entry_or_item["entry"] if is_item else entry_or_item
    met = entry_or_item["metrics"] if is_item else metrics_for(entry)
    named = uncertainty_of(entry).named
    cells = []
    for heading, keys, places in columns:
        value = _first(met, keys)
        if _is_interval(value) and not named:
            value = value[0]
        style = PLAIN
        if styled and heading in PERCENT_COLUMNS:
            style = PERCENT
        elif styled and heading in SIGNED_COLUMNS:
            style = SIGNED
        cells.append(fmt(value, places, style))
    return cells


def evidence_positions(columns) -> list[int]:
    """Column indices that carry evidence rather than a case count.

    A theme whose columns are all counts (`mining`, `lenstrain`) has no case-count column to
    exclude, so every column is evidence there.
    """
    positions = [i for i, col in enumerate(columns) if col[0] not in SAMPLE_SIZE_HEADINGS]
    return positions or list(range(len(columns)))


# ---------------------------------------------------------------------------
# The generated line every caption ends with: what the brackets in the cells are, read from
# the records of the rows that print them (or from INTERVAL_METHODS where a record's keys name
# no method); the sample unit where no column carries it; and the prompt or readout only
# where a row departs from the dataset default the preamble states. Short on purpose: it
# counts against CAPTION_MAX_WORDS.
# ---------------------------------------------------------------------------

# The MIMIC-CXR drivers tag every template "vqa-image-question-v1", including the
# report-section ablation, which shows the report by construction; on that dataset the tag
# names the template family and says nothing about the report, so it maps to the default.
FAMILY_TAGS_WITHOUT_REPORT_CONDITION = {("mimic-cxr", "vqa-image-question-v1")}


def prompt_of(entry: dict) -> str:
    method = entry["record"].get("method") or {}
    version = method.get("prompt_version") if isinstance(method, dict) else None
    dataset = entry.get("dataset") or ""
    if isinstance(version, str):
        low = version.lower()
        for prefix, phrase in PROMPT_LABELS:
            if low.startswith(prefix):
                if (dataset, prefix) in FAMILY_TAGS_WITHOUT_REPORT_CONDITION:
                    break
                return phrase
    return DATASET_DEFAULT_PROMPT.get(entry.get("dataset") or "",
                                      "not stated in the experiment")


def prompt_is_default(entry: dict) -> bool:
    return prompt_of(entry) == DATASET_DEFAULT_PROMPT.get(entry.get("dataset") or "")


def readout_of(entry: dict) -> str | None:
    method = entry["record"].get("method") or {}
    readout = method.get("readout") if isinstance(method, dict) else None
    if not isinstance(readout, str):
        return None
    low = readout.lower()
    if "tuned" in low:
        return "tuned lens"
    if "free generation" in low:
        return "free generation"
    if "logit" in low:
        return "logit lens"
    if "forward" in low or "forced_choice" in low:
        return "final-token answer logits"
    return None


# Readouts the preamble does not already state for the dataset, so a caption must name them.
NON_DEFAULT_READOUTS = frozenset({"tuned lens", "free generation"})

_CI_KEY = re.compile(r"(^|_)ci(95)?(_|$)|_ci$|interval", re.IGNORECASE)
_DRAW_KEYS = frozenset({"n_boot", "bootstrap_draws", "n_bootstrap", "bootstrap_samples"})
# A record's own statement about its intervals, in its method block, limitations, notes,
# headline or verdict: the method word within a clause of the interval word ("every rate
# carries a bootstrap 95% CI", "Wilson score 95% CI"), and "95% CI" for the level.
_METHOD_STATEMENT = re.compile(
    r"\b(bootstrap|wilson)\b[^.;]{0,40}\b(95\s*%|ci|cis|interval|intervals)\b"
    r"|\b(95\s*%|ci|cis|interval|intervals)\b[^.;]{0,40}\b(bootstrap|wilson)\b", re.IGNORECASE)
_LEVEL_STATEMENT = re.compile(
    r"95\s*%[^.;]{0,20}\b(ci|cis|interval|intervals)\b"
    r"|\b(ci|cis|interval|intervals)\b[^.;]{0,20}95\s*%", re.IGNORECASE)
_STATEMENT_FIELDS = ("limitations", "notes", "headline", "verdict", "conclusion", "note")

# The three interval methods the corpus uses, as (level, method) the caption names them by.
BOOTSTRAP = ("95\\%", "bootstrap")
WILSON = ("95\\%", "Wilson")
NORMAL = ("95\\%", "normal-approximation")

# Records whose interval keys name no method (`ci95`, `_ci`, `replication_ci`,
# `*_ci95_low/high`) and whose text states none, so `uncertainty_of` cannot read it from the
# record. Each entry names the method the producing code applies, read from that code or from
# the record's own README, so the caption can state it; a caption never says "method not
# stated" or "method not recorded", and a printed interval from a record that is neither
# self-describing nor listed here stops the build. The map fills in what the record leaves
# unsaid and never overrides a method the record states itself. Every bootstrap here is
# `modalens.stats.bootstrap_ci`, the percentile bootstrap over cases at seed 0, with 10,000
# draws unless stated; the draw count is not printed, since the record does not carry it.
INTERVAL_METHODS: dict[str, tuple[str, str]] = {
    # graded corruption: run_slake_exp_s39_corruption._rate_ci; the VQA-RAD record's README
    "20260807T163000Z-slake-exp-s39-corruption": BOOTSTRAP,
    "20260904T234552Z-vqarad-corruption-272-dba9de0a-seed0": BOOTSTRAP,
    # swap-severity dose-response: run_slake_dose_response (5,000 draws)
    "20260802T135500Z-slake-dose-partition-fix": BOOTSTRAP,
    # modality ablation: omnimedvqa_corrected_blank_analysis,
    # run_slake_exp_s33_modality_ablation, the VQA-RAD record's README
    "20260905T005649Z-omnimed-blank-b38c06f-seed0": BOOTSTRAP,
    "20260807T153500Z-slake-exp-s33-modality-ablation": BOOTSTRAP,
    "20260904T234447Z-vqarad-modality-ablation-266-dba9de0a-seed0": BOOTSTRAP,
    # frozen replication: omnimedvqa_frozen_replication._ci, run_slake_exp_s40_frozen_replication._ci
    "20260812T023344Z-omnimedvqa-frozen-replication-301": BOOTSTRAP,
    "20260811T100000Z-slake-exp-s40-frozen-replication": BOOTSTRAP,
    # attention knockout: omnimedvqa_attention_knockout, run_slake_exp_s34_attention_knockout,
    # the VQA-RAD record's README
    "20260805T165740Z-omnimedvqa-attention-knockout-81f0673-seed0": BOOTSTRAP,
    "20260811T092000Z-slake-exp-s34-attention-knockout": BOOTSTRAP,
    "20260904T234849Z-vqarad-attention-knockout-267-dba9de0a-seed0": BOOTSTRAP,
    # steering: mimic_steering_layer_sweep, nonlinear_steering_direction,
    # vqarad_steering_layer_sweep, run_slake_exp_s31_steering_positive_control._rate_ci
    "20260813T110015Z-mimic-layer-efficacy-381904f5-seed0": BOOTSTRAP,
    "20260811T105315Z-mimic-nonlinear-direction-4cadae9c-seed0": BOOTSTRAP,
    "20260805T062945Z-vqa-rad-steering-layer-sweep-cbed86d-seed0": BOOTSTRAP,
    "20260807T120500Z-slake-exp-s31-steering-positive-logits": BOOTSTRAP,
    # the OmniMedVQA sub-saturation sweep's margin: modalens.controls.steering_grid_gate,
    # gap plus or minus 1.96 standard errors
    "20260813T004804Z-omnimedvqa-steering-layer-sweep-330-subsaturation-b826c70d-seed0": NORMAL,
    # readout comparison: summarize_tuned_lens_seed_stability._seed_level_r_ci (resampled at
    # the seed level), run_slake_exp_s37_condition_accuracy._rate_ci
    "20260806T084914Z-mimic-tunedlens-seedstability-dd984c18-seed0": BOOTSTRAP,
    "20260804T110500Z-slake-exp-s37-condition-accuracy": BOOTSTRAP,
    # answer order and modality order: omnimedvqa_answer_order._ci,
    # omnimedvqa_modality_order._ci, vqarad_modality_order._ci
    "20260812T095057Z-omnimedvqa-answer-order-332-b826c70d-seed0": BOOTSTRAP,
    "20260812T092121Z-omnimedvqa-modality-order-333-b826c70d-seed0": BOOTSTRAP,
    "20260805T063746Z-vqa-rad-modality-order-cbed86d-seed0": BOOTSTRAP,
}


class Uncertainty(NamedTuple):
    """What a record says about its intervals; a field is None where the record is silent."""
    level: str | None     # "95\\%"
    method: str | None    # "Wilson" or "bootstrap"
    draws: int | None     # bootstrap draws
    named: bool           # the record names an interval at all, by a key or a statement


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    return []


def uncertainty_of(entry: dict) -> Uncertainty:
    """How the record reports uncertainty, read from its metric keys, method block and notes.

    A Wilson or bootstrap key, or a statement such as "every rate carries a bootstrap 95% CI",
    names the method; "95" in a CI key or a "95% CI" statement names the level; a draw-count
    key names the bootstrap's size. A record with `[point, low, high]` triples under plain
    keys and no such key or statement has not named an interval, and its triples print as
    points. Nothing is assumed: a level or method the record does not state is None, unless
    `INTERVAL_METHODS` names it from the code that produced the interval; a method the record
    states itself is never overridden, and a disagreement with the map stops the build.
    """
    draws = None
    level95 = False
    kinds: set[str] = set()
    statements: list[str] = []

    def walk(node, depth):
        nonlocal draws, level95
        if depth > 5:
            return
        if isinstance(node, dict):
            for key, value in node.items():
                low = str(key).lower()
                if low in _DRAW_KEYS and _numeric(value):
                    draws = int(value)
                elif "wilson" in low or "boot" in low or _CI_KEY.search(low):
                    kinds.add("wilson" if "wilson" in low
                              else "bootstrap" if "boot" in low else "ci")
                    level95 = level95 or "95" in low
                    statements.extend(_strings(value))
                elif low in _STATEMENT_FIELDS:
                    statements.extend(_strings(value))
                walk(value, depth + 1)
        elif isinstance(node, list):
            for value in node[:8]:
                walk(value, depth + 1)

    walk(metrics_for(entry), 0)
    walk(entry["record"].get("method") or {}, 0)
    for field in _STATEMENT_FIELDS:
        statements.extend(_strings(entry["record"].get(field)))
    stated = " ".join(m.group(0).lower() for s in statements
                      for m in _METHOD_STATEMENT.finditer(s))
    if draws is not None:
        method = "bootstrap"
    elif "wilson" in kinds:
        method = "Wilson"
    elif "bootstrap" in kinds or "bootstrap" in stated:
        method = "bootstrap"
    elif "wilson" in stated:
        method = "Wilson"
    else:
        method = None
    level95 = level95 or any(_LEVEL_STATEMENT.search(s) for s in statements)
    level = "95\\%" if level95 else None
    named = bool(kinds) or draws is not None or bool(stated)
    listed = INTERVAL_METHODS.get(entry["run_id"])
    if named and listed is not None:
        if method is not None and method != listed[1]:
            raise SystemExit(
                f"{entry['run_id']} states {method} intervals itself and INTERVAL_METHODS "
                f"names {listed[1]}: one of the two is wrong, fix it before the caption says it")
        level, method = level or listed[0], listed[1]
    return Uncertainty(level, method, draws, named)


_COUNT_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _rows(n: int) -> str:
    word = _COUNT_WORDS[n] if n < len(_COUNT_WORDS) else str(n)
    return f"{word} row" if n == 1 else f"{word} rows"


def _named(group: list[dict], disjoint: bool) -> str:
    """Which rows a phrase applies to: their datasets when the groups split by dataset, and a
    row count otherwise, since a list of arm labels would not fit the caption's budget."""
    if not disjoint:
        return _rows(len(group))
    datasets = sorted({dataset_of(it["entry"]) for it in group})
    if len(datasets) == 1:
        return datasets[0]
    return ", ".join(datasets[:-1]) + " and " + datasets[-1]


def _qualified(items: list[dict], phrase_of, only=None) -> str:
    """One phrase, or several each qualified by the rows they apply to.

    `only` keeps the groups it accepts, so the prompt line can name just the rows that depart
    from the default.
    """
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(phrase_of(it["entry"]), []).append(it)
    if only is not None:
        groups = {phrase: group for phrase, group in groups.items() if only(phrase, group)}
    if not groups:
        return ""
    if len(groups) == 1 and sum(len(g) for g in groups.values()) == len(items):
        return next(iter(groups))
    datasets_per_group = [{dataset_of(it["entry"]) for it in group} for group in groups.values()]
    disjoint = sum(len(d) for d in datasets_per_group) == len(set().union(*datasets_per_group))
    return "; ".join(f"{phrase} ({_named(group, disjoint)})" for phrase, group in groups.items())


def _interval_phrase(level, method, draws, listed: bool = False, level_said: bool = False) -> str:
    """One interval method as the caption says it: on its own ("Wilson 95\\% intervals",
    "95\\% bootstrap intervals, 10{,}000 draws"), or `listed` inside a caption's parenthesis,
    where the level is left out when the parenthesis has already said it (`level_said`). The
    method is always named, since `interval_line` stops the build otherwise; a level the
    record does not state is said to be unrecorded, never assumed."""
    size = f", {fmt(draws)} draws" if draws else ""
    noun = "" if listed else " intervals"
    if level_said or not level:
        head = method
    elif method == "Wilson":
        head = f"Wilson {level}"
    else:
        head = f"{level} {method}"
    tail = "" if level or level_said else ", level not recorded"
    return f"{head}{noun}{size}{tail}"


def interval_line(items: list[dict], columns) -> str:
    """The caption's last sentence: what the brackets in the cells are, from the records of
    the rows that print them, or that no interval was computed.

    One method: named in full. Several: the level said once when every group records the
    same one, each method named by its rows (their datasets when the groups split by
    dataset, a row count otherwise). A bracketed row whose method neither its record nor
    `INTERVAL_METHODS` names stops the build: the caption never says "method not recorded".
    """
    bracketed = [it for it in items if any("[" in cell for cell in row_cells(it, columns))]
    if not bracketed:
        return "No intervals were computed."
    groups: dict[tuple, list[dict]] = {}
    for it in bracketed:
        u = uncertainty_of(it["entry"])
        if u.method is None:
            raise SystemExit(
                f"{it['entry']['run_id']} prints an interval and neither its record nor "
                "INTERVAL_METHODS names the method: add it to INTERVAL_METHODS with the code "
                "that produced it")
        groups.setdefault((u.level, u.method, u.draws), []).append(it)
    if len(groups) == 1:
        phrase = _interval_phrase(*next(iter(groups)))
    else:
        levels = {level for level, _method, _draws in groups}
        said = next(iter(levels)) if len(levels) == 1 and None not in levels else None
        datasets = [{dataset_of(it["entry"]) for it in group} for group in groups.values()]
        disjoint = sum(len(d) for d in datasets) == len(set().union(*datasets))
        parts = [f"{_named(group, disjoint)}, "
                 f"{_interval_phrase(*key, listed=True, level_said=said is not None)}"
                 for key, group in groups.items()]
        phrase = (f"{said} intervals (" if said else "intervals (") + "; ".join(parts) + ")"
    return f"Brackets: {phrase}; unbracketed cells have none."


def caption_tail(key: str, items: list[dict], columns=None) -> str:
    """The line every caption ends with: any non-default prompt or readout, the sample where
    no column carries it, and what the brackets in the cells are.

    `columns` are the columns the table prints, so the line describes the cells shown.
    """
    if not items:
        return ""
    parts = []
    if key not in PROTOCOL_IN_CAPTION:
        prompt = _qualified(
            items, prompt_of,
            only=lambda _phrase, group: not all(prompt_is_default(it["entry"]) for it in group))
        if prompt:
            parts.append(f"Prompt: {prompt}.")
        readouts = {readout_of(it["entry"]) for it in items}
        if len(readouts) == 1 and (readouts & NON_DEFAULT_READOUTS):
            parts.append(f"Readout: {next(iter(readouts))}.")
    if columns is None:
        columns = (MERGED[key][2] if key in MERGED
                   else next(spec[3] for spec in TABLES if spec[0] == key))
    if key in SAMPLE_PHRASES and not any(c[0] in SAMPLE_SIZE_HEADINGS for c in columns):
        parts.append(f"Per row: {SAMPLE_PHRASES[key]}.")
    parts.append(interval_line(items, columns))
    return " ".join(parts)


def full_caption(key: str, caption: str, items: list[dict], columns=None) -> str:
    tail = caption_tail(key, items, columns)
    return f"{caption} {tail}" if tail else caption


def caption_words(text: str) -> int:
    """The word count a caption is budgeted by: whitespace-separated tokens, labels excluded.

    A macro such as `Table~\\ref{tab:head}` or `$n$` is one token, so the count is never
    lower than what a reader would count.
    """
    return len(re.sub(r"\\label\{[^}]*\}", "", text).split())


def units() -> list[tuple]:
    """What the supplement prints, in spec order: (key, form, caption, themes, columns, group).

    `form` is "table" or "sentence". A merged table sits where its first theme sits; a theme
    that belongs to a merged table or to SENTENCES does not also print on its own. Only themes
    present in TABLES count, so a spec list narrowed for a test narrows the layout with it.
    """
    known = {spec[0] for spec in TABLES}
    merged_of = {theme: key for key, (_c, themes, _cols, _g) in MERGED.items()
                 for theme in themes if theme in known}
    out, seen = [], set()
    for key, caption, _pattern, columns in TABLES:
        if key == CATCH_ALL:
            continue
        if key in merged_of:
            mkey = merged_of[key]
            if mkey not in seen:
                seen.add(mkey)
                caption, themes, columns, group = MERGED[mkey]
                out.append((mkey, "table", caption, tuple(t for t in themes if t in known),
                            tuple(columns), group))
            continue
        form = "sentence" if key in SENTENCES else "table"
        out.append((key, form, caption, (key,), tuple(columns), None))
    return out


def unit_section(themes: tuple) -> str:
    sections = {THEME_SECTION[t] for t in themes}
    if len(sections) != 1:
        raise SystemExit(f"themes {themes} print as one table but sit in sections {sections}")
    return next(iter(sections))


def _cells_of(items: list[dict], columns) -> list[list[str]]:
    return [row_cells(it, columns) for it in items]


def restated_rows(items: list[dict], columns) -> list[tuple[int, int]]:
    """Rows whose every reported evidence cell equals another row's of the same theme.

    Returns (restating row, restated row) index pairs. A row restates another when its
    reported cells, the case count included, are a strict subset of the other's, equal where
    both report: the headline of one run restated by a later record, an audit that quotes the
    same pool. Two rows reporting the same cells in full are both kept: an identical result
    under a changed condition is a finding, not a restatement. An interval is compared by its
    point, so bounds added to the same numbers do not make a row a new result.
    """
    positions = range(len(columns))
    cells = [[cell.split(" [")[0] for cell in row] for row in _cells_of(items, columns)]
    out = []
    for i, a in enumerate(cells):
        filled_a = {k for k in positions if a[k] != MISSING}
        for j, b in enumerate(cells):
            if i == j or items[i]["theme"] != items[j]["theme"]:
                continue
            filled_b = {k for k in positions if b[k] != MISSING}
            if filled_a < filled_b and all(a[k] == b[k] for k in filled_a):
                out.append((i, j))
                break
    return out


def prune(buckets: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict]:
    """Drop rows, columns and tables that report nothing, and count every drop.

    Four rules, applied until nothing changes, all counted, never silent:

      * a ROW is dropped when every one of its evidence cells is `n/r`, since it asserts only
        that a run exists, which is what the results index is for;
      * a ROW is dropped when its reported cells restate another row of the same theme
        (`restated_rows`), since printing a headline twice is not a second measurement;
      * a COLUMN is dropped when more than `MAX_COLUMN_MISSING_FRACTION` of the surviving rows
        print `n/r` in it, since a metric most of the theme's records do not report is not
        what the theme measures;
      * a TABLE is dropped when no row survives, or when fewer than `MIN_INFORMATIVE_COLUMNS`
        columns beyond the case count survive.

    The column and table rules are for tables; a theme printed as a sentence keeps every
    column, since its template drops an unreported clause on its own.

    This is a rendering decision and not a corpus decision. `classify` still assigns every
    current record to exactly one theme, `--audit` still reports that assignment over the
    whole corpus, and the records that stop being printed keep their run records unchanged.

    Returns the surviving records per printed unit (what the tests reason about) and a stats
    dict carrying the surviving row items, columns and form per unit (what the renderer
    prints).
    """
    kept: dict[str, list[dict]] = {}
    stats = {
        "empty_rows": 0,          # records with no evidence, before or after the column rule
        "restated_rows": [],      # (unit, restating label, restated label)
        "restated_records": 0,    # records whose every row restated another row
        "catch_all_rows": len(buckets.get(CATCH_ALL) or []),
        "rows_in_dropped_tables": 0,
        "dropped_tables": [],     # (unit, reason)
        "dropped_columns": [],    # (unit, heading, n_missing, n_rows)
        "kept_rows": 0,
        "rows": {},               # unit -> surviving row items
        "columns": {},            # unit -> surviving column specs
        "form": {},               # unit -> "table" or "sentence"
        "themes": {},             # unit -> the themes it prints
    }
    for key, form, _caption, themes, columns, group in units():
        bucket = [e for theme in themes for e in (buckets.get(theme) or [])]
        if not bucket:
            continue
        items = []
        for theme in themes:
            for it in table_items(theme, buckets.get(theme) or []):
                it["group"] = group[1][theme] if group else None
                items.append(it)
        columns = list(columns)
        restated: set[str] = set()
        while True:
            positions = evidence_positions(columns)
            items = [it for it in items
                     if any(row_cells(it, columns)[i] != MISSING for i in positions)]
            if not items:
                break
            drop = {i: j for i, j in restated_rows(items, columns)}
            for i, j in sorted(drop.items()):
                stats["restated_rows"].append((key, items[i]["label"], items[j]["label"]))
                restated.add(items[i]["entry"]["run_id"])
            items = [it for i, it in enumerate(items) if i not in drop]
            if form == "sentence":
                break
            to_drop = []
            for i, col in enumerate(columns):
                missing = sum(1 for it in items if row_cells(it, columns)[i] == MISSING)
                if missing / len(items) > MAX_COLUMN_MISSING_FRACTION:
                    to_drop.append(i)
                    stats["dropped_columns"].append((key, col[0], missing, len(items)))
            if not to_drop:
                break
            columns = [c for i, c in enumerate(columns) if i not in to_drop]
            if not columns:
                break
        survivors = []
        for it in items:
            if it["entry"] not in survivors:
                survivors.append(it["entry"])
        # Records are counted once each, whatever their row shape: a record whose every row
        # restated another is a restatement, one with no surviving row otherwise is empty.
        gone = [e for e in bucket if e not in survivors]
        stats["restated_records"] += sum(1 for e in gone if e["run_id"] in restated)
        stats["empty_rows"] += sum(1 for e in gone if e["run_id"] not in restated)
        if not items or not columns:
            stats["dropped_tables"].append(
                (key, f"no row reported a metric (all {len(bucket)} records empty)"))
            continue
        informative = [c for c in columns if c[0] not in SAMPLE_SIZE_HEADINGS]
        if form == "table" and len(informative) < MIN_INFORMATIVE_COLUMNS:
            stats["rows_in_dropped_tables"] += len(survivors)
            stats["dropped_tables"].append(
                (key, f"only {len(informative)} informative column left after the column "
                      f"rule, under the floor of {MIN_INFORMATIVE_COLUMNS}"))
            continue
        kept[key] = survivors
        stats["kept_rows"] += len(survivors)
        stats["rows"][key] = items
        stats["columns"][key] = tuple(columns)
        stats["form"][key] = form
        stats["themes"][key] = themes
    return kept, stats


def prune_summary(buckets: dict[str, list[dict]], stats: dict) -> str:
    """One line, for stderr, so nothing disappears from the supplement unannounced."""
    populated = sum(1 for _k, _f, _c, themes, _cols, _g in units()
                    if any(buckets.get(t) for t in themes))
    all_rows = sum(len(v) for v in buckets.values())
    dropped_rows = (stats["empty_rows"] + stats["rows_in_dropped_tables"]
                    + stats["restated_records"] + stats["catch_all_rows"])
    reasons = "; ".join(f"{key}: {why}" for key, why in stats["dropped_tables"]) or "none"
    columns = "; ".join(f"{key}: {heading} ({missing}/{rows} {MISSING})"
                        for key, heading, missing, rows in stats["dropped_columns"]) or "none"
    restated = "; ".join(f"{key}: {a} restates {b}"
                         for key, a, b in stats["restated_rows"]) or "none"
    return (
        f"coverage rule: dropped {dropped_rows}/{all_rows} rows "
        f"({stats['empty_rows']} whose every evidence cell was {MISSING}, "
        f"{stats['restated_records']} records whose rows restated another row, "
        f"{stats['rows_in_dropped_tables']} carried out with a dropped table, "
        f"{stats['catch_all_rows']} in the catch-all, inventoried only), "
        f"{len(stats['dropped_columns'])} columns over {MAX_COLUMN_MISSING_FRACTION:.0%} "
        f"{MISSING}, and {len(stats['dropped_tables'])}/{populated} tables "
        f"(no row left, or under {MIN_INFORMATIVE_COLUMNS} informative columns) "
        f"-- table reasons: {reasons} -- dropped columns: {columns} -- restated rows: "
        f"{restated}; every dropped record stays in the corpus and is still assigned a table "
        f"by --audit."
    )


def check_label(label: str, where: str) -> str:
    words = len(label.split())
    if words > ARM_LABEL_MAX_WORDS:
        raise SystemExit(f"arm label {label!r} in {where} has {words} words, over "
                         f"{ARM_LABEL_MAX_WORDS}; shorten it in ARM_LABELS and move the "
                         "qualifier into the caption")
    return label


def table_header(items: list[dict], columns, group, expanded_heading: str | None) -> list[str]:
    """The text columns of a table: Dataset only when more than one dataset is printed.

    A table over a single dataset names it in the caption instead, which the suite checks;
    a repeated Dataset column would be the only cell that never varies.
    """
    head = []
    if len({dataset_of(it["entry"]) for it in items}) > 1:
        head.append("Dataset")
    if group:
        head.append(group[0])
    head.append(expanded_heading or "Arm")
    return head + [c[0] for c in columns]


def render_table(key: str, caption: str, columns, items: list[dict], group=None) -> str:
    """One printed table, with its surviving columns and at least MIN_TABLE_ROWS rows.

    No run ids, statuses or hardware in the supplement: the Dataset column is the dataset as
    the paper names it and the Arm column is a readable phrase of at most ARM_LABEL_MAX_WORDS
    words. Arms of one experiment differ only in that phrase, so the Dataset column repeats
    where it is printed; that is deliberate, since a dataset column that is dropped when it
    repeats makes a row unreadable once the table is split across a page.
    """
    if len(items) < MIN_TABLE_ROWS:
        raise SystemExit(f"table {key} has {len(items)} rows, under {MIN_TABLE_ROWS}; merge it "
                         "into a table that shares its columns or move it to SENTENCES")
    expanded = next((EXPANDED[it["theme"]]["heading"] for it in items
                     if it["theme"] in EXPANDED), None)
    head = table_header(items, columns, group, expanded)
    rows = []
    for it in items:
        text = []
        if head[0] == "Dataset":
            text.append(tex_escape(dataset_of(it["entry"])))
        if group:
            text.append(tex_escape(it["group"]))
        text.append(arm_tex(check_label(it["label"], key)))
        rows.append(text + row_cells(it, columns, styled=True))
    align = "l" * (len(head) - len(columns)) + "r" * len(columns)
    # A wide table still overflows the text block. The inter-column gap is tightened and
    # adjustbox's `max width` scales down only what is STILL too wide, leaving narrow tables
    # alone. Both sit inside the table environment so the caption is never scaled.
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (
        "\\begin{table}[H]\n\\centering\\small\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\adjustbox{max width=\\textwidth}{%\n"
        f"\\begin{{tabular}}{{{align}}}\n\\toprule\n"
        + " & ".join(head) + " \\\\\n\\midrule\n"
        + body + "\n\\bottomrule\n\\end{tabular}}\n"
        f"\\caption{{{full_caption(key, caption, items, columns)}}}\n"
        f"\\label{{tab:sup-{key}}}\n\\end{{table}}\n"
    )


_PLACEHOLDER = re.compile(r"\{([A-Za-z][^{}]*)\}")
_OPTIONAL = re.compile(r"\[([^\[\]]*)\]")


def _fill(template: str, values: dict[str, str]) -> str:
    """Fill `{Heading}` placeholders; drop a `[...]` clause whose value is not reported.

    Only names in `values` are placeholders, so a TeX group such as `\\ref{tab:head}` or
    `3{,}199` passes through untouched.
    """
    def clause(match):
        text = match.group(1)
        names = [m.group(1) for m in _PLACEHOLDER.finditer(text) if m.group(1) in values]
        if any(values[name] == MISSING for name in names):
            return ""
        return text

    text = _OPTIONAL.sub(clause, template)
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def render_sentence(key: str, columns, items: list[dict]) -> str:
    """One theme as prose: its rows filled into the theme's template, from the same cells."""
    intro, template, joiner, outro = SENTENCES[key]
    rows = []
    for it in items:
        values = {"Dataset": tex_escape(dataset_of(it["entry"])),
                  "Arm": arm_tex(check_label(it["label"], key))}
        for (heading, _keys, _places), cell in zip(columns, row_cells(it, columns)):
            values[_plain(heading)] = cell
        rows.append(_fill(template, values))
    return intro + joiner.join(rows) + outro


def printed_units(kept: dict[str, list[dict]], form: str = "table") -> list[str]:
    """The units of one form the `.tex` prints, in section order then spec order."""
    order = {key: i for i, (key, *_rest) in enumerate(units())}
    forms = {key: f for key, f, *_rest in units()}
    out = []
    for skey, _title, _lead in SECTIONS:
        out.extend(sorted((k for k in kept if forms[k] == form
                           and unit_section(stats_themes(k)) == skey),
                          key=order.__getitem__))
    return out


def stats_themes(key: str) -> tuple:
    return next(themes for k, _f, _c, themes, _cols, _g in units() if k == key)


def printed_themes(kept: dict[str, list[dict]]) -> list[str]:
    """Every printed unit, tables then sentences, in section order; never the catch-all."""
    return printed_units(kept, "table") + printed_units(kept, "sentence")


def build(entries: list[dict], stats: dict | None = None) -> str:
    buckets = classify(entries)
    kept, pruned = prune(buckets)
    if stats is not None:
        stats.update(pruned)
    tables = printed_units(kept, "table")
    sentences = printed_units(kept, "sentence")
    if len(tables) > MAX_TABLES:
        raise SystemExit(f"{len(tables)} tables, over MAX_TABLES = {MAX_TABLES}: merge themes "
                         f"in MERGED or move small ones to SENTENCES ({', '.join(tables)})")
    printed_rows = sum(len(kept[k]) for k in tables + sentences)
    out = ["% Generated from the run records. Do not edit by hand.",
           f"% {len(entries)} current experiments, each assigned to exactly one table; "
           "all of them are listed in the run inventory beside this file.",
           f"% {printed_rows} records in {len(tables)} tables and {len(sentences)} sentences "
           f"are printed; the remaining {len(entries) - printed_rows} report no metric a "
           "table could compare, restate a printed row, or belong to the catch-all, and are "
           "inventoried only.",
           ""]
    captions = {key: caption for key, _f, caption, *_rest in units()}
    for i, (skey, title, lead) in enumerate(SECTIONS):
        out.append(f"\\section{{{title}}}")
        if i == 0:
            out.append(PREAMBLE + "\n")
        prose = [lead] + [render_sentence(key, pruned["columns"][key], pruned["rows"][key])
                          for key in sentences if unit_section(stats_themes(key)) == skey]
        out.append(" ".join(prose) + "\n")
        for key in tables:
            if unit_section(stats_themes(key)) != skey:
                continue
            group = MERGED[key][3] if key in MERGED else None
            out.append(render_table(key, captions[key], pruned["columns"][key],
                                    pruned["rows"][key], group))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# The machine-readable inventory: one row per current record.
# ---------------------------------------------------------------------------

INVENTORY_COLUMNS = ("run", "dataset", "section", "table", "form", "arm", "n",
                     "headline_metric", "headline_value", "printed")


def _plain(heading: str) -> str:
    return re.sub(r"[\\${}]", "", heading).replace("  ", " ").strip()


def _csv_value(value):
    if value is None:
        return ""
    if _is_interval(value):
        return value[0]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return str(value)


def inventory_rows(entries: list[dict]) -> list[dict]:
    """Every current record with its table, arm, n and first reported evidence column."""
    buckets = classify(entries)
    kept, stats = prune(buckets)
    form_of = {e["run_id"]: stats["form"][key] for key in printed_themes(kept)
               for e in kept[key]}
    unit_of = {theme: key for key, _f, _c, themes, *_rest in units() for theme in themes}
    section_order = {skey: i for i, (skey, _t, _l) in enumerate(SECTIONS)}
    rows = []
    for key, _caption, _pattern, columns in TABLES:
        for entry in buckets[key]:
            met = metrics_for(entry)
            metric, value = "", ""
            shape = EXPANDED.get(key)
            if shape and "list" in shape:
                first = _dig(met, shape["list"])
                first = first[0] if isinstance(first, list) and first else {}
                if isinstance(first, dict):
                    for i in evidence_positions(columns):
                        found = _first(first, columns[i][1])
                        if found is not None:
                            metric = f"{_plain(columns[i][0])}, {first.get(shape['label'], '')}"
                            value = _csv_value(found)
                            break
            elif shape and "parts" in shape:
                part, label = shape["parts"][0]
                first = _dig(met, part)
                if isinstance(first, dict):
                    for i in evidence_positions(columns):
                        found = _first(first, columns[i][1])
                        if found is not None:
                            metric = f"{_plain(columns[i][0])}, {label}"
                            value = _csv_value(found)
                            break
            else:
                for i in evidence_positions(columns):
                    found = _first(met, columns[i][1])
                    if found is not None:
                        metric, value = _plain(columns[i][0]), _csv_value(found)
                        break
            n = _first(met, N[1])
            rows.append({
                "run": entry["run_id"], "dataset": dataset_of(entry),
                "section": ("not printed" if entry["run_id"] in NOT_PRINTED
                            else THEME_SECTION[key]),
                "table": ("not printed" if entry["run_id"] in NOT_PRINTED
                          else unit_of.get(key, key)),
                "form": form_of.get(entry["run_id"], ""), "arm": variant_of(entry),
                "n": _csv_value(n) if isinstance(n, (int, float)) else "",
                "headline_metric": metric, "headline_value": value,
                "printed": "yes" if entry["run_id"] in form_of else "no",
            })
    table_order = {key: i for i, (key, *_rest) in enumerate(units())}
    table_order[CATCH_ALL] = len(table_order)
    last = len(section_order)
    rows.sort(key=lambda r: (section_order.get(r["section"], last),
                             table_order.get(r["table"], last), r["dataset"], r["arm"]))
    return rows


def write_inventory(path: Path, entries: list[dict]) -> int:
    rows = inventory_rows(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def current_entries() -> list[dict]:
    records = load_records(RESULTS, tracked_files(RESULTS))
    chains = resolve_supersession(records)
    return [r for r in records if chains.state(r["run_id"]) == "yes"]


def unresolved_entries() -> list[dict]:
    """Committed records whose supersession chain cannot identify a current state."""
    records = load_records(RESULTS, tracked_files(RESULTS))
    chains = resolve_supersession(records)
    return [r for r in records if chains.state(r["run_id"]) == "unresolved"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="write the LaTeX here (default: stdout)")
    parser.add_argument("--inventory", type=Path, default=None,
                        help=f"write the run inventory CSV here (default: {INVENTORY_NAME} "
                             "beside --out; not written when the LaTeX goes to stdout)")
    parser.add_argument("--audit", action="store_true",
                        help="report table assignment and metric coverage, emit no LaTeX")
    args = parser.parse_args()

    entries = current_entries()
    if args.audit:
        buckets = classify(entries)
        assigned = sum(len(v) for v in buckets.values())
        unresolved = unresolved_entries()
        overlaps = ambiguous_assignments(entries)
        print(f"current records: {len(entries)}   assigned to a table: {assigned}")
        print(f"unresolved supersession records: {len(unresolved)}")
        print(f"ambiguous substantive theme matches: {len(overlaps)}")
        if unresolved:
            print("  unresolved: " + ", ".join(e["run_id"] for e in unresolved))
        if overlaps:
            for run_id, matches in sorted(overlaps.items()):
                print(f"  ambiguous {run_id}: {', '.join(matches)}")
        # Coverage is audited over the assignment, before pruning: pruning decides what is
        # printed, never what is covered, so the guarantee this gate exists to hold is
        # unaffected by it.
        kept, stats = prune(buckets)
        for key, _caption, _pattern, columns in TABLES:
            if not buckets[key]:
                continue
            items = table_items(key, buckets[key])
            cells = len(items) * len(columns)
            filled = sum(1 for it in items for _l, ks, _p in columns
                         if _first(it["metrics"], ks) is not None)
            pct = 100 * filled / cells if cells else 0
            printed = len(kept.get(key, ())) if key != CATCH_ALL else 0
            note = "" if printed == len(buckets[key]) else f", {printed} printed"
            print(f"  {key:11s} {len(buckets[key]):3d} records, "
                  f"{filled:3d}/{cells:3d} cells filled ({pct:.0f}%){note}")
        print(prune_summary(buckets, stats))
        return 0 if assigned == len(entries) and not unresolved and not overlaps else 1

    stats: dict = {}
    text = build(entries, stats)
    print(prune_summary(classify(entries), stats), file=sys.stderr)
    inventory = args.inventory
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out} ({text.count('begin{table}')} tables, "
              f"{len(SENTENCES)} sentence themes, {len(entries)} records)")
        if inventory is None:
            inventory = args.out.parent / INVENTORY_NAME
    else:
        print(text)
    if inventory is not None:
        count = write_inventory(inventory, entries)
        print(f"wrote {inventory} ({count} records)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
