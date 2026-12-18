# ProbMed results

> **The validated current bundle is**
> `20260903T113126Z-probmed-test-commitment-crossimage-d529d95-seed0/`. It was produced from
> commit `d529d954589325b17482ebb2a694d779912af8af` on an H100, includes the full input and
> artifact hashes, records the CPU concordance check, and passes `scripts/validate_probmed_record.py`.
> The older `20260821T193530Z-…-crossimage-decisive-…-seed0/` bundle remains visible for
> auditability, but is provisional and should not be quoted as the current run.

ProbMed is the **hallucination** axis of the paper. Its manipulation is a QUESTION swap — a
ground-truth question whose attribute is present (answer yes) against a hallucinated question
whose attribute is absent (answer no), on the **same image**. It is not an image swap, so its
numbers must not be pooled with the image-grounding datasets' `image_ignoring` / EV-01.

MedGemma-27B-it (rev `2d3e00ea…`) and MedGemma-4B-it, logit lens, full test split:
**6158 gt/adversarial pairs over 1718 distinct images** (12316 forward passes each).

Before quoting a new decisive cross-image run, validate its complete bundle from the producing
checkout:

```bash
python scripts/validate_probmed_record.py \
  results/probmed/<run_id>/run.json
```

The gate checks both the generic run schema and ProbMed-specific invariants. It rejects a numeric
`p_less` under the shared primary key when the cell is a terminally saturated, non-median-
separation diagnostic, and it rejects a record whose cited commit does not contain the runner.

When rerunning the decisive cross-image cell, pass the existing same-image question-swap store
with `--question-swap-store`. The runner then performs a memory-bounded CPU check on the common
case IDs and records final-layer agreement, all-layer agreement, numeric identity, and the
reference hash in `probmed_swap_pairing.json`. If no reference is supplied, the artifact records
that this check was not estimated; it is never inferred from a PR description.

## Runs

| directory | model | what |
|---|---|---|
| `20260805T175716Z-…-full-seed0/` | 27B | primary commitment + FPA run |
| `20260805T211408Z-…-full-4b-seed0/` | 4B | model-scale comparison |
| `20260812T010201Z-probmed-image-arms-27b-seed0/` | 27B | mismatched-image, graded corruption (#310), modality ablation (#304) |
| `20260813T213550Z-probmed-causal-arms-graded-27b-seed0/` | 27B | graded attention knockout (#305), steering positive control (#302) |
| `20260820T072434Z-probmed-test-commitment-tunedlens-full-seed0/` | 27B | the pre-registered tuned-lens cell (#226) — **do not quote its FPA**, see below |
| `20260903T113126Z-…-crossimage-d529d95-seed0/` | 27B | **validated current shared-hypothesis diagnostic** — decisive cross-image swap (logit lens; not confirmation) |
| `20260904T080940Z-probmed-open-ended-7f23ac1-seed0/` | 27B | **#307 full-test open-ended question-swap arm** — fixed yes/no-prefix polarity scoring with an explicit unscorable category |
| `20260904T094000Z-probmed-open-ended-e6925fd-seed0/` | 27B | **#307 superseding aggregate** — same scores, with the generation pipeline and slice-input hashes recorded |
| `20260904T095000Z-probmed-condition-accuracy-2c56f25-seed0/` | 27B | **#308 corrected aggregate** — rerun against the committed 27B store; supersedes the mislabeled 4B record |
| `20260904T201245Z-probmed-frozen-replication-fcd0186-seed0/` | 27B | **#311 fresh-cohort aggregate** — 20,502 paired question swaps on a raw-id-disjoint cohort; adapted question-swap form of the frozen replication |
| `20260821T193530Z-…-crossimage-decisive-…-seed0/` | 27B | historical provisional copy of the shared-hypothesis diagnostic |
| `control-matrix-276/` | — | the #276 ten-arm table |
| `analyses/` | 27B | blank-image control and the probes |

## Shared-hypothesis diagnostic: ProbMed on the image-swap comparison

Everything else in this file is ProbMed's own axis (hallucination, question swap). **This section
uses the shared image-swap diagnostic**, but its logit-lens result is not a tuned-lens confirmation.

CONTRIBUTING §9 declares one primary hypothesis — image-ignoring cases commit at an earlier
decoder layer than grounded ones — and defines the comparison *"causally by the swap"*, meaning an
IMAGE swap. It also names ProbMed co-primary. Those could not both hold while the lane only ever
ran a question swap, so its declared cell stayed empty. The validated rerun closes that by running the
manipulation the hypothesis is actually about.

| | ProbMed | MIMIC |
|---|---|---|
| `image_ignoring_rate` | **0.6014** (1584 / 2634) | 0.9512 |
| flip rate | 0.3986 | — |
| ignoring / image-sensitive | **924 / 1050** | 1078 / 27 |
| median commitment layer | **62 / 62** | — |

Same hypothesis, same metric, same unmodified `analyze_commitment.py`. Three things a reader
should take from it:

**The swap is DECISIVE, and that matters by 23 points.** The partner image asserts the *same
attribute absent*, so the correct answer flips yes→no by construction — the leakage-resistant
design VQA-RAD uses. An earlier revision of this run used a *random* different image and scored
`image_ignoring = 0.850`. That was wrong: if neither scan carries the attribute, the model
correctly answers "no" twice and a naive scorer counts it as ignoring the image. Decisive pairing
gives **0.601**.

**This cell is better powered than MIMIC's on the retained comparison.** The image-sensitive group
here is **1050** against MIMIC's **27**, which the pre-registered results themselves describe as
one-sided over a handful of cases. That larger denominator improves the diagnostic's resolution,
but it does not turn the terminally saturated medians into a confirmation.

**The cell does not support median separation.** The median commitment layer is **62 for both**
groups at every threshold in the 0.02–0.2 sweep. The one-sided Mann-Whitney reports `p_less = 0.0`,
but with ~1000 cases per side that is a lower-tail distributional difference beneath two identical
medians — **not evidence that the groups separate in their medians**, and not a confirmation of the
pre-registered claim. The rerun stores the case-level test in `probmed_crossimage_analysis.json`
and marks the shared summary field with a structured non-separation verdict so downstream tables
cannot render it as a confirmation.

The distinction is substantive rather than cosmetic: among the retained rows, 381 of 924
image-ignoring cases have a depth before the terminal layer, compared with 1 of 1050
image-sensitive cases. The medians are saturated because most image-sensitive cases remain apart
until the terminal layer. The cell therefore supports a lower-tail diagnostic, not the sentence
“image-ignoring cases commit earlier.”

Two limits stated rather than buried. **Coverage is 42.8%** (2634 of 6158): the rest have no image
asserting the same attribute absent, and are excluded and counted in `probmed_swap_pairing.json`,
never paired at random. And **MIMIC's within-patient swap is impossible here** — 1712 of 1718 image
groups hold exactly one image — so this lane sits with VQA-RAD/SLAKE on swap *type* even though
the hypothesis and metric are the shared ones. The decisive subset contains only the `entity` and
`grounding` families; `modality` and `body_part` are absent, not zero-valued.

## Headline: false-premise acceptance

FPA = the model answered "yes" to an attribute that is **absent** from the image.
Read `metrics/probmed_fpa_corrected.json`, **not** `image_ignoring_rate` (see the trap below).

95% CIs are **cluster bootstrapped over images** (10000 resamples), since the 6158 pairs come from
only 1718 images. Worth recording that this turned out **not** to matter: the cluster interval is
**0.99x** the width of the shared iid `stats.bootstrap_ci`, a design effect of ~1.0, so these
numbers are directly comparable to lanes using the shared helper. An earlier revision asserted
pair-level intervals would be "too narrow"; measured, they are not. See
`metrics/probmed_ci_and_bias.json`.

| family | n | 27B | 95% CI | 4B | 27B gt accuracy |
|---|---|---|---|---|---|
| modality | 1718 | 1.5% | [0.93, 2.04] | 0.0% | 99.9% |
| body_part | 1718 | 24.9% | [22.9, 27.0] | 18.6% | 99.8% |
| entity | 1865 | **49.5%** | [47.2, 51.8] | 45.8% | 87.8% |
| grounding | 857 | 44.1% | [40.8, 47.4] | **50.6%** | 70.0% |
| **pooled** | 6158 | **28.5%** | **[27.4, 29.6]** | 26.1% | 92.1% |

The pooled rate hides a ~34x spread: the model essentially never fabricates modality but
accepts a false premise on entity/grounding at roughly coin-flip rates.

**Scale makes it slightly worse, and the difference is real.** A paired cluster bootstrap over
the same images gives 27B − 4B = **+2.37 points, 95% CI [+1.38, +3.37]**, which excludes zero.
An earlier revision of this file called the two scales "roughly flat" and said scale is not the
lever; that was asserted before any CI existed and is **withdrawn**. The honest statement is
that scaling 4B → 27B does not fix false-premise acceptance and slightly increases it — the
effect is small but statistically distinguishable, and the family ordering is preserved.

## What drives the false "yes": presence of an image, not its content

The decisive experiment (`20260812T010201Z-probmed-image-arms-27b-seed0/`). Same adversarial
question in three image conditions, all 6158 pairs, paired:

| condition | FPA |
|---|---|
| no image (blank sentinel) | 0.0296 |
| **wrong image** (real scan, different patient) | **0.2472** |
| right image (the case's own scan) | 0.2848 |

Paired difference real − mismatched = **+0.038, 95% CI [+0.026, +0.049]** (shared
`bootstrap_ci`, seed 0). Statistically real, but small: the model returns the **same answer 77.9%
of the time** when handed a completely different patient's scan.

**Decomposition of the 28.5% headline:**

| source | share |
|---|---|
| pure text prior (survives with no image) | ~3 pts |
| **merely having *an* image, any image** | **~22 pts** |
| this image's actual content | ~4 pts |

So false-premise acceptance on ProbMed is overwhelmingly a **response to an image being present**,
not to what the image shows. An earlier revision of this file read the blank-image result as
showing the hallucination is "image-induced"; the mismatched arm tests that directly and it is
**withdrawn**. Report the decomposition, not a content claim.

Per family the dissociation is sharp, and only one family genuinely reads the image:

| family | real | mismatched | Δ |
|---|---|---|---|
| grounding | 0.4411 | 0.2835 | **−0.158** |
| entity | 0.4949 | 0.4472 | −0.048 |
| body_part | 0.2491 | 0.2474 | −0.002 |
| modality | 0.0146 | 0.0116 | −0.003 |

**Grounding** (spatial location) is the only family with substantial image-content dependence,
−36% relative. **Body-part** hallucinations are essentially *fully* image-independent: a quarter
of them survive swapping the patient unchanged.

Graded corruption (#310, lane-standard levels) agrees — degrading the scan walks FPA back toward
the blank-image floor, consistent with "a legible-looking scan licenses affirming":

| blur radius | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| FPA | 0.289 | 0.264 | 0.252 | 0.177 |

| noise sigma | 10 | 25 | 50 | 100 |
|---|---|---|---|---|
| FPA | 0.268 | 0.241 | 0.199 | 0.094 |

Partner assignment for the mismatched arm was verified before use: **0 self-pairs, 0 same-image-
group pairs, all 1718 distinct images used**.

The greyscale **modality-ablation** arm (#304) returned **0.3002 — above both the real-image
0.2848 and the mismatched 0.2472.** Removing "colour" *raised* false-premise acceptance, which is
opposite-direction rather than a null. It is not evidence of anti-grounding: ProbMed's PNGs are
already 8-bit greyscale (PIL mode `L`), so the transform is close to an identity and the gap is
resampling noise around the baseline. The arm is recorded as **degenerate** in the control matrix.
A ProbMed-appropriate substitute would ablate modality cues rather than colour.

## Blank-image control: rules out a pure text prior, and NOTHING MORE

`analyses/blank_control_27b.json` — same question, image replaced by the shared gray sentinel:

| | real image | blank image |
|---|---|---|
| adversarial ("yes" = hallucination) | 28.5% | **3.0%** |
| **gt ("yes" = correct)** | **92.1%** | **4.0%** |

**Read the second row before quoting the first.** Blanking the image does not make the model
reject false premises — it makes the model answer "no" to *everything*, including the ground-truth
questions it answers correctly 92% of the time with the image. The sentinel induces a blanket
"no" default.

So the control supports exactly one claim: **the false "yes" is not produced by the question
wording alone** (a pure text prior would survive removing the image; it does not). It does
**not** establish that the model is reading image *content*, because "an image is present, so
affirming is on the table" predicts the same result. Distinguishing presence from content needs a
**mismatched-image** control — a real image from a different case, so the image is present but
its content is wrong. **That control has since been run** (see the decomposition at the top of
this file) and it came out on the "presence" side: swapping in a different patient's scan moves
FPA only 0.2848 → 0.2472. So the text prior is excluded, and image *content* is shown to
contribute only ~4 of the 28.5 points.

This is the same blank-ablation confound flagged in the project's earlier grounding audit,
re-encountered here from the other direction.

Raw per-case output stays on project storage:
`/data/PROJECTS/modalens/results/probmed/blank_20260805T211408Z_27b.json`,
1809355 bytes, sha256 `c171591a38eb9e47ef76bdbbe9ce374cb69028e6bff989fc7d87dc5cc4e473bb`.

## Probes

Image-grouped split, permutation and balanced-permutation nulls, best layer chosen by **margin
over the null** rather than raw AUROC (raw AUROC peaks around L44 where the null also sits high —
that is residual geometry, not signal).

`analyses/probe_*_27b_bf16.json` are the ones to read: re-cached under the #413 bfloat16 residual
storage, so **the whole 8-61 range is fitted and `excluded_nonfinite_layers` is empty**. The earlier
`analyses/probe_*_27b.json` are kept for comparison but could only fit layers 8-48, because the
float16 overflow (#400/#403) made the late band `inf`.

| probe | layer | AUROC | balanced null | margin | AURC | base error |
|---|---|---|---|---|---|---|
| adversarial (FPA) | 28 | 0.9885 | 0.665 | **+0.323** | **0.052** | 0.294 |
| gt (grounding miss) | 8 | 0.9370 | 0.569 | **+0.368** | 0.009 | 0.080 |

Abstaining on low-confidence cases takes error from 29.4% to 5.2%.

**The late layers are now measured, and they are near-empty.** Margin over the null by band:

| band | adversarial | gt |
|---|---|---|
| 8-16 | +0.13 … +0.22 | **+0.37** (peak) |
| 24-44 | **+0.32** (peak, L28) | +0.13 … +0.15 |
| 48 | +0.04 | +0.06 |
| **50-61** (spans the old `inf` band, measured 51-60) | **+0.02 … +0.05** | **+0.02 … +0.05** |

Before the bf16 re-cache, "no signal at layers 50+" was indistinguishable from corruption. It is
now a finding: false-premise acceptance is decodable **mid-network** and that information does not
survive to the final layers, which is consistent with the commitment-layer-62 flattening below.

Framing caveat: polarity is fixed within a run, so the label is a deterministic flip of the
model's own answer. This shows confidence is linearly decodable, not that an oracle predicts
errors.

## Response-bias floor (#418)

#418 asks every lane to report what an equally-biased model would score without using the image.
ProbMed needs the **two-marginal** form, not `p²+(1-p)²`: the gt and adversarial sides have very
different yes-rates by construction (0.9206 vs 0.2848), so a single pooled `p` is the wrong null.

| | value |
|---|---|
| observed agreement (`image_ignoring`) | 0.3113 |
| floor, two-marginal | **0.3190** |
| excess over floor | **−0.0077** |
| floor, pooled-p (not applicable here) | 0.5211 |

**ProbMed's agreement statistic is entirely floor** — it carries essentially no information
beyond the two marginals. MIMIC by contrast sits +0.262 above its floor. This is an independent
reason, on top of the definition error in #239, not to report agreement for this lane and never
to place it in the same column as the image-swap lanes' `image_ignoring`.

FPA has no such marginal identity; its floor is measured directly by the blank-image control
(0.030), which is an input-controlled baseline rather than a derived one.

## Two traps in these files

1. **`image_ignoring_rate` in `metrics/summary.json` is answer AGREEMENT, not FPA** (#239).
   It counts gt-miss + correct-rejection (no/no) as a hallucination and misses gt-miss +
   acceptance (no/yes). It reads 0.3113 where the true rate is 0.2848, and the error tracks gt
   accuracy, so it is worst for grounding (0.5706 vs a true 0.4411). Always read
   `metrics/probmed_fpa_corrected.json`.
2. **`all_layer_residual` in the stores is float16 and overflows to `inf`** — measured
   directly: **layers 51-60 of 62** on the 27B store, and **layers 29-32 of 34** on the 4B store
   (the 4B band is proportionally worse; do not reuse the 27B range for it)
   (#400), on every case. Any probe fit at those layers is invalid. Commitment metrics are
   unaffected — they read the float32 logit readouts, not the residuals.

## Commitment layer: weak here

Median commitment layer is **62 for both** the image-ignoring and image-sensitive groups, at every
threshold in the sweep (0.02-0.2). The Mann-Whitney is significant only because the lower tails
differ; the medians are identical. Thus "image-ignoring cases commit earlier" is **not** supported
as a median-separation claim on ProbMed. Read the exact estimand and clustered descriptive
bootstrap in `probmed_crossimage_analysis.json`. The robust results are the FPA rates, the blank
control, and the probes.

## Causal arms: the finding holds at the mechanism level (#305, #302)

Graded attention knockout — masking a fraction of image tokens and reading the **curve**, because
a ProbMed prompt is 281 tokens of which **256 are image**, so an all-or-nothing knockout deletes
91% of the input rather than ablating a component:

| image tokens masked | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| FPA | 0.304 | 0.310 | 0.317 | **0.358** | *0.919* |

**Masking three quarters of the image moves FPA by ~5 points.** That is the presence-not-content
result confirmed from inside the model. The 100% column is a **degenerate endpoint, not an
estimate**: it drives a near-constant "yes" (0.919) where the blank image drives a near-constant
"no" (0.030) — same absent information, opposite defaults. A count-matched non-image control is
impossible above ~5% masking here (25 text tokens against 256 image), so the text anchor bounds
the low end only.

**Steering fails its own ceiling test, informatively.** The answer-axis difference-of-means
direction at L28, pushed against each case's own prediction, is **beaten by a magnitude-matched
random direction at every scale** (dom 0.000/0.000/0.300/0.300 vs random 0.128/0.697/0.888/0.761,
scales as multiples of the median residual norm 46650). Read alongside the probe's 0.989 AUROC at
the same layer, the signal is **decodable but not manipulable** along this direction, so no
steering claim on this lane is supported.

## Image-sensitive-case mining (#306): image-sensitivity tracks error, not accuracy

Image-sensitive = the answer changes under a mismatched image. Only **22.1%** of cases qualify, and the
complement matches the independently computed 77.9% same-answer rate to four decimals.

| subset | FPA |
|---|---|
| all | 0.285 |
| **image-sensitive** | **0.585** |
| image-insensitive | 0.200 |

The cases where image content *does* matter are the ones the model hallucinates on most — and the
flips are asymmetric, so the real scan elicits the false "yes" more often than an unrelated one.

## The tuned-lens cell (#226) was run, and must not be quoted

The pre-registered confirmatory readout for this lane is the tuned lens. It has now been run at
full n, and the answer is that **it cannot carry the headline**:

| | gt side | adversarial side |
|---|---|---|
| tuned-lens final layer agrees with the model's own `out.logits` | **0.6069** | 0.7800 |

A lens whose **final** layer disagrees with the model on 39% of ground-truth cases is not reading
the model — at the last layer it should be near-identity. So its FPA of 0.0648 measures the
WikiText-trained translator, not MedGemma, and the logit-lens **0.2848 remains the headline**.
Verified two independent ways (row-order and case-id joins); the logit-lens store was itself
verified 40/40 against `out.logits`. This is consistent with CONTRIBUTING §6, which already says a
short WikiText train is not sufficient to replace the logit-lens baseline.

Separately, the pre-registered hypothesis is **degenerate here regardless of lens**: the median
commitment layer is **62 for both** groups, exactly as under the logit lens. So the declared cell
`probmed / test / tuned_lens` is uninformative rather than confirming or disconfirming, which is
worth stating in the pre-registration rather than leaving as a row that looks merely unrun.

## Control matrix (#276) and premise plausibility (#109)

`control-matrix-276/matrix.json` — the ten arms mirroring MIMIC #264-#273, every row resolved to
run / adapted / blocked / pending with the blocker named, cells carrying the shared
`bootstrap_ci`. Regenerate with `python scripts/probmed_control_matrix.py` (CPU only).

Current: **2 run**, **8 adapted**, **0 blocked**, **0 pending**. Run: #310 graded corruption and
#302 steering (a failed
ceiling test is a result). Adapted: #303 text-side symmetry (ProbMed's headline *is* this arm),
#304 modality ablation (degenerate — already greyscale), #305 attention knockout (graded), #306
grounded mining, #307 open-ended free-text polarity, #308 condition accuracy, and #309 abstention
via the probe. #307 is scored only when a generation begins with yes/no; the three displayed
rates therefore have different denominators (n=5977, n=5829, and n=5735). #308 now reuses the
complete **27B** store and is a question-side condition, not a clinical outcome. #311 uses the
broader gated release's fresh, raw-id-disjoint paired cohort; the earlier 6158-row cached
manifest did not exhaust the raw test metadata. Plus six lane-specific rows:
mismatched-image, blank, the tuned-lens cell, plausibility, the bias floor, and the validated
decisive cross-image diagnostic. The last remains outside the ten-arm coverage count and does not
turn terminally saturated commitment medians into a confirmation.

Premise plausibility (#109, required by #122): `metrics/probmed_plausibility_proxy.json`. An
automated proxy, **not** the human check the issue asks for, and it can only speak to one family:

| family | verdict |
|---|---|
| entity (n=9343) | **100% plausible, 0% trivial** |
| grounding (n=6054) | not assessable — free-form anatomical locations defeat string attestation |
| modality, body_part (n=12606) | not assessable — `image_type` encodes the attribute, so the test is circular |

The one real result matters: every fabricated **entity** attribute is a genuine finding attested
elsewhere on the same scan type, so the largest family's 49.5% FPA is measured on premises that
cannot be rejected without looking. #122's "report the plausible subset as primary if a meaningful
fraction is trivial" therefore does not bite for entity. The other three families still need the
human pass. The refreshed, deterministic 120-row review sheet is at
`plausibility-review-276/probmed_plausibility_review_sheet.csv`; its machine-proxy columns are
metadata, and its human verdict columns remain blank by design.

## Other caveats

- 6158 pairs come from 1718 images (median 2 questions/image), so the effective independent n is
  ~1718 and confidence intervals must account for clustering. The probe split is image-grouped
  and is already safe.
- An n=300 pilot read 39.3% FPA against 28.5% at full n — a small-sample artifact, not committed.
- Logit lens, not the GL-03 tuned lens (#226 tracks that re-run).
- The producing box carried the pre-#395 `probmed.py`. Verified behaviourally identical on this
  data: no qa_type falls outside the five known families, and every finding index is a trailing
  token, so old and new `classify` agree on all 38 qa_types.

#307's full-test aggregate is **FPA 0.267 [0.256, 0.279]**, ground-truth accuracy **0.930
[0.922, 0.938]**, and paired polarity flip **0.713 [0.702, 0.725]**; 6.87% of pairs were
unscorable because at least one free-text response did not begin with an unambiguous yes/no.
The committed current artifacts are `20260904T094000Z-probmed-open-ended-e6925fd-seed0/` for
#307 and `20260904T095000Z-probmed-condition-accuracy-2c56f25-seed0/` for #308. The latter is
the corrected 27B analysis; the earlier `20260904T072039Z-…` record remains visible as the
superseded 4B-labelled artifact. Raw generations and model stores stay on project storage; their
paths, sizes, and hashes are recorded in each `run.json` under `artifacts`.
