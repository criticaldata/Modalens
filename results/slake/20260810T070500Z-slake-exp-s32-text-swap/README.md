# EXP-S32: SLAKE text-side perturbation (question-swap) (#283)

**Superseded by** [`20260904T114000Z-slake-exp-s32-text-swap-rerun-59e0494-seed0`](../20260904T114000Z-slake-exp-s32-text-swap-rerun-59e0494-seed0), the same driver re-run on 2026-09-04 with
the manifest and pairs committed. Its `metrics/per_case.json` is byte-identical to this one
(sha256 `b928366db1e3`, 87848 bytes); only `summary.json` differs. This record
is kept as the first pass and is not current. Its `run.json` was rewritten to
`schemas/run.schema.json` on 2026-09-05 without a rerun; no number changed.

MIMIC counterpart: #265 / EXP-M59. **Adapted:** SLAKE has no report, so the
text-side arm holds the image and swaps the question (roll-by-1 derangement,
skipping same-question yes/no partners). Fresh `out.logits` readout (#388).

| Side | Answer-change / flip rate | vs independent-reroll reference |
|---|---|---|
| Question-swap (hold image) | **41.9%** [34.9–48.9%] | 84.9% |
| Image-swap (hold question, from store) | **48.4%** [41.4–55.9%] | 97.9% |
| Text − image (paired) | **−6.5 pp** [−16.1 – +3.2] | CI includes 0 |
| Baseline yes-share → independent reroll | p=0.554 → **49.4%** | `1-(p²+(1-p)²)` |

Baseline fresh accuracy **71.0%**; agrees with committed store on **100%** of cases.

## Read

For a baseline yes-share of p=0.554, two independent Bernoulli draws would
differ at rate **49.4%**. This is a scrambling reference, not a hard ceiling:
a systematic inversion could produce a change rate of 100%. The image-swap
rate is 97.9% of this independent-reroll reference, while the question-swap
rate is 84.9%. The two arms therefore both approach answer decorrelation, but
the paired result does not establish equivalence; its CI still allows a real
10–15 pp image-over-text gap at this n.

The baseline and image-swap predictions each contain 103 yes answers out of
186, so the near-independent-reroll reading is not caused by a marginal shift.

Image-swap rates come from the July 24 store (pre-#388 cache). Fresh baseline
matches cached concordant answers on all 186 cases; discordant finals were not
re-read under `out.logits`.

Driver: `scripts/run_slake_exp_s32_text_swap.py`.

## Artifacts

- `metrics/summary.json`
- `metrics/per_case.json`
- `run.json`
