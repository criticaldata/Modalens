# EXP-S36: SLAKE open-ended generation, 12-token cap (#287; superseded, invalid for claims)

MIMIC counterpart: #269 / EXP-M63. Free greedy generation with a 12-token cap hard-coded in
the driver at `f6cbc7cb`, scored with the frozen VQA-RAD keyword rule. The position-0 yes/no
floor (0.5) is a diagnostic only, since free prose never clears it.

## Status

**Superseded by `20260904T114000Z-slake-exp-s36-open-ended-rerun-49e8f56-seed0`, the 96-token rerun, and
invalid for quantitative claims.** The run id and directory were renamed from
`20260811T093000Z-slake-exp-s36-open-ended` to the schema pattern
(`<timestamp>-<dataset>-<method>-<short sha>-seed<N>`) when the record was rewritten to
`schemas/run.schema.json`; `metrics/summary.json` and `metrics/per_case.json` are the original
files, unchanged.

The 12-token cap decided what the rule could map: 103 of the 105 unmapped generations end
mid-sentence without terminal punctuation, and none of the 105 contains a standalone yes or no
anywhere, so the 81 mapped cases are the ones that happened to open with "Yes," or "No,".
Accuracy among them is accuracy on a self-selected 44% of the cohort, not a cohort number. The
values below are historical provenance only.

| Metric | Value |
|---|---|
| Accuracy among keyword-mapped | 77.8% [67.9%, 86.4%] (n=81) |
| Unmapped rate | 56.5% [49.5%, 63.4%] |
| Unmapped generations ending without terminal punctuation | 103 of 105 |
| Unmapped generations containing a standalone yes or no | 0 of 105 |
| Pos-0 floor abstention | 100% (max p_ans 2.78e-04) |
| Accuracy under floor (answered) | null (n=0); floor unusable for free prose |
| Agreement with constrained greedy (mapped) | 98.8% [96.3%, 100%] |
| Constrained greedy accuracy | 71.0% [64.5%, 77.4%] |

## Read

Free generation opens with prose ("Based on the image..."), so position-0 mass on
{yes, no} is about 1e-4 and the frozen 0.5 floor abstains every case. That abstention
criterion contradicts the keyword rule, which maps 81/186 texts by looking beyond token 0; all
81 mapped cases are also floor-abstained. The floor result documents that the VQA-RAD #269 gate
does not transfer to free-prose MedGemma; it is not a model abstention rate. That negative
result survives in the rerun.

Driver: `scripts/run_slake_exp_s36_open_ended.py` (the cap became `--max-new-tokens` at
`49e8f569`; the rerun used 96).

## Artifacts

- `metrics/summary.json` (original, unchanged)
- `metrics/per_case.json` (original, unchanged; no per-row token counts)
- `environment.txt` (transcribed from the original record's environment block)
- `run.json`
