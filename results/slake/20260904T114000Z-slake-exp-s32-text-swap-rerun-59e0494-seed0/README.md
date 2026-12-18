# EXP-S32: SLAKE text-side perturbation rerun (#283)

This is the full 186-case rerun of the adapted SLAKE counterpart to MIMIC #265. SLAKE has no
report field, so the text-side intervention holds the image fixed and swaps in a question from a
different question group. The donor derangement and the answer-change rule are frozen in
`scripts/run_slake_exp_s32_text_swap.py`.

Results:

- question-swap answer-change: **41.9%** [34.9%, 48.9%]
- image-swap answer-change on the same cases: **48.4%** [41.4%, 55.9%]
- paired question-minus-image difference: **−6.5 pp** [−16.1, +3.2]
- independent-reroll reference: **49.4%**

The paired interval includes zero, so this run does not establish equivalence. It supports the
narrower statement that both perturbations approach answer decorrelation under this adapted
protocol. The source 97 MB logit-lens cache is external and is identified by hash in `run.json`.

The question swap also moves the answer marginal while the image swap does not: counted from
`metrics/per_case.json`, 103 of 186 baseline answers are yes, 103 of 186 after the image swap
(with 90 individual flips), and 83 of 186 after the question swap (`baseline_yes_fraction`
0.554, `question_swap_yes_fraction` 0.446 in `summary.json`). The image swap decorrelates at a
fixed marginal; the question swap shifts the marginal toward no.

This record supersedes `20260810T070500Z-slake-exp-s32-text-swap-aba3413e-seed0`
(directory `../20260810T070500Z-slake-exp-s32-text-swap`), the first pass of the same driver. The
rerun's `metrics/per_case.json` is byte-identical to that record's (sha256
`b928366db1e3`, 87848 bytes), which is what a greedy forced-choice readout over a fixed
cache and a fixed donor rule should give; only `summary.json` differs.

Artifacts are the summary, per-case records, and the exact manifest/pairs inputs used by the
runner. The run was executed on Brev GPU 3 with `out.logits` and the pinned MedGemma revision.
