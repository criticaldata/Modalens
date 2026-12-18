# EXP-S36: SLAKE open-ended generation rerun (#287)

This is the full 186-case rerun of the adapted SLAKE counterpart to MIMIC #269. It uses greedy
free generation with the frozen keyword mapping rule and a maximum of 96 new tokens. The
position-0 probability floor remains a diagnostic: it abstains on every mapped response under
free prose, so the primary matrix quantity is accuracy among keyword-mapped responses.

Results:

- keyword-mapped accuracy: **77.5%** [69.4%, 84.7%], 111/186 mapped cases
- unmapped rate: **40.3%** [33.3%, 47.3%]
- generation cap-hit rate: **58.1%** [51.1%, 65.1%]
- mapped-answer agreement with the constrained greedy readout: **89.2%** [82.9%, 94.6%]
- position-0 floor abstention: **100%**

## Mapping is selected on the token cap

Whether the frozen rule can map a generation depends on whether the generation ran out of
tokens, so the mapped subset is not a random 111 of 186. Cross-tabulating the 186 rows:

| | mapped | unmapped | total |
|---|---:|---:|---:|
| hit the 96-token cap | 45 | 63 | 108 |
| did not hit the cap | 66 | 12 | 78 |

The unmapped rate is 58.3% among cap-hit rows against 15.4% among completed rows. Inside the
mapped subset, accuracy is **62.2%** [48.9%, 75.6%] on the 45 cap-hit rows (28 correct) against
**87.9%** [78.8%, 95.5%] on the 66 completed rows (58 correct), so the headline 77.5% is a
mixture of two halves that differ by 26 points, and which half a case lands in is decided by
the cap. Mapped labels are 7 yes / 38 no on cap-hit rows against 37 yes / 29 no on completed
rows, while the ground truth is balanced 93 / 93: the rule's "not anywhere" clause gives longer
text more chances to map to no. Six of the 75 unmapped texts contain a standalone yes or no
that the leading-token rule cannot read (for example `slake-4303-b41730372a7a` ends "So, yes,
the picture contains the organ" with ground truth yes, and `slake-3233-fb89e41502ec` says
"there is no femoral head visible" with ground truth no). The rule is frozen and is not
changed here.

Because of this selection, `accuracy_mapped` is not comparable to lanes scored on a whole
cohort. `matrix_row` carries both halves, the cap-hit rate and
`comparable_to_full_cohort_lanes: false`, so the #274 table cannot read 77.5% as SLAKE's
open-ended accuracy. The same numbers are in `metrics/summary.json` under
`selection_by_token_cap` and as scalars in `run.json` under `metrics`.

The result supports only the bounded claim about the frozen keyword-mapped subset; it is not
evidence that all generated prose was complete or that the keyword rule is a clinical
evaluator. The source logit-lens cache is external and is identified by hash in `run.json`.

## Provenance

Generation ran on Brev GPU 4 (MedGemma 27B, greedy, 96-token cap) with the driver at
`49e8f569`, as the original record states; `metrics/per_case.json` is that output and is
unchanged. `metrics/summary.json` was re-scored from the committed per-case rows with
`--per-case` at the commit named in `run.json` `git_commit`, after checking that every stored
`mapped_label`, `hit_token_cap` and `abstained` flag reproduces from its row. The re-score
reproduces every previously committed value, bootstrap intervals included, and adds the
selection split. The driver's generation path is byte identical from `49e8f569` through that
commit; only the summary reporting changed. This record supersedes
`20260811T093000Z-slake-exp-s36-open-ended-f6cbc7cb-seed0`, the 12-token run.

Artifacts are the summary, per-case records, and the exact manifest/pairs inputs.
