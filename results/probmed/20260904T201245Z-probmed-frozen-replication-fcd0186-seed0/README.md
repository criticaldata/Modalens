# ProbMed #311 frozen-protocol replication (adapted question swap)

Status: completed.

This record is the ProbMed-specific adaptation of the frozen replication arm. ProbMed changes
the question while holding the image fixed; it is not an image-swap replication. The cohort was
selected from the broader test release using a raw-id-disjoint rule against every cached ProbMed
store, so the 20,502 paired groups and 4,531 image groups were not reused from the earlier
6,158-pair runs.

## Configuration

- Model: `google/medgemma-27b-it`
- Revision: `2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f`
- Readout: final-layer logit-lens argmax over `yes`/`no`
- Pairs: 20,502 (41,004 cases)
- Image groups: 4,531
- Bootstrap: 10,000 percentile resamples over image groups, seed 0
- Producing commit: `fcd01863746dff0a7469c9cd1490b9a328855fbf`

## Results

| quantity | estimate | 95% CI |
|---|---:|---:|
| Ground-truth accuracy | 0.7848 | [0.7775, 0.7919] |
| False-premise acceptance | 0.3728 | [0.3661, 0.3795] |
| Question-side answer flip | 0.5595 | [0.5528, 0.5662] |
| Answer agreement | 0.4405 | [0.4338, 0.4472] |

The commitment fields are retained as a secondary diagnostic. They should not be pooled with
the image-swap `image_ignoring` or EV-01 quantities from the other dataset lanes.

This fresh cohort is not a resampling of the earlier 6,158-pair 27B cohort. Its point estimates
are lower for ground-truth accuracy (0.7848 vs 0.9206), higher for false-premise acceptance
(0.3728 vs 0.2848), and lower for question-side flips (0.5595 vs 0.6887). We therefore treat
this as an external-cohort replication of the adapted question-swap arm, not as a pooled estimate
or a direct reproduction of the earlier sample.

The committed bundle contains the aggregate summary, per-case table, pairing and cohort
provenance, execution command log, environment capture, run record, and checksums. Raw images,
generated model text, and GPU stores are not committed.

## Provenance notes (PR #473 review)

- `run.json` was hand-edited after the `fcd0186` aggregate wrote it: the run id was normalized
  from `20260904T000300Z` to the aggregate start `20260904T201245Z`, the recorded command was
  expanded from a placeholder to the full aggregator argv, `execution_commands.txt` and the
  fresh-versus-cached limitation were added, and the disclosures in this section were added.
  Re-running the recorded aggregate line reproduces the metrics and the `metrics/` hashes, not
  this exact `run.json`.
- The two GPU slice commands in `execution_commands.txt` are disclosed reconstructions, not a
  captured shell log; the run ids they cite were assigned at the fix commit after the GPU runs.
  The GPU wall-clock of the 41,004 forward passes is not recorded; `started_at`/`finished_at`
  cover only the two-minute CPU aggregation.
- `cohort_summary.json` and `pairing.json` were amended after the aggregate (pre-filter cohort
  count 26,853; raw-id rather than image-path disjointness made explicit). Each carries a
  `provenance_note` and both were re-hashed in `run.json` and `checksums.sha256`.
- The batched renderer that produced the slice stores (`render_batch`, `--batch-size 16`) is
  pinned by `tests/test_render.py` against the scalar path on a right-padded fake; the recorded
  scalar-versus-batched concordance on the real checkpoint is a separate run record.
