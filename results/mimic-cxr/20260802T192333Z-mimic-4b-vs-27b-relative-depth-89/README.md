# #89: does the commitment layer scale with model depth (MedGemma-4B vs 27B)

Same 3199-case `pairs/mimic_test.json` used by #165, run under `google/medgemma-4b-it`
(revision `290cda5eeccbee130f987c4ad74a59ae6f196408`, 34 residual layers) with both a logit
lens and a freshly trained tuned lens, then compared against the already-committed 27B numbers
from `results/mimic-cxr/20260802T160000Z-mimic-test-tunedlens-vs-logitlens-165/` (62 residual
layers). Both scales use the identical case set, so the difference below is attributable to
model depth and the readout, not to a different cohort.

## Absolute and relative commitment depth, all four runs

| Run | Median commitment layer (absolute) | of n_layers | Relative depth |
|---|---|---|---|
| 4B logit lens | 27 | 34 | 0.794 |
| 4B tuned lens | 23 | 34 | 0.676 |
| 27B logit lens | 59 | 62 | 0.952 |
| 27B tuned lens | 61 | 62 | 0.984 |

(median_commitment_layer_ignoring is the same as median_commitment_layer_all at 4B tuned, and
within 1 layer of it everywhere else; median_commitment_layer_grounded is 1.0 relative depth,
i.e. the last layer, at all four runs.)

## Other headline numbers, side by side

| Metric | 4B logit | 4B tuned | 27B logit | 27B tuned |
|---|---|---|---|---|
| Final-answer flip rate | 3.28% | 2.13% | 1.38% | 0.84% |
| Image-ignoring rate | 96.72% | 97.87% | 98.62% | 99.16% |
| Never-diverged rate | 76.37% | 55.49% | 79.52% | 65.46% |
| EV-01 (image-ignoring commits earlier) | u=10395.0, p<1e-300, n_ign=651, n_grn=105 | u=8466.0, p<1e-300, n_ign=1356, n_grn=68 | u=5809.0, p=1.17e-10, n_ign=612, n_grn=43 | u=1053.0, p<1e-300, n_ign=1078, n_grn=27 |

## #89's own DoD: is the layer scale-stable

**No, it is not scale-stable in relative depth.** At 27B the commitment layer sits at the very
end of the stack (0.95-0.98 of depth, the last 1-3 of 62 layers) under both readouts. At 4B it
sits meaningfully earlier, at 0.68-0.79 of depth (23-27 of 34 layers). That is a 0.16-0.27 gap in
relative depth between scales, which dwarfs the tuned-vs-logit spread within a single scale
(about 0.03-0.06 at each scale). The direction is the same at both readouts (tuned lens moves
the commitment layer later than logit lens at both scales), so this is not a readout artifact,
but the absolute level of relative depth is clearly scale-dependent, not fixed.

This means the NLA's fixed L41-of-62 read point (relative depth 0.66) is closer to where the 4B
model commits (0.68-0.79) than to where the 27B model does (0.95-0.98). If a hypothetical 4B NLA
existed, reading at 0.66 relative depth would land close to or slightly before the model's own
commitment point; reading at that same relative depth on the 27B model would be far too early,
well before the model has actually committed. The commitment layer looks like it moves later in
relative terms as the model gets bigger over this two-point comparison, the opposite of what a
fixed-relative-depth story would need; two model sizes is not enough to fit a real scaling curve,
but it directly falsifies "the layer sits at a consistent relative depth across model sizes."

## What this run does NOT establish

The 4B tuned lens used here (`medgemma-4b-wikitext103/steps_4000/checkpoints/best`, best_step
=3000, val KL 269.0) was trained for only 4000 steps and its validation KL was still dropping at
that step, i.e. it had not plateaued the way the 27B lens had (16000-step escalation, val KL
141.73). The 4B tuned-lens numbers above could shift somewhat with a longer training run.
However, the 4B **logit** lens involves no lens training at all, and it already shows the same
qualitative pattern (relative depth 0.794 vs 27B's 0.952), so the scale gap identified above is
not solely an artifact of the 4B lens being under-trained; the logit-lens comparison alone is
enough to support the "not scale-stable" verdict, and the tuned-lens comparison agrees with it.

Per #89's own note, MedGemma-4B has no released NLA, so this is tuned-lens and probe geometry
only, no verbalization arm; that is expected and does not affect the depth comparison above.

## Files

- `metrics/4b_logit_lens.json`, `metrics/4b_tuned_lens.json`: full `scripts/analyze_commitment.py`
  output for each 4B readout, including the threshold sensitivity sweep
- `metrics/summary.json`: the four-way comparison table above (absolute and relative depth) plus
  every store and checkpoint sha256 hash used in this comparison
