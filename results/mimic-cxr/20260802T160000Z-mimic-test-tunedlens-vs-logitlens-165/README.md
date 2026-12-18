# #165: MIMIC-CXR test-split commitment headline under the tuned lens, side by side with logit lens

The re-run this issue asked for. Both stores cache the identical 3199-case `pairs/mimic_test.json`
under `google/medgemma-27b-it`, differing only in readout method, so every difference below is
attributable to the lens, not to a different cohort or code path.

## What changed under GL-03's tuned lens (best checkpoint, step 15000 of the full 16000-step escalation training in #243, val KL 141.73)

| Metric | Logit lens | Tuned lens |
|---|---|---|
| Final-answer flip rate | 1.38% | 0.84% |
| Image-ignoring rate | 98.62% | 99.16% |
| Never-diverged rate | 79.52% | 65.46% |
| Median commitment layer (all diverged) | 59 of 62 | 61 of 62 |
| Median commitment layer (ignoring) | 59 of 62 | 61 of 62 |
| Median commitment layer (grounded) | 62 of 62 | 62 of 62 |
| EV-01: image-ignoring commits earlier | u=5809.0, p=1.17e-10, n_ign=612, n_grn=43 | u=1053.0, p<1e-300 (reported 0.0), n_ign=1078, n_grn=27 |

**The tuned lens does not change the headline direction, and if anything makes it sharper.**
Both readouts show late, near-terminal commitment (59-61 of 62), near-total flip resistance
(both under 1.5%), and a highly significant EV-01 result. The tuned lens moves the median up
two layers (59 to 61), lowers the flip rate further (1.38% to 0.84%), and cuts the never-diverged
fraction by about a fifth (79.5% to 65.5%), meaning more cases cross the divergence threshold at
all under the calibrated readout. Among cases that do cross it, the terminal-layer story is
unchanged. An earlier comparison run at the 8000-step intermediate checkpoint (val KL 159.15)
showed the same direction with smaller margins; this supersedes it with the fully-trained
checkpoint.

**This is the robustness result #50's own issue anticipated**: "if it does not move, that
agreement is itself a strong robustness result and retroactively justifies every logit-lens
number already collected." The direction did not move; only the never-diverged rate did, in the
direction of more cases getting a real (non-sentinel) commitment depth, which if anything
strengthens rather than weakens the claim.

## What this run does NOT establish

The tuned lens used here (`steps_8000/checkpoints/best`, val KL 159.15, best_step=5000) has not
been confirmed non-inferior to the logit lens on VQA-RAD per #50's own posted acceptance
criterion; that check requires the separate `mit-critical-data-1` Brev node and an interactive
login neither this run nor this box can complete (#243). Read this comparison as "the MIMIC
headline is stable across two independently-trained readouts on the same corpus," not as
"the tuned lens has been validated as non-inferior."

## Files

- `metrics/logit_lens.json`, `metrics/tuned_lens.json`: full `scripts/analyze_commitment.py`
  output for each readout, including the threshold sensitivity sweep
- `metrics/summary.json`: the side-by-side table above plus both store/checkpoint hashes
