# VQA-RAD headline under the GL-03 tuned lens (#252)

Mirrors MIMIC EXP-M55 (#165): the same 52-case pool read through the GL-03 tuned
lens (wikitext103, 2k steps, best checkpoint) and through the logit lens, with the
commitment statistics computed by the same `analyze_commitment.py` pass on both
stores. Fresh forwards for the tuned store; final row from the model's own logits
(#382/#388); commitment via `partition_commitment` (#241) on both sides.

| metric | tuned lens | logit lens |
|---|---|---|
| image-ignoring rate | 0.654 | 0.385 |
| prediction flip rate | 0.346 | 0.615 |
| never-diverged rate | 0.115 | 0.038 |
| median commitment layer (all) | 61.0 | 62.0 |
| median commitment layer (ignoring) | 59.0 | 62.0 |
| EV-01 p_less | <1e-4 | 0.0284 |
| probe OOF balanced acc, median over layers | 0.685 (range 0.474-0.871) | see committed lane bundle |

## Read

The headline survives the lens swap directionally: commitment is late, EV-01 keeps
its sign, and the ignoring probe sits above its 0.5 null at most depths (median 0.685 over layers; the 0.871 max is a maximum over ~62 layers and upward-biased). What moves is the split
itself: the tuned lens reads 18/52 flips where the logit lens reads 32/52, so the
ignoring rate nearly doubles (0.385 to 0.654). This is a property of the readout,
not a new model behaviour: the tuned-lens flip rate reproduces the July exploratory
eval (0.346) exactly, now on the corrected readout path. Any cross-lane statement
about the ignoring rate has to name its lens; the two are not interchangeable.

n=52 is the entire admissible pool, so one case is about two percentage points on
any rate and no finer split is powered.
