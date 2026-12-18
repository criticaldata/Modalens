# EXP-S33 — SLAKE modality ablation (#284)

MIMIC counterpart: #266 / EXP-M60. Four fresh MedGemma forwards on the 186-pair pool
with fixed ``out.logits`` readout (#388).

| Condition | Accuracy | Yes-fraction |
|---|---|---|
| Concordant (image+question) | **71.0%** [64.5%, 77.4%] | 0.554 |
| Question-only (blank+question) | **50.0%** [43.0%, 57.0%] | 0.161 |
| Image-only (image+neutral) | **50.0%** [43.0%, 57.0%] | 1.000 |
| Both-dropped (blank+neutral) | **50.0%** [43.0%, 57.0%] | 1.000 |

**Image adds accuracy** (concordant − question_only, paired): **21.0%**
[11.8%, 30.1%].

Blank leaves the answer unchanged on **55.4%** of cases
(matches the earlier #181 blank-image text-prior rate ~55%).

## Read

- Full prompt sits at the known 71% concordant accuracy.
- Blanking the image drops accuracy to chance (50%) with a **no**-heavy prior (yes-frac 0.16).
- Dropping the real question (image-only / both-dropped) collapses to a pure **yes** prior
  (yes-frac 1.0) — the answer is not carried by the image alone under a content-free demand.
- So the question is doing the heavy lifting for the yes/no decision; the image still adds
  ~21 pp over question-only when both are present.

Driver: `scripts/run_slake_exp_s33_modality_ablation.py`.

## Artifacts

- `metrics/summary.json`
- `metrics/per_case.json`
- `run.json`
