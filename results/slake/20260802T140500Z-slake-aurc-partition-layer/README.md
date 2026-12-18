# SLAKE abstention / AURC — partitioned layer select (#174 / #214)

Canonical artifact after Seb/Quang review. Contaminated L0 run is **not** on this
branch. Driver: `scripts/run_slake_aurc.py`.

## Verdict

**Null / negative vs random** on n_test=56. Probe beats confidence baselines under
**tie-averaged** AURC, but loses to random.

| Method (keep-confidence) | AURC ↓ (tie-averaged) |
|---|---|
| random | **0.1694** |
| probe_1_minus_p_ignoring | 0.1786 |
| max_softmax | 0.2281 |
| one_minus_confidence_deferral | 0.2281 |
| neg_semantic_entropy | 0.2590 |

- Greedy accuracy (full / test): **68.8%** / **75.0%**
- Commitment median (ignoring, diverged): L62 → clamped to residual **L61**
- Selected probe layer: **L35** (`heldout_train_auroc`; 0.859 vs 0.805 at L61; margin 0.02)
- Prior L0 artifact (in-sample AUROC=1.0, probe AURC 0.1226) retracted — invalid layer selection
- Naive argsort AURC is order-dependent under heavy max-softmax / SE ties; this table uses
  average risk within tied confidence blocks

## Artifacts

- Cluster: `/data/PROJECTS/modalens/runs/20260802T140500Z-slake-aurc-partition-layer/`
- `metrics/summary.json`
- `metrics/per_case_test.json`
- `run.json`
