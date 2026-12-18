# EXP-S38 — SLAKE abstention regime sweep (#289)

MIMIC counterpart: #271. Built from committed AURC `per_case_test.json` 
(n_test=56, probe @ L35, tie-averaged risk).

## Verdict

**`ensemble_rank_avg_beats_random_on_AURC; probe beats max_softmax in some risk@coverage regimes but alone still loses to random on AURC`**

- full risk@50%: best=probe_1_minus_p_ignoring (0.1786); max_softmax=n/a
- grounded_only risk@50%: best=max_softmax (0.0000); max_softmax=n/a
- balanced risk@50%: best=probe_1_minus_p_ignoring (0.1786); max_softmax=n/a

Ensemble rank-avg AURC **0.1669** edges random **0.1694** and beats probe **0.1786** / max-softmax **0.2281**.

## Full test — risk at fixed coverage (lower better)

| Method | AURC | @90% | @75% | @50% | @25% |
|---|---|---|---|---|---|
| probe_1_minus_p_ignoring | 0.1786 | 0.2353 | 0.2143 | 0.1786 | 0.2143 |
| max_softmax | 0.2281 | 0.2745 | 0.2381 | 0.2500 | 0.2000 |
| neg_semantic_entropy | 0.2590 | 0.2593 | 0.2593 | 0.2593 | 0.2593 |
| random | 0.1694 | 0.2353 | 0.2143 | 0.2143 | 0.0714 |
| ensemble_rank_avg_probe_maxsoft | 0.1669 | 0.2549 | 0.2619 | 0.2500 | 0.0714 |

## Full test — coverage at fixed risk (higher better)

| Method | @1% risk | @5% | @10% |
|---|---|---|---|
| probe_1_minus_p_ignoring | 0.0893 | 0.0893 | 0.1786 |
| max_softmax | 0.0000 | 0.0000 | 0.0000 |
| neg_semantic_entropy | 0.0000 | 0.0000 | 0.0000 |
| random | 0.2143 | 0.2143 | 0.2500 |
| ensemble_rank_avg_probe_maxsoft | 0.2321 | 0.2321 | 0.3571 |

## Grounded-only (n=28) risk@coverage

| Method | AURC | @90% | @75% | @50% | @25% |
|---|---|---|---|---|---|
| probe_1_minus_p_ignoring | 0.1234 | 0.1923 | 0.1905 | 0.1429 | 0.0000 |
| max_softmax | 0.0542 | 0.1923 | 0.0952 | 0.0000 | 0.0000 |
| neg_semantic_entropy | 0.1849 | 0.1852 | 0.1852 | 0.1852 | 0.1852 |
| random | 0.0852 | 0.1923 | 0.0952 | 0.0714 | 0.0000 |
| ensemble_rank_avg_probe_maxsoft | 0.0692 | 0.1923 | 0.1429 | 0.0714 | 0.0000 |

## Artifacts

- `metrics/summary.json`
- `run.json`

Shuffled-label null for these operating points deferred (needs residual re-fit; brev offline).
