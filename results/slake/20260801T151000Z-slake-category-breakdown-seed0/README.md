# SLAKE per-category grounding breakdown (#185)

Apples-to-apples with MIMIC per-finding (#79). Joins the full-pool logit store
(`20260724T094047Z-slake-full-logit-seed0`, N=186, meta matched
186/186) to SLAKE row fields.
Driver: `scripts/run_slake_category_breakdown.py`.

Commitment medians use `partition_commitment` over image-ignoring cases
(never-diverged layer-0 sentinels excluded; still-apart mapped to n_layers=62).
Overall ignoring pool: 96 cases, of which 22 never diverged (22.9%) and 74 have
a real commitment depth (median **62 of 62**).

## Overall

| Flip rate | Conc. accuracy | Ignoring rate |
|---|---|---|
| 48.4% | 71.0% | 51.6% |

## By content_type (most → least flip)

| Content type | n | Flip [95% CI] | Conc. acc | Med. commit L (ignoring, partitioned) |
|---|---|---|---|---|
| Organ | 42 | 0.810 [0.69–0.90] | 0.857 | 62 |
| Modality | 20 | 0.800 [0.60–0.95] | 0.900 | 62 |
| Plane | 8 | 0.500 [0.12–0.88] | 0.750 | 35.5 |
| Position | 10 | 0.400 [0.10–0.70] | 0.700 | 62 |
| Abnormality | 50 | 0.360 [0.24–0.50] | 0.640 | 61.5 |
| KG | 54 | 0.259 [0.15–0.39] | 0.593 | 61 |

**Organ / Modality** flip ~80%; **KG / Abnormality** flip ~26–36%. Matches the #178
coarse-vs-fine audit hypothesis. Flip/accuracy cells are unchanged from the
pre-partition run; only commitment medians moved (previously several cells
reported 0 from never-diverged contamination).

## By body part (`location`)

| Location | n | Flip [95% CI] | Conc. acc | Med. commit L |
|---|---|---|---|---|
| Pelvic Cavity | 10 | 0.600 [0.30–0.90] | 0.700 | 54 |
| Brain_Tissue | 27 | 0.593 [0.41–0.78] | 0.815 | 36 |
| Lung | 60 | 0.517 [0.38–0.63] | 0.700 | 61.5 |
| Brain | 4 | 0.500 [0.00–1.00] | 0.750 | — |
| Brain_Face | 16 | 0.438 [0.19–0.69] | 0.750 | 60 |
| Abdomen | 46 | 0.435 [0.28–0.59] | 0.717 | 62 |
| Neck | 16 | 0.375 [0.12–0.62] | 0.500 | 62 |
| Chest_lung | 6 | 0.333 [0.00–0.67] | 0.833 | 60.5 |

## By modality

| Modality | n | Flip [95% CI] | Conc. acc | Med. commit L |
|---|---|---|---|---|
| MRI | 31 | 0.581 [0.42–0.74] | 0.806 | 49 |
| CT | 105 | 0.467 [0.37–0.56] | 0.705 | 62 |
| X-Ray | 50 | 0.460 [0.32–0.60] | 0.660 | 61 |

## Answer type

Pilot is English CLOSED yes/no only — `answer_type` is effectively constant (see summary JSON).

## Artifacts

- `metrics/summary.json` — full cells + rankings + never-diverged counts
