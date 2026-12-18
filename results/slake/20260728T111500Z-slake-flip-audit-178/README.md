# SLAKE qualitative flip-case audit (#178)

CPU-only apples-to-apples with MIMIC EXP-M56 (#166). Source: full-pool logit lens
`20260724T094047Z-slake-full-logit-seed0` (186 cases).

## Headline

| | |
|---|---|
| Flips | **90/186 (48.4%)** |
| Swap-groups that flip | **45/93** (always both members) |
| Flips that track gold | **84/90** |
| Inverted polarity | **6/90** (3 reciprocal pairs) |
| `swap_source` | all `same_patient` |

## Flip rate by question category (full pool)

| Category | Flips / pool | Rate |
|---|---|---|
| organ presence | 26/34 | **76.5%** |
| modality / plane | 20/28 | **71.4%** |
| body region | 12/18 | **66.7%** |
| health / normality | 8/14 | **57.1%** |
| organ-function paraphrase | 12/46 | 26.1% |
| pathology / finding | 10/38 | 26.3% |
| system membership | 2/8 | 25.0% |

## Patterns

1. **Coarse vs fine.** Flips concentrate on coarse visual questions (which organ is in
   frame; CT vs MRI vs X-ray; chest vs head). Pathology findings and system-membership /
   function paraphrases flip ~3× less often.
2. **When it flips, it usually tracks gold.** 84/90 answer pairs follow the gold
   polarity under the swap — image use is not just noise.
3. **Swap-group symmetry.** No one-sided flips: if the yes-case flips, its paired
   no-case flips too (45/45).
4. **Inverted trio.** Three reciprocal pairs flip but get polarity wrong:
   “perceive things”, “contain colon”, “pneumonia … lower right lung”. Still
   image-sensitive; wrong direction.

## Candidate hypotheses (for later tests)

- **H1 (coarse visual):** image-swap sensitivity is driven by coarse visual properties
  more than by fine pathology — testable via #185 per-category / #176 nulls / #180 dose.
- **H2 (accurate when used):** when the final answer flips, MedGemma usually uses the
  image correctly on this pool — contrasts with low MIMIC flip rates; frames SLAKE as
  the high image-sensitivity lane.
- **H3 (symmetric swaps):** flip events are properties of the question+image-pair, not
  of gold label alone.

## Artifacts

- `metrics/summary.json` — aggregates + hypotheses
- `metrics/flip_cases.json` — all 90 flips with question text, preds, category, study ids
  (SLAKE is public; no PHI)
- Source readouts on cluster (sha256 in `run.json`)
