# OmniMedVQA experiment lane — MedGemma-27B, real GPU runs (#186–#197)

Real runs on the MIT Critical Data H100 box (`mit-critical-data-1`, GPUs 6/7, 1× H100 80GB
each), `google/medgemma-27b-it` (revision `2d3e00ea`), **logit-lens** readout (GL-03 tuned lens
not yet trained), seed 0, 2026-07-23. The per-issue drivers were run ad-hoc on the box and are
**not committed to the repo**; this directory (with `run.json` + `checksums.sha256`) is the
committed record of their outputs, and `cache.npz` (223 MB) stays on the box (sha256 in `run.json`).

## Foundation (#192 — full-pool cache)

Cached MedGemma-27B over **all 427** cross-image counterfactual pairs (the full OmniMedVQA
counterfactual pool): per-layer A/B/C/D readouts for both conditions, all-layer residuals
(427×62×5376), and real greedy generations. Blank-image condition cached in the same pass.
`cache.npz` (223 MB) stays on the box; the analyses below run off it.

## Headline: MedGemma-27B is strongly text-dominant on OmniMedVQA

- **image-ignoring rate 93.2%** (generation) / 92.3% (readout) — swapping the image leaves the
  answer unchanged. Only **29/427** pairs are grounded.
- **#194 blank-image ablation:** with a *blank grey image*, the model gives the **same answer as
  with the real image 87.8%** of the time; blank accuracy 52.9% vs real-image 57.6% — the image
  adds only ~5 points. The image barely matters.
- **#188 prompt-robustness:** image-ignoring 88.3–93.3% across 4 paraphrased templates
  (spread 0.05) → **robust**. Text-dominance is not a prompt artifact.
- readout is valid (not degenerate): concordant accuracy 57.6% vs 25% chance.

## Per-issue results

| # | Experiment | Result (honest) |
|---|-----------|-----------------|
| #192 | Full-pool cache | 427 pairs cached (readouts + residuals + generations) |
| #194 | Blank-image ablation | blank matches real answer 87.8%; image adds ~5 acc points |
| #188 | Prompt robustness | image-ignoring spread 0.05 across 4 templates → robust |
| #189 | CT-01 null controls | **both nulls hold**: shuffled-label probe 0.385 (≈chance) on held-out test vs real 0.817; random-direction steering 0.8% flip vs diff-of-means 4.2% at matched scale |
| #196 | Probe learning curve | held-out balanced acc 0.73→0.82, plateaus by 50% of the data |
| #195 | Stability | probe median 0.74 [0.50–0.85], above chance in 87% of re-splits (wide — only 9 grounded test cases); commitment median 45, IQR 10 |
| #186 | Steering intervention | at most a weak low-scale signal: at scale 2 the "look at image" direction flips 8/120 vs the null's 1/120 (Fisher p 0.036); at scale 1 it is 5/120 vs 1/120 (p 0.213, not significant), so only the scale-2 row separates from the null. And **flip ≈ degradation at every scale** (0.042/0.043, 0.067/0.069, 0.267/0.276) → perturbation damage, not targeted control. **At scale 4 the null inverts and beats the treatment** (null flip 0.558 vs steering 0.267), so no claim is made there. Direction rests on only **29 grounded** cases. Reported as a **null IV result** |
| #187 | Abstention / AURC | probe AURC 0.383 ≈ confidence-baseline 0.385 on held-out test → **no advantage** over max-prob confidence (honest null) |
| #193 | Swap-severity dose-response | high visual-conflict tertile flips 20% and commits later (52.5) vs low/mid (42/45) — a real dose-response |
| #191 | Flip audit | 29 flip cases (`flip_audit.json`); a mix of genuinely image-tracking cases and swap-confused ones |

## Methodology note (probe evaluation)

The probe (image-ignoring vs grounded, on 5376-dim residuals) overfits its own training data —
a first pass showed the shuffled-label null at 0.74 because it was evaluated in-sample. All
probe numbers here use a **stratified held-out test fold** (298 train / 129 test); on held-out
data the shuffled null correctly collapses to chance (0.385). Balanced accuracy is used
throughout because of the 93/7 class imbalance.

## Blocked / partial

- **#190 (tuned-lens re-run):** blocked on GL-03 #50 — no MedGemma tuned lens exists yet. Every
  number here is the logit-lens baseline; the tuned-lens re-run is a re-cache once #50 lands.
- **#197 (human validation):** deprioritized, not merged half-filled. The grounding metric is
  automatic from dataset labels, so manual annotation isn't needed for these claims; the unfilled
  rating template is left off the branch rather than committed empty. The cross-model **proxy**
  (`judge_proxy.json`) is *not* independent validation: it uses MedGemma-4B to judge 27B, but 4B
  shares the text-dominance we're measuring (flip 0.074–0.081 on MIMIC), so the 17.8%
  image-decisive rate (81.4% both-models-ignore) partly reflects the judge's own text-dominance,
  not just the 27B's. Real clinician agreement still needs human raters.

## Limitations

Logit-lens, not tuned lens (GL-03). Small grounded n (29/427) caps the probe/steering/abstention
power — the counterfactual pool itself is only 427 (OM-02 #154). Fundus-dominated (295/427).
Greedy decode only (no semantic-entropy abstention baseline). Steering is a real forward-pass
intervention at the median commitment layer (45), lens-decoded.
