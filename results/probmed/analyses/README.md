# ProbMed auxiliary analyses (TENTATIVE)

Derived experiments that are not yet full run records — see the
[parent README](../README.md) for the tentative-status caveat and the headline numbers.

| file | what | produced by |
|---|---|---|
| `blank_control_27b.json` | blank-image control, split by polarity and family (#222) | `scripts/make_probmed_blank_pairs.py` + `scripts/blank_image_ablation.py` + `scripts/summarize_probmed_blank.py` |
| `probe_adversarial_27b.json` | false-premise-acceptance probe + AURC | `scripts/run_probmed_probe.py --polarity adversarial` |
| `probe_gt_27b.json` | grounding-miss probe + AURC | `scripts/run_probmed_probe.py --polarity gt` |

All three ran on MedGemma-27B-it rev `2d3e00ea…` over the full test split (6158 pairs /
1718 images) on one H100.

`excluded_nonfinite_layers` in the probe outputs records the layers dropped for float16
overflow in the stored residual stream (#400) — those layers are unprobeable from the store,
not layers where the probe found nothing.

## Regenerating the bf16 probe files

`probe_adversarial_27b_bf16.json` and `probe_gt_27b_bf16.json` were produced from residual caches
written under the **bfloat16 residual storage of #413**, which is **not in this stack**. Their
caches came from PR #413 at `196f13900a708b9e2e99d97e32b1a22e41f8a424`
(`modalens/residual_dtype.py` + the `render.py` change). Without that code the renderer emits
float16 and the late layers come back `inf` (#400/#403), which is exactly what the non-bf16
`probe_*_27b.json` files in this directory were limited by.

`run_probmed_probe.py` accepts either: it decodes `uint16` bfloat16 caches when
`modalens.residual_dtype` is importable and otherwise takes float16 and excludes any non-finite
layer, recording it in `excluded_nonfinite_layers`. Empty there means the cache was clean.
