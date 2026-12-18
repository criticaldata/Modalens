<p align="center">
  <img src="assets/modalens-mark.svg" alt="ModaLens" width="160">
</p>

<h1 align="center">ModaLens</h1>

<p align="center">
  <b>Measuring and mitigating report anchoring in chest radiography vision-language models</b><br>
  Preprint: <a href="https://arxiv.org/abs/2609.15635">arXiv:2609.15635</a> · License: Apache-2.0
</p>

When a chest X-ray comes with a prior radiology report, do vision-language models still read the image? ModaLens tests this by swapping in another radiograph of the same patient while keeping the report, and by corrupting one finding in the report while keeping the image fixed. It also locates where the report takes over inside the decoder and tests three fixes that need no external classifier.

## Main results (MedGemma-27B, MIMIC-CXR, 41,587 paired questions)

| Setting | Answer-change rate on a swapped X-ray |
| --- | :---: |
| Without report | 19.9% |
| With report | 4.4% |
| Indication-only input | 14.6% |
| Describe the X-ray first | 18.3% |
| Counterfactual LoRA | 28.0% |

A single corrupted finding in the report lowers fixed-image accuracy from 79.5% to 2.8%. The effect replicates on IU X-Ray and in five of six open-weight models. Full results and their limits are in the paper.

## Reproduce

No GPU and no patient data are needed for these checks (Python 3.10 or newer):

```bash
git clone https://github.com/criticaldata/Modalens.git && cd Modalens
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" matplotlib pillow

python scripts/check_run_records.py                          # validate committed run records
python scripts/summarize_primary_13q.py --out-dir /tmp/p13   # recompute the primary estimate
for s in scripts/paper_figures/fig*.py; do python "$s"; done # redraw all paper figures
```

The primary estimate in `/tmp/p13/metrics/summary.json` should match `results/mimic-cxr/20260917T162304Z-mimic-cxr-primary-13q-4eb383ff-seed0/metrics/summary.json`.

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) maps every claim, table and figure in the paper to its script, its run record and what it needs. Running the models needs a GPU, `pip install -e ".[models]"`, and your own credentialed MIMIC-CXR access.

## Models

All six evaluated models are open-weight on Hugging Face, grouped with the paper in the [ModaLens collection](https://huggingface.co/collections/MITCriticalData/modalens-6b25acce807821f34b8459dc):
[MedGemma-27B](https://huggingface.co/google/medgemma-27b-it),
[MedGemma-4B](https://huggingface.co/google/medgemma-4b-it),
[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B),
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B),
[CheXagent-2-3b](https://huggingface.co/StanfordAIMI/CheXagent-2-3b),
[LLaVA-NeXT-7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf).

LoRA adapters trained on MIMIC-CXR are not released, because the PhysioNet Credentialed Health Data License 1.5.0 does not allow it. The training script (`scripts/run_wave5a_mit6_lora.py`) reproduces them.

## Data

- **MIMIC-CXR** needs your own PhysioNet credentialed access. No patient data is committed; run records use pseudonyms (`img_`, `p_`).
- Seven per-case files that contain MIMIC-CXR identifiers are withheld. Each affected folder keeps its aggregate results and a `WITHHELD.txt` note ([list](docs/REPRODUCE.md#files-withheld-from-the-public-repository)).
- **IU X-Ray**, **VQA-RAD** and **SLAKE** are public.

## Repository

```text
modalens/   library: pairing, model rendering, lens and attention tools, statistics, dataset adapters
scripts/    experiments, CPU summaries, and paper_figures/ (main Figs. 1-5, supplementary Figs. S1-S2)
results/    one folder per run: run.json and metrics/ (index in results/INDEX.md)
slurm/      cluster launchers (paths are cluster-specific)
docs/       REPRODUCE.md
tests/      unit tests
```

## Citation

```bibtex
@article{cajas2026modalens,
  title   = {ModaLens: Measuring Image Sensitivity in Report-Conditioned Medical VLMs},
  author  = {Cajas Ord{\'o}{\~n}ez, Sebasti{\'a}n Andr{\'e}s and Lange, Maximin and Bui, Quang and Li, Anqi Peter and Ocampo Osorio, Felipe and Al Attrach, Rafi and Palakala, Kushul Reddy and Kapadia, Sahil and Laouabdia Sellami, Zakaria and Zhang, Xinyue and Zhang, Ashley and Celi, Leo Anthony},
  journal = {arXiv preprint arXiv:2609.15635},
  year    = {2026}
}
```
