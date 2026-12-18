<h1 align="center">ModaLens</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2609.15635"><img src="https://img.shields.io/badge/arXiv-2609.15635-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2609.15635"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-paper-yellow.svg" alt="Hugging Face paper"></a>
  <a href="https://huggingface.co/collections/MITCriticalData/modalens-6b25acce807821f34b8459dc"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-models-yellow.svg" alt="Hugging Face models"></a>
  <a href="docs/REPRODUCE.md"><img src="https://img.shields.io/badge/Reproduce-claim%20%E2%86%92%20script%20%E2%86%92%20record-0f766e.svg" alt="Reproduce"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue.svg" alt="Apache-2.0 licence"></a>
</p>

> **ModaLens: Measuring and Mitigating Report Anchoring in Chest Radiography Vision-Language Models.** [How to cite](#citation).

### What we found

- **Reports override the image:** With a prior report present, MedGemma-27B changed its answer on a swapped chest X-ray of the same patient in 4.4% of questions, against 19.9% without the report (41,587 MIMIC-CXR questions). The effect repeats on IU X-Ray and in five of six open-weight models.
- **One wrong finding is enough:** With the image held fixed, a single corrupted finding in the report lowered accuracy from 79.5% to 2.8%.
- **Fixes without external classifiers:** Indication-only input, describing the X-ray first and a counterfactual LoRA restore answer changes, but accuracy on changed findings stays near chance.

### Reproduce

No GPU and no patient data are needed:

```bash
git clone https://github.com/criticaldata/Modalens.git && cd Modalens
pip install -e ".[dev]" matplotlib pillow
python scripts/summarize_primary_13q.py --out-dir /tmp/p13    # primary estimate
for s in scripts/paper_figures/fig*.py; do python "$s"; done  # all paper figures
```

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) maps every claim, table and figure to its script and run record. Model runs need a GPU and your own credentialed [MIMIC-CXR](https://physionet.org/content/mimic-cxr/) access. No patient data is redistributed here: run records use pseudonyms, seven per-case files with MIMIC-CXR identifiers are withheld, and LoRA adapters trained on MIMIC-CXR are not released (PhysioNet Credentialed Health Data License 1.5.0).

Supported by the Anthropic AI for Science program and the NVIDIA Academic Grant Program, with compute from the MIT ORCD cluster.

## Citation

```bibtex
@article{cajas2026modalens,
  title   = {ModaLens: Measuring and Mitigating Report Anchoring in Chest Radiography Vision-Language Models},
  author  = {Cajas Ord{\'o}{\~n}ez, Sebasti{\'a}n Andr{\'e}s and Lange, Maximin and Bui, Quang and Li, Anqi Peter and Ocampo Osorio, Felipe and Al Attrach, Rafi and Palakala, Kushul Reddy and Talio, Angelo Antonio and Kapadia, Sahil and Laouabdia Sellami, Zakaria and Zhang, Xinyue and Zhang, Ashley and Celi, Leo Anthony},
  journal = {arXiv preprint arXiv:2609.15635},
  year    = {2026}
}
```
