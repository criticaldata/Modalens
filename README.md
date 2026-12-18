<p align="center">
  <img src="assets/modalens-mark.svg" alt="ModaLens" width="160">
</p>

<h1 align="center">ModaLens</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2609.15635"><img src="https://img.shields.io/badge/arXiv-2609.15635-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2609.15635"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-paper-yellow.svg" alt="Hugging Face paper"></a>
  <a href="https://huggingface.co/collections/MITCriticalData/modalens-6b25acce807821f34b8459dc"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-models-yellow.svg" alt="Hugging Face models"></a>
  <a href="docs/REPRODUCE.md"><img src="https://img.shields.io/badge/Reproduce-claim%20%E2%86%92%20script%20%E2%86%92%20record-0f766e.svg" alt="Reproduce"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue.svg" alt="Apache-2.0 licence"></a>
</p>

Do medical vision-language models still look at the chest X-ray once they have read the report? With a prior report present, MedGemma-27B changed its answer on a swapped X-ray in 4.4% of questions, against 19.9% without it (41,587 MIMIC-CXR questions), and one corrupted finding lowered fixed-image accuracy from 79.5% to 2.8%.

<p align="center">
  <img src="assets/fig4_mitigation.png" alt="Classifier-free mitigations: indication-only input, describe-first prompting and counterfactual LoRA restore answer changes and recover accuracy after a corrupted report, while changed-case accuracy stays near chance" width="820">
</p>

<p align="center"><sub>Classifier-free mitigations restore answer changes and recover accuracy after a corrupted report (paper Fig. 4).</sub></p>

### Reproduce

No GPU or patient data needed:

```bash
git clone https://github.com/criticaldata/Modalens.git && cd Modalens
pip install -e ".[dev]" matplotlib pillow
python scripts/summarize_primary_13q.py --out-dir /tmp/p13    # primary estimate
for s in scripts/paper_figures/fig*.py; do python "$s"; done  # paper figures
```

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) maps every claim to its script and run record. Model runs need a GPU and credentialed [MIMIC-CXR](https://physionet.org/content/mimic-cxr/) access; files with MIMIC-CXR identifiers and MIMIC-trained LoRA adapters are not redistributed.

## Citation

```bibtex
@article{cajas2026modalens,
  title   = {ModaLens: Measuring and Mitigating Report Anchoring in Chest Radiography Vision-Language Models},
  author  = {Cajas Ord{\'o}{\~n}ez, Sebasti{\'a}n Andr{\'e}s and Lange, Maximin and Bui, Quang and Li, Anqi Peter and Ocampo Osorio, Felipe and Al Attrach, Rafi and Palakala, Kushul Reddy and Talio, Angelo Antonio and Kapadia, Sahil and Laouabdia Sellami, Zakaria and Zhang, Xinyue and Zhang, Ashley and Celi, Leo Anthony},
  journal = {arXiv preprint arXiv:2609.15635},
  year    = {2026}
}
```
