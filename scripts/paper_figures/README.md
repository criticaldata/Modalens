# Paper Figure-Generation Scripts (Nature Machine Intelligence submission)

These five self-contained scripts generate all five main figures and both supplementary figures for the *Nature Machine Intelligence* submission (synced from Overleaf commit `a59b7e9`). Every plotted point estimate and 95% clustered bootstrap confidence interval is embedded verbatim from the committed JSON run records listed in each script's docstring (see `../../docs/REPRODUCE.md` for full record provenance). The two illustrative chest radiographs in `assets/` are CC0 public-domain images from Wikimedia Commons (see `assets/README_cc0.txt`); no MIMIC-CXR patient data is included.

## Regenerate all 7 PDFs (CPU only, no patient data)

```bash
for s in scripts/paper_figures/fig*.py; do python3 "$s"; done
```

| Script | Output PDF(s) |
| --- | --- |
| `fig1_phenomenon.py` | `fig1_phenomenon.pdf` (Main Fig. 1) |
| `fig2_clinical_failure.py` | `fig2_clinical_failure.pdf` (Main Fig. 2) |
| `fig3_mechanism.py` | `fig3_mechanism.pdf` (Main Fig. 3), `figS_l41_nla.pdf` (Supp. Fig. S1) |
| `fig4_mitigation.py` | `fig4_mitigation.pdf` (Main Fig. 4) |
| `fig5_clinical_utility.py` | `fig5_clinical_utility.pdf` (Main Fig. 5), `figS_dca_heatmap.pdf` (Supp. Fig. S2) |
