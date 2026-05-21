# Replication Package

This repository contains the replication package for the manuscript:

**Residual Spectral Entropy and Market-Mode-Removed Co-Movement Maps in Financial Correlation Networks**

The package supports the manuscript's conservative diagnostic claim: the residual spectral measures and residual path-weighted co-movement maps are used for audit-ready decomposition of market-mode-removed industry co-movement, not as a validated standalone early-warning indicator and not as causal contagion estimates.

## Contents

- `manuscript_mdpi_entropy_official_template.tex`: MDPI Entropy template version of the manuscript.
- `manuscript.tex`: non-MDPI LaTeX version retained for cross-checking.
- `references.bib`: BibTeX database used by the manuscripts.
- `Definitions/`: MDPI LaTeX class/style files required to compile the MDPI template version.
- `experiment_rcse.py`: baseline RCSE feature and legacy predictive pipeline.
- `residual_spectral_metrics.py`: residual spectral entropy and residual co-movement helper functions.
- `run_residual_market_mode_analysis.py`: main residual market-mode analysis pipeline.
- `run_*.py`: auxiliary diagnostic and robustness scripts.
- `results_final/`: generated CSV tables, figures, raw public-data cache, and run metadata.
- `results_final/run_metadata.json`: run timestamp, package versions, parameters, date range, and output list.
- `results_final/README_results.md`: short explanation of generated result files.
- `INTEGRITY_AUDIT_REPORT.md`: local integrity audit summary for citations, figures, and result traceability.
- `INTEGRITY_DOI_AUDIT.json`: machine-readable DOI/reference audit record.

## Python Environment

The reported run used Python 3.13.5. Python 3.10+ should work with the packages in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Raw Data Sources

The package includes a cache of public raw data under `results_final/raw/` so that the reported results can be checked without relying on a live download. The original public sources are:

- Fama-French 49 Industry Portfolios daily returns:
  `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip`
- OFR Financial Stress Index:
  `https://www.financialresearch.gov/financial-stress-index/data/fsi.csv`
- FRED VIXCLS:
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS`
- FRED NFCI:
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI`
- FRED ANFCI:
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=ANFCI`
- FRED STLFSI4:
  `https://fred.stlouisfed.org/graph/fredgraph.csv?id=STLFSI4`

## Reproduce the Baseline Pipeline

The residual pipeline expects `results_final/model_data.csv`. It is already included. To regenerate it:

```bash
python experiment_rcse.py \
  --outdir results_final \
  --stress ofr \
  --window 252 \
  --edge-density 0.10 \
  --run-oos \
  --oos-step 1
```

## Reproduce the Residual Pipeline

Full replication with the reported bootstrap setting:

```bash
python run_residual_market_mode_analysis.py \
  --outdir results_final \
  --window 252 \
  --edge-density 0.10 \
  --alpha 0.50 \
  --path-length 4 \
  --bootstrap-reps 1000 \
  --oos-step 5
```

Fast smoke test:

```bash
python run_residual_market_mode_analysis.py \
  --outdir results_final \
  --bootstrap-reps 200 \
  --sensitivity-step 40
```

If the raw cache is absent, use the script's download option when internet access is available. If `results_final/model_data.csv` is missing, run `experiment_rcse.py` first.

## Main Generated Outputs

Important generated outputs include:

- `results_final/residual_summary_statistics.csv`
- `results_final/residual_key_correlations.csv`
- `results_final/residual_eigenvalue_redundancy_audit.csv`
- `results_final/same_mmc_rsec_matching_bootstrap_ci.csv`
- `results_final/same_mmc_same_q2_rsec_matching_bootstrap_ci.csv`
- `results_final/residual_flow_sign_robustness.csv`
- `results_final/residual_crisis_window_diagnostics.csv`
- `results_final/residualized_rsec_predictive_regressions.csv`
- `results_final/residualized_rsec_oos_classification.csv`
- `results_final/residual_sensitivity_summary.csv`
- `results_final/figure_residual_spectral_series.png`
- `results_final/figure_same_mmc_matching.png`
- `results_final/figure_residual_flow_heatmap.png`

## Compile the MDPI Manuscript

Preferred:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_mdpi_entropy_official_template.tex
```

Fallback:

```bash
pdflatex manuscript_mdpi_entropy_official_template.tex
bibtex manuscript_mdpi_entropy_official_template
pdflatex manuscript_mdpi_entropy_official_template.tex
pdflatex manuscript_mdpi_entropy_official_template.tex
```

The compiled PDF is generated locally and is not required for reproducing the empirical results.

## Citation and DOI

The public GitHub repository is:

`https://github.com/we72028-jpg/rcse-residual-spectral-entropy-replication`

The archived Zenodo record is:

`https://doi.org/10.5281/zenodo.20319671`

## License

Code and documentation in this replication package are released under the MIT License. Public raw data remain subject to the terms of their original providers.
