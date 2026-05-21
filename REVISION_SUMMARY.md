# Revision Summary

## 1. Major Changes Made

- Reframed the manuscript for **Physica A: Statistical Mechanics and its Applications** as a diagnostic and decomposition paper, not a validated standalone early-warning paper.
- Rewrote the abstract, contribution list, methods, empirical design, results, discussion, data/code section, README, and highlights.
- Defined `RSEC` as normalized KL divergence from a flat residual-bulk null and defined `EGAP` as a residual-mass-weighted representation of the same divergence.
- Split predictive models into Model R (`Benchmark + RSEC`), Model G (`Benchmark + EGAP`), and Model R-res (`Benchmark + training-window residualized RSEC`).
- Removed manuscript-level unfinished language and placeholder-style numeric marks.
- Compressed the manuscript to **30 PDF pages**.
- Applied a final table-spacing pass to remove the small overfull table warnings while preserving all reported empirical numbers.

## 2. New Empirical Audits Added

- Residual eigenvalue redundancy audit against residual-largest share, top residual shares, HHI, participation ratio, effective rank, modes above flat, and non-leading MP outlier count.
- Same-market-mode and same-residual-lambda2 matching.
- Moving-block bootstrap confidence intervals for same-MMC and same-MMC-by-q2 matching.
- Leakage-safe expanding-window residualized RSEC predictive regressions and OOS classification.
- Positive-only and negative-only residual path robustness.
- Parameter sensitivity grid for window length, edge density, path attenuation, and path length.
- Manuscript figures for residual spectral series, matching CIs, and residual exposure-flow heatmap.

## 3. New Result Files Generated

- `results_final/residual_eigenvalue_redundancy_audit.csv`
- `results_final/same_mmc_same_q2_rsec_matching.csv`
- `results_final/same_mmc_same_q2_rsec_matching_summary.csv`
- `results_final/same_mmc_rsec_matching_bootstrap_ci.csv`
- `results_final/same_mmc_same_q2_rsec_matching_bootstrap_ci.csv`
- `results_final/residualized_rsec_predictive_regressions.csv`
- `results_final/residualized_rsec_oos_classification.csv`
- `results_final/residual_flow_sign_robustness.csv`
- `results_final/residual_sensitivity_grid.csv`
- `results_final/residual_sensitivity_summary.csv`
- `results_final/figure_residual_spectral_series.png`
- `results_final/figure_same_mmc_matching.png`
- `results_final/figure_residual_flow_heatmap.png`
- `results_final/figure_residual_eigenvalue_redundancy.png`
- `results_final/run_metadata.json`
- `results_final/README_results.md`

## 4. Manuscript Sections Modified

- Front matter, abstract, highlights, and keywords.
- Introduction and contribution statement.
- Methods: residual spectral entropy, KL interpretation, EGAP, and residual exposure-flow construction.
- Mathematical audit: added residual-largest-mode separability and controlled residual-spectrum audit.
- Redundancy-gated empirical design.
- Results: replaced the old residual section with total benchmark, residual redundancy audit, strict matching, residual flows, predictive audit, and sensitivity checks.
- Data and code availability.
- Discussion and conclusions.

## 5. Remaining Limitations

- The submitted manuscript should not claim validated standalone early warning. HAC coefficients are insignificant and OOS proper losses generally do not improve over the benchmark.
- The bootstrap CIs in the current outputs use 1,000 replications. Users can lower `--bootstrap-reps` for a smoke test.
- The sensitivity grid is evaluated with a fixed rolling-window stride for computational tractability; the baseline residual run remains daily.
- Residual exposure-flow matrices are diagnostic co-movement maps, not causal contagion or balance-sheet transmission estimates.

## 6. Exact Commands Run

```bash
_workspace_archive_2026-05-20/.venv/bin/python -m py_compile residual_spectral_metrics.py run_residual_market_mode_analysis.py experiment_rcse.py
_workspace_archive_2026-05-20/.venv/bin/python run_residual_market_mode_analysis.py --bootstrap-reps 200 --sensitivity-step 40
_workspace_archive_2026-05-20/.venv/bin/python run_residual_market_mode_analysis.py --bootstrap-reps 1000 --sensitivity-step 40
latexmk -pdf -g -interaction=nonstopmode -halt-on-error manuscript.tex
rg -n -- "placeholder|TBD|TODO|required|to be estimated|should be extended before submission|future empirical|--" manuscript.tex
_workspace_archive_2026-05-20/.venv/bin/python - <<'PY'
import re
from pathlib import Path
tex=Path('manuscript.tex').read_text()
bib=Path('references.bib').read_text()
used={k.strip() for m in re.finditer(r'\\cite\{([^}]+)\}', tex) for k in m.group(1).split(',')}
keys=set(re.findall(r'@\w+\{([^,]+),', bib))
print('citation_missing=', sorted(used-keys))
PY
pdfinfo manuscript.pdf | rg '^Pages'
```

## 7. PDF Compile Status

- `manuscript.pdf` compiled successfully with `latexmk`.
- Final page count: **30 pages**.
- Citation check: no missing BibTeX keys.
- Final placeholder grep on `manuscript.tex`: no matches.
