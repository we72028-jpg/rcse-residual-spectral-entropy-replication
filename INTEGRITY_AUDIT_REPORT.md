# Integrity Audit Report

Target manuscript:
`manuscript_mdpi_entropy_official_template.tex`

Audit date: 2026-05-21

Scope: academic-integrity check for fabricated data, unsupported numerical claims, nonexistent references, missing citation keys, unfinished placeholders, missing figures, AI-disclosure problems, and other principle-level submission risks. This audit does not judge novelty or acceptance probability.

## Verdict

No evidence of academic misconduct, fabricated empirical numbers, nonexistent cited references, or fake DOI records was found in the checked manuscript package.

The manuscript is conservative about its claims: it states that the residual spectral measures are diagnostic/decompositional, not causal contagion estimates and not a validated standalone early-warning indicator.

## Checks Performed

1. Citation-key consistency
   - Cited keys in manuscript: 42.
   - BibTeX entries: 42.
   - Missing cited keys in `references.bib`: none.
   - Uncited BibTeX entries: none.

2. DOI/reference existence check
   - DOI entries checked through Crossref in the initial audit: 43.
   - DOI-verified entries in the initial audit: 43.
   - DOI failures: none.
   - After cleanup, `references.bib` contains 41 DOI fields and one no-DOI entry, `hakkio2009financial`.
   - `hakkio2009financial` was checked against the Federal Reserve Bank of Kansas City PDF.
   - `mantegna2000econophysics` was checked against Cambridge Core. Cambridge lists print publication year 1999 and DOI `10.1017/CBO9780511755767`; `references.bib` has been normalized accordingly.

3. Empirical-number traceability
   - Main numerical claims in the manuscript were checked against generated CSV files under `results_final/`.
   - Key files checked include:
     - `residual_summary_statistics.csv`
     - `residual_key_correlations.csv`
     - `residual_eigenvalue_redundancy_audit.csv`
     - `same_mmc_rsec_matching_bootstrap_ci.csv`
     - `same_mmc_same_q2_rsec_matching_bootstrap_ci.csv`
     - `residual_flow_sign_robustness.csv`
     - `residual_crisis_window_diagnostics.csv`
     - `residualized_rsec_predictive_regressions.csv`
     - `residualized_rsec_oos_classification.csv`
     - `residual_sensitivity_summary.csv`
   - No unsupported table values were found in this audit.

4. Figure existence
   - All included figures exist under `results_final/`:
     - `figure_residual_spectral_series.png`
     - `figure_same_mmc_matching.png`
     - `figure_residual_flow_heatmap.png`

5. Placeholder and unfinished-language scan
   - No `TBD`, `TODO`, `placeholder`, `to be estimated`, or equivalent manuscript-finalization placeholders were found in the target manuscript.
   - Conservative phrases such as "not causal contagion" and "not standalone early-warning" are intentional and appropriate.

6. Reproducibility metadata
   - `results_final/run_metadata.json` exists.
   - It records timestamp, Python/package versions, parameters, bootstrap replications, random seed, data date range, and output files.

7. Build status
   - `manuscript_mdpi_entropy_official_template.pdf` exists.
   - The compiled PDF has 21 pages.
   - The current log ends with successful PDF output and no fatal LaTeX error.

8. AI-use transparency
   - The MDPI manuscript includes an acknowledgment that OpenAI Codex/ChatGPT assisted with language editing, organization, and LaTeX consistency checks, and that the author reviewed and takes responsibility for the content.

## Items to Fix or Decide Before Submission

1. Consider depositing the replication package before submission.
   - The manuscript truthfully says no repository DOI has been minted and that a package will be deposited before publication.
   - This is honest, but weaker than submitting with a Zenodo/OSF/GitHub repository already available.

2. Add data access dates if the journal system or editor asks.
   - Data URLs are listed, but explicit access dates would reduce ambiguity.

3. Live-link check note.
   - Fama-French URL responded successfully in the automated check.
   - OFR/FRED URL checks timed out during one automated run. This is not an integrity issue, but these links should be manually rechecked immediately before submission.

4. Plagiarism/similarity screening was not performed.
   - This audit checks local traceability, reference existence, and numerical consistency.
   - It is not a Turnitin/iThenticate-style similarity report.

## Bottom Line

From an academic-integrity perspective, the current package does not show the typical AI-generated failure modes: fabricated citations, fake DOI records, dangling citation keys, fabricated result tables, missing figures, unacknowledged AI assistance, or hidden placeholder text. The remaining issues are bibliographic cleanup and replication-package readiness, not principle-level misconduct.
