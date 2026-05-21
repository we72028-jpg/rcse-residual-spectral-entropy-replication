# results_final outputs

`residual_market_mode_features.csv`: daily rolling residual spectral diagnostics and baseline absolute-path residual-flow summaries.
`residual_model_data.csv`: residual features merged with OFR FSI, VIX, and auxiliary controls.
`residual_eigenvalue_redundancy_audit.csv`: Pearson and Spearman audits comparing RSEC/EGAP with residual eigenvalue concentration proxies.
`same_mmc_rsec_matching.csv`: high-minus-low RSEC differences within MMC deciles.
`same_mmc_same_q2_rsec_matching.csv`: stricter high-minus-low RSEC differences within MMC decile by residual-lambda2 tercile bins.
`same_mmc_rsec_matching_bootstrap_ci.csv`: moving-block bootstrap confidence intervals for same-MMC matching.
`same_mmc_same_q2_rsec_matching_bootstrap_ci.csv`: moving-block bootstrap confidence intervals for same-MMC and same-q2 matching.
`residualized_rsec_predictive_regressions.csv`: HAC predictive regressions for Model R, Model G, and leakage-safe R-res.
`residualized_rsec_oos_classification.csv`: expanding-window OOS stress-event classification for Model R, Model G, and R-res.
`residual_flow_sign_robustness.csv`: absolute, positive-only, and negative-only residual path summaries.
`residual_sensitivity_grid.csv`: compressed parameter sensitivity grid using a fixed stride for computational tractability.
`residual_sensitivity_summary.csv`: compact summary by sensitivity family.
`run_metadata.json`: run parameters, package versions, date range, and generated outputs.
Figures named `figure_*.png` are manuscript-ready diagnostics generated from the CSV outputs.
