#!/usr/bin/env python3
"""
Additional diagnostic tables requested by pre-submission review.

The tables are intentionally descriptive. They evaluate whether RCSE is mainly
a diagnostic state variable, how it relates to existing indicators, and how it
behaves during named stress windows.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


OUTDIR = Path("results_final")
CALM_QUANTILE = 0.50

CRISIS_WINDOWS = [
    ("Global financial crisis", "2008-09-15", "2009-03-31"),
    ("COVID-19 shock", "2020-02-24", "2020-04-30"),
    ("Inflation/rate shock", "2022-06-01", "2022-10-31"),
    ("Regional banking stress", "2023-03-08", "2023-05-31"),
]

INDICATOR_LABELS = {
    "stress": "OFR FSI",
    "rcse": "RCSE",
    "avg_corr": "Average correlation",
    "lambda1_share_raw": "Largest eigenvalue share",
    "lambda1_share_rmt": "Largest cleaned eigenvalue share",
    "realized_vol_ew": "Realized volatility",
    "vix": "VIX",
    "signed_sle": "Signed Laplacian concentration",
    "signed_conflict": "Algebraic conflict",
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()


def main() -> None:
    model = read_csv(OUTDIR / "model_data.csv")
    mode_conc_path = OUTDIR / "mode_exposure_concentration.csv"
    mode_ind_path = OUTDIR / "mode_exposure_industry_summary.csv"
    mode_conc = read_csv(mode_conc_path) if mode_conc_path.exists() else pd.DataFrame()

    if not mode_conc.empty:
        join_cols = [
            "mode_exposure_gini",
            "mode_exposure_top5_share",
            "mode_exposure_effective_industries",
        ]
        model = model.join(mode_conc[join_cols], how="left")

    corr_cols = [col for col in INDICATOR_LABELS if col in model.columns]
    corr = model[corr_cols].corr()
    corr.rename(index=INDICATOR_LABELS, columns=INDICATOR_LABELS).to_csv(
        OUTDIR / "indicator_correlations.csv"
    )

    selected = []
    for col in corr_cols:
        if col == "rcse":
            continue
        selected.append(
            {
                "indicator": INDICATOR_LABELS[col],
                "corr_with_rcse": corr.loc["rcse", col],
            }
        )
    (
        pd.DataFrame(selected)
        .sort_values("corr_with_rcse", key=lambda s: s.abs(), ascending=False)
        .to_csv(OUTDIR / "rcse_indicator_correlations.csv", index=False)
    )

    calm_threshold = model["stress"].quantile(CALM_QUANTILE)
    calm = model.loc[model["stress"] <= calm_threshold]
    base_cols = [
        "stress",
        "rcse",
        "avg_corr",
        "lambda1_share_raw",
        "lambda1_share_rmt",
        "realized_vol_ew",
        "vix",
        "signed_sle",
    ]
    extra_cols = [
        "mode_exposure_gini",
        "mode_exposure_top5_share",
        "mode_exposure_effective_industries",
    ]
    summary_cols = [c for c in base_cols + extra_cols if c in model.columns]
    calm_means = calm[summary_cols].mean()
    sample_means = model[summary_cols].mean()
    sample_stds = model[summary_cols].std(ddof=1)

    crisis_rows = []
    for name, start, end in CRISIS_WINDOWS:
        window = model.loc[(model.index >= pd.Timestamp(start)) & (model.index <= pd.Timestamp(end))]
        row = {
            "window": name,
            "start": start,
            "end": end,
            "n_obs": int(len(window)),
        }
        for col in summary_cols:
            mean_value = window[col].mean()
            row[f"mean_{col}"] = mean_value
            row[f"delta_vs_calm_{col}"] = mean_value - calm_means[col]
            row[f"z_vs_full_sample_{col}"] = (mean_value - sample_means[col]) / sample_stds[col]
        crisis_rows.append(row)

    pd.DataFrame(crisis_rows).to_csv(OUTDIR / "crisis_window_diagnostics.csv", index=False)

    if mode_ind_path.exists():
        industry = pd.read_csv(mode_ind_path)
        industry.sort_values("high_minus_calm", ascending=False).head(10).to_csv(
            OUTDIR / "top_industry_exposure_increases.csv", index=False
        )
        industry.sort_values("high_minus_calm", ascending=True).head(10).to_csv(
            OUTDIR / "top_industry_exposure_decreases.csv", index=False
        )


if __name__ == "__main__":
    main()
