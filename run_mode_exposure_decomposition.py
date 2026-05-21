#!/usr/bin/env python3
"""
Industry-level diagnostic decomposition of RMT-cleaned spectral concentration.

This script is inspired by recent systemic-risk network papers that decompose
aggregate risk into node or group exposures. It does not model causal shock
propagation. Instead, it assigns the cleaned information-mode mass of the
correlation spectrum to Fama-French industries through squared eigenvector
loadings.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from experiment_rcse import (
    download_fama_french_returns,
    download_ofr_fsi,
    rmt_clean_correlation,
)


OUTDIR = Path("results_final")
RAW_DIR = OUTDIR / "raw"
WINDOW = 252
START_DATE = "2000-01-01"
END_DATE = "2026-03-31"


def gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= 0]
    if len(x) == 0:
        return np.nan
    total = x.sum()
    if total <= 0:
        return np.nan
    x = np.sort(x)
    n = len(x)
    idx = np.arange(1, n + 1)
    return float(np.sum((2 * idx - n - 1) * x) / (n * total))


def entropy_weights(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w)]
    w = w[w > 0]
    if len(w) == 0:
        return np.nan
    return float(-(w * np.log(w)).sum())


def compute_mode_exposures(returns: pd.DataFrame, stress: pd.DataFrame) -> None:
    returns = returns.dropna(how="any").sort_index()
    assets = list(returns.columns)
    n = len(assets)

    stress_series = stress[["OFR_FSI"]].sort_index()
    concentration_rows: List[Dict[str, float]] = []
    industry_rows: List[Dict[str, float]] = []

    for end in range(WINDOW - 1, len(returns)):
        date = returns.index[end]
        if date < pd.Timestamp(START_DATE) or date > pd.Timestamp(END_DATE):
            continue

        window_df = returns.iloc[end - WINDOW + 1 : end + 1]
        x = window_df.to_numpy(dtype=float)
        if not np.all(np.isfinite(x)):
            continue

        corr = np.corrcoef(x, rowvar=False)
        corr = (corr + corr.T) / 2.0
        np.fill_diagonal(corr, 1.0)

        try:
            cleaned, meta = rmt_clean_correlation(corr, WINDOW)
        except ValueError:
            continue

        eigvals, eigvecs = np.linalg.eigh(cleaned)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.clip(eigvals[order], 0.0, None)
        eigvecs = eigvecs[:, order]
        p = eigvals / eigvals.sum()

        n_info = max(int(meta["n_info_eigs"]), 1)
        info_mass = (eigvecs[:, :n_info] ** 2) @ p[:n_info]
        total_info_mass = info_mass.sum()
        if total_info_mass <= 0 or not np.isfinite(total_info_mass):
            continue
        weights = info_mass / total_info_mass

        h = entropy_weights(weights)
        effective_industries = math.exp(h) if np.isfinite(h) else np.nan
        top5_share = float(np.sort(weights)[-5:].sum())
        rcse = 1.0 - entropy_weights(p) / math.log(n)

        stress_value = np.nan
        if date in stress_series.index:
            stress_value = float(stress_series.loc[date, "OFR_FSI"])
        else:
            pos = stress_series.index.searchsorted(date, side="right") - 1
            if pos >= 0:
                stress_value = float(stress_series.iloc[pos]["OFR_FSI"])

        concentration_rows.append(
            {
                "Date": date,
                "rcse": rcse,
                "mode_exposure_gini": gini(weights),
                "mode_exposure_top5_share": top5_share,
                "mode_exposure_entropy": h,
                "mode_exposure_effective_industries": effective_industries,
                "n_info_eigs": n_info,
                "stress": stress_value,
            }
        )

        for industry, weight in zip(assets, weights):
            industry_rows.append(
                {
                    "Date": date,
                    "industry": industry,
                    "mode_exposure_weight": float(weight),
                    "n_info_eigs": n_info,
                    "stress": stress_value,
                    "rcse": rcse,
                }
            )

    concentration = pd.DataFrame(concentration_rows).sort_values("Date")
    industry = pd.DataFrame(industry_rows).sort_values(["Date", "industry"])

    concentration.to_csv(OUTDIR / "mode_exposure_concentration.csv", index=False)
    industry.to_csv(OUTDIR / "industry_mode_exposure.csv", index=False)

    stress_q90 = concentration["stress"].quantile(0.90)
    stress_q50 = concentration["stress"].quantile(0.50)
    high_dates = set(concentration.loc[concentration["stress"] >= stress_q90, "Date"])
    calm_dates = set(concentration.loc[concentration["stress"] <= stress_q50, "Date"])

    industry["high_stress"] = industry["Date"].isin(high_dates)
    industry["calm"] = industry["Date"].isin(calm_dates)
    summary_rows = []
    for name, group in industry.groupby("industry"):
        high = group.loc[group["high_stress"], "mode_exposure_weight"]
        calm = group.loc[group["calm"], "mode_exposure_weight"]
        summary_rows.append(
            {
                "industry": name,
                "mean_weight_all": group["mode_exposure_weight"].mean(),
                "mean_weight_high_stress": high.mean(),
                "mean_weight_calm": calm.mean(),
                "high_minus_calm": high.mean() - calm.mean(),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values("mean_weight_high_stress", ascending=False)
    summary.to_csv(OUTDIR / "mode_exposure_industry_summary.csv", index=False)

    state_rows = []
    state_defs = {
        "all": np.ones(len(concentration), dtype=bool),
        "calm_stress_le_median": concentration["stress"] <= stress_q50,
        "high_stress_top_decile": concentration["stress"] >= stress_q90,
    }
    for state, mask in state_defs.items():
        sub = concentration.loc[mask]
        state_rows.append(
            {
                "state": state,
                "n_obs": int(len(sub)),
                "mean_rcse": sub["rcse"].mean(),
                "mean_mode_exposure_gini": sub["mode_exposure_gini"].mean(),
                "mean_top5_share": sub["mode_exposure_top5_share"].mean(),
                "mean_effective_industries": sub["mode_exposure_effective_industries"].mean(),
                "stress_threshold_q50": stress_q50,
                "stress_threshold_q90": stress_q90,
            }
        )
    pd.DataFrame(state_rows).to_csv(OUTDIR / "mode_exposure_state_summary.csv", index=False)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    returns = download_fama_french_returns(RAW_DIR, timeout=60, skip_download=True)
    stress = download_ofr_fsi(RAW_DIR, timeout=60, skip_download=True)
    compute_mode_exposures(returns, stress)


if __name__ == "__main__":
    main()
