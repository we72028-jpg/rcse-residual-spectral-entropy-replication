#!/usr/bin/env python3
"""
Path-mediated correlation-spectral exposure diagnostics.

This script adapts the exposure-matrix logic of firm-level systemic-risk
studies to return-correlation networks. It does not estimate causal contagion.
It measures how RMT-cleaned information-mode mass is distributed through direct
and indirect paths of the cleaned absolute-correlation network.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from experiment_rcse import (
    benchmark_columns,
    download_fama_french_returns,
    download_ofr_fsi,
    feature_columns,
    rmt_clean_correlation,
)


OUTDIR = Path("results_final")
RAW_DIR = OUTDIR / "raw"
WINDOW = 252
EDGE_DENSITY = 0.10
START_DATE = "2000-01-01"
END_DATE = "2026-03-31"
ALPHA = 0.50
PATH_LENGTH = 4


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


def entropy_effective_number(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w)]
    w = w[w > 0]
    if len(w) == 0:
        return np.nan
    return float(math.exp(-(w * np.log(w)).sum()))


def top_share(weights: np.ndarray, k: int = 5) -> float:
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w)]
    total = w.sum()
    if total <= 0:
        return np.nan
    return float(np.sort(w)[-k:].sum() / total)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    a = a[mask]
    b = b[mask]
    if np.std(a) <= 0 or np.std(b) <= 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def information_mode_weights(cleaned: np.ndarray, n_info: int) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh((cleaned + cleaned.T) / 2.0)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]
    total = eigvals.sum()
    if total <= 0:
        return np.ones(cleaned.shape[0]) / cleaned.shape[0]
    p = eigvals / total
    m = max(int(n_info), 1)
    mass = (eigvecs[:, :m] ** 2) @ p[:m]
    mass = np.clip(mass, 0.0, None)
    if mass.sum() <= 0:
        return np.ones(cleaned.shape[0]) / cleaned.shape[0]
    return mass / mass.sum()


def path_exposure_matrix(
    cleaned: np.ndarray,
    source_weights: np.ndarray,
    target_volatility: np.ndarray,
    edge_density: float,
    alpha: float,
    path_length: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    n = cleaned.shape[0]
    upper = np.triu_indices(n, k=1)
    abs_weights = np.abs(cleaned[upper])
    n_edges = len(abs_weights)
    k = min(max(int(round(edge_density * n_edges)), 1), n_edges)
    selected = np.argpartition(abs_weights, -k)[-k:]

    adjacency = np.zeros((n, n), dtype=float)
    rows = upper[0][selected]
    cols = upper[1][selected]
    adjacency[rows, cols] = abs_weights[selected]
    adjacency[cols, rows] = abs_weights[selected]

    eig_radius = float(np.max(np.abs(np.linalg.eigvalsh((adjacency + adjacency.T) / 2.0))))
    if not np.isfinite(eig_radius) or eig_radius <= 0:
        raise ValueError("Invalid exposure adjacency spectral radius.")

    normalized = adjacency / eig_radius
    path_kernel = np.zeros_like(normalized)
    power = normalized.copy()
    direct_kernel = alpha * power
    path_kernel += direct_kernel
    for length in range(2, path_length + 1):
        power = power @ normalized
        path_kernel += (alpha**length) * power

    source = np.asarray(source_weights, dtype=float)
    source = np.clip(source, 0.0, None)
    source = source / source.sum() if source.sum() > 0 else np.ones(n) / n

    vol = np.asarray(target_volatility, dtype=float)
    finite = np.isfinite(vol) & (vol > 0)
    if not finite.all():
        vol = np.where(finite, vol, np.nanmedian(vol[finite]) if finite.any() else 1.0)
    vulnerability = vol / np.mean(vol)

    direct_raw = source[:, None] * direct_kernel * vulnerability[None, :]
    total_raw = source[:, None] * path_kernel * vulnerability[None, :]
    total_mass = float(total_raw.sum())
    if total_mass <= 0 or not np.isfinite(total_mass):
        raise ValueError("Invalid exposure mass.")
    exposure = total_raw / total_mass

    direct_mass = float(direct_raw.sum())
    direct_import = direct_raw.sum(axis=0)
    total_import = total_raw.sum(axis=0)

    meta = {
        "edge_density_actual": k / n_edges,
        "adjacency_spectral_radius": eig_radius,
        "direct_raw_mass": direct_mass,
        "total_raw_mass": total_mass,
        "indirect_share": max(total_mass - direct_mass, 0.0) / total_mass,
        "self_exposure_share": float(np.trace(exposure)),
        "direct_total_import_corr": safe_corr(direct_import, total_import),
    }
    return exposure, meta


def compute_exposures(returns: pd.DataFrame, stress: pd.DataFrame) -> None:
    returns = returns.dropna(how="any").sort_index()
    assets = list(returns.columns)
    n = len(assets)
    stress_series = stress[["OFR_FSI"]].sort_index()

    daily_rows: List[Dict[str, float]] = []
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
            source_weights = information_mode_weights(cleaned, int(meta["n_info_eigs"]))
            vol = window_df.std(axis=0, ddof=1).to_numpy(dtype=float) * math.sqrt(252.0)
            flow, flow_meta = path_exposure_matrix(
                cleaned,
                source_weights=source_weights,
                target_volatility=vol,
                edge_density=EDGE_DENSITY,
                alpha=ALPHA,
                path_length=PATH_LENGTH,
            )
        except ValueError:
            continue

        eigvals = np.clip(np.linalg.eigvalsh(cleaned), 0.0, None)
        p = eigvals / eigvals.sum()
        p = p[p > 0]
        rcse = 1.0 - float(-(p * np.log(p)).sum()) / math.log(n)

        stress_value = np.nan
        pos = stress_series.index.searchsorted(date, side="right") - 1
        if pos >= 0:
            stress_value = float(stress_series.iloc[pos]["OFR_FSI"])

        exported = flow.sum(axis=1)
        imported = flow.sum(axis=0)
        daily_rows.append(
            {
                "Date": date,
                "rcse": rcse,
                "stress": stress_value,
                "exported_gini": gini(exported),
                "imported_gini": gini(imported),
                "exported_top5_share": top_share(exported),
                "imported_top5_share": top_share(imported),
                "exported_effective_industries": entropy_effective_number(exported),
                "imported_effective_industries": entropy_effective_number(imported),
                "source_mode_gini": gini(source_weights),
                "source_mode_top5_share": top_share(source_weights),
                "indirect_share": flow_meta["indirect_share"],
                "self_exposure_share": flow_meta["self_exposure_share"],
                "direct_total_import_corr": flow_meta["direct_total_import_corr"],
                "adjacency_spectral_radius": flow_meta["adjacency_spectral_radius"],
                "edge_density_actual": flow_meta["edge_density_actual"],
            }
        )

        for idx, industry in enumerate(assets):
            industry_rows.append(
                {
                    "Date": date,
                    "industry": industry,
                    "exported_exposure": float(exported[idx]),
                    "imported_exposure": float(imported[idx]),
                    "source_mode_weight": float(source_weights[idx]),
                    "target_volatility": float(vol[idx]),
                    "stress": stress_value,
                    "rcse": rcse,
                }
            )

    daily = pd.DataFrame(daily_rows).sort_values("Date")
    industry = pd.DataFrame(industry_rows).sort_values(["Date", "industry"])
    daily.to_csv(OUTDIR / "spectral_exposure_flow_daily.csv", index=False)
    industry.to_csv(OUTDIR / "spectral_exposure_flow_industry.csv", index=False)

    stress_q90 = daily["stress"].quantile(0.90)
    stress_q50 = daily["stress"].quantile(0.50)
    state_defs = {
        "all": np.ones(len(daily), dtype=bool),
        "calm_stress_le_median": daily["stress"] <= stress_q50,
        "high_stress_top_decile": daily["stress"] >= stress_q90,
    }
    state_rows = []
    for state, mask in state_defs.items():
        sub = daily.loc[mask]
        state_rows.append(
            {
                "state": state,
                "n_obs": int(len(sub)),
                "mean_rcse": sub["rcse"].mean(),
                "mean_exported_gini": sub["exported_gini"].mean(),
                "mean_imported_gini": sub["imported_gini"].mean(),
                "mean_exported_top5_share": sub["exported_top5_share"].mean(),
                "mean_imported_top5_share": sub["imported_top5_share"].mean(),
                "mean_exported_effective_industries": sub["exported_effective_industries"].mean(),
                "mean_imported_effective_industries": sub["imported_effective_industries"].mean(),
                "mean_indirect_share": sub["indirect_share"].mean(),
                "mean_self_exposure_share": sub["self_exposure_share"].mean(),
                "mean_direct_total_import_corr": sub["direct_total_import_corr"].mean(),
                "stress_threshold_q50": stress_q50,
                "stress_threshold_q90": stress_q90,
            }
        )
    pd.DataFrame(state_rows).to_csv(OUTDIR / "spectral_exposure_flow_state_summary.csv", index=False)

    high_dates = set(daily.loc[daily["stress"] >= stress_q90, "Date"])
    calm_dates = set(daily.loc[daily["stress"] <= stress_q50, "Date"])
    industry["high_stress"] = industry["Date"].isin(high_dates)
    industry["calm"] = industry["Date"].isin(calm_dates)
    summary_rows = []
    for name, group in industry.groupby("industry"):
        high = group.loc[group["high_stress"]]
        calm = group.loc[group["calm"]]
        summary_rows.append(
            {
                "industry": name,
                "mean_exported_all": group["exported_exposure"].mean(),
                "mean_imported_all": group["imported_exposure"].mean(),
                "mean_exported_high_stress": high["exported_exposure"].mean(),
                "mean_imported_high_stress": high["imported_exposure"].mean(),
                "mean_exported_calm": calm["exported_exposure"].mean(),
                "mean_imported_calm": calm["imported_exposure"].mean(),
                "exported_high_minus_calm": high["exported_exposure"].mean()
                - calm["exported_exposure"].mean(),
                "imported_high_minus_calm": high["imported_exposure"].mean()
                - calm["imported_exposure"].mean(),
                "mean_source_mode_weight_high_stress": high["source_mode_weight"].mean(),
                "mean_target_volatility_high_stress": high["target_volatility"].mean(),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("mean_imported_high_stress", ascending=False)
    summary.to_csv(OUTDIR / "spectral_exposure_flow_industry_summary.csv", index=False)
    summary.sort_values("imported_high_minus_calm", ascending=False).head(10).to_csv(
        OUTDIR / "spectral_exposure_flow_top_imported_increases.csv", index=False
    )
    summary.sort_values("exported_high_minus_calm", ascending=False).head(10).to_csv(
        OUTDIR / "spectral_exposure_flow_top_exported_increases.csv", index=False
    )


def compute_redundancy_diagnostics() -> None:
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
    except ImportError:
        return

    model_path = OUTDIR / "model_data.csv"
    if not model_path.exists():
        return
    cols = feature_columns()
    data = pd.read_csv(model_path).dropna(subset=cols)
    if data.empty:
        return

    corr_rows = []
    for col in benchmark_columns():
        corr_rows.append(
            {
                "variable": col,
                "corr_with_rcse": data["rcse"].corr(data[col]),
            }
        )
    pd.DataFrame(corr_rows).sort_values(
        "corr_with_rcse", key=lambda s: s.abs(), ascending=False
    ).to_csv(OUTDIR / "rcse_redundancy_correlations.csv", index=False)

    vif_cols = [c for c in cols if data[c].std(ddof=1) > 1e-10]
    x = data[vif_cols].copy()
    x = (x - x.mean()) / x.std(ddof=1)
    vif_rows = []
    for i, col in enumerate(vif_cols):
        vif_rows.append({"variable": col, "vif": float(variance_inflation_factor(x.values, i))})
    pd.DataFrame(vif_rows).to_csv(OUTDIR / "rcse_vif_diagnostics.csv", index=False)

    singular_values = np.linalg.svd(x.values, compute_uv=False)
    condition_number = float(singular_values.max() / singular_values.min())
    pd.DataFrame([{"condition_number": condition_number, "n_obs": int(len(x))}]).to_csv(
        OUTDIR / "rcse_condition_number.csv", index=False
    )


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    returns = download_fama_french_returns(RAW_DIR, timeout=60, skip_download=True)
    stress = download_ofr_fsi(RAW_DIR, timeout=60, skip_download=True)
    compute_exposures(returns, stress)
    compute_redundancy_diagnostics()


if __name__ == "__main__":
    main()
