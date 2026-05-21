#!/usr/bin/env python3
"""
Residual market-mode analysis for the Physica A submission draft.

The script regenerates all residual-spectrum, matching, bootstrap, exposure-flow,
predictive, robustness, figure, and metadata outputs used by the manuscript. It
uses public-data caches created by experiment_rcse.py when available and fails
with explicit instructions if those prerequisite files are missing.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from experiment_rcse import download_fama_french_returns
from residual_spectral_metrics import (
    gini,
    residual_flow_features,
    rmt_clean_correlation,
    spectral_features,
)


OUTDIR = Path("results_final")
RAW_DIR = OUTDIR / "raw"
START_DATE = "2000-01-01"
END_DATE = "2026-03-31"
TRAIN_END = "2010-12-31"
HORIZONS = [1, 5, 20, 60]
EVENT_QUANTILE = 0.90

MATCHING_METRICS = [
    "stress",
    "vix",
    "realized_vol_ew",
    "resid_imported_gini",
    "resid_imported_top5_share",
    "resid_imported_effective_n",
    "resid_indirect_share",
]

DISPLAY_NAMES = {
    "stress": "OFR FSI",
    "vix": "VIX",
    "realized_vol_ew": "Realized vol.",
    "resid_imported_gini": "Imported Gini",
    "resid_imported_top5_share": "Imported top-five",
    "resid_imported_effective_n": "Imported eff. N",
    "resid_indirect_share": "Indirect share",
}

CRISIS_WINDOWS = [
    ("Global financial crisis", "2008-09-15", "2009-03-31"),
    ("COVID-19 shock", "2020-02-24", "2020-04-30"),
    ("Inflation/rate shock", "2022-06-01", "2022-10-31"),
    ("Regional banking stress", "2023-03-08", "2023-05-31"),
]


@dataclass
class Config:
    outdir: Path
    window: int
    edge_density: float
    alpha: float
    path_length: int
    bootstrap_reps: int
    block_length: int
    seed: int
    oos_step: int
    skip_download: bool
    force_recompute: bool
    sensitivity_step: int
    timeout: int


def log(message: str) -> None:
    print(message, flush=True)


def top_share(values: np.ndarray, k: int = 5) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    total = x.sum()
    if total <= 0:
        return np.nan
    return float(np.sort(x)[-min(k, len(x)) :].sum() / total)


def entropy_effective_n(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    total = x.sum()
    if total <= 0:
        return np.nan
    p = x / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def require_file(path: Path, producer_hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            f"Run this prerequisite first:\n  {producer_hint}"
        )


def load_model_data(outdir: Path) -> pd.DataFrame:
    model_path = outdir / "model_data.csv"
    require_file(
        model_path,
        "python experiment_rcse.py --outdir results_final --stress ofr --window 252 "
        "--edge-density 0.10 --run-oos --oos-step 1 --skip-download",
    )
    return pd.read_csv(model_path, parse_dates=["Date"]).sort_values("Date")


def compute_residual_features(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_path = cfg.outdir / "residual_market_mode_features.csv"
    industry_path = cfg.outdir / "residual_exposure_flow_industry.csv"
    sign_daily_path = cfg.outdir / "residual_flow_sign_daily.csv"
    required_cols = {
        "residual_largest_share",
        "residual_top2_share",
        "residual_top3_share",
        "residual_top5_share",
        "residual_hhi",
        "residual_participation_ratio",
        "residual_effective_rank",
        "residual_modes_above_flat",
        "residual_mp_outlier_count_nonleading",
        "normalized_residual_flat_kl",
    }
    if (
        not cfg.force_recompute
        and feature_path.exists()
        and industry_path.exists()
        and sign_daily_path.exists()
    ):
        features = pd.read_csv(feature_path, parse_dates=["Date"])
        if required_cols.issubset(features.columns):
            industry = pd.read_csv(industry_path, parse_dates=["Date"])
            sign_daily = pd.read_csv(sign_daily_path, parse_dates=["Date"])
            return features.sort_values("Date"), industry.sort_values(["Date", "industry"]), sign_daily

    log("Computing rolling residual spectral and exposure-flow features.")
    returns = download_fama_french_returns(RAW_DIR, timeout=cfg.timeout, skip_download=cfg.skip_download)
    returns = returns.dropna(how="any").sort_index()
    returns = returns.loc[
        (returns.index >= pd.Timestamp("1999-01-01")) & (returns.index <= pd.Timestamp(END_DATE))
    ]
    assets = list(returns.columns)
    n = len(assets)
    upper = np.triu_indices(n, k=1)

    rows: List[Dict[str, float]] = []
    industry_rows: List[Dict[str, float]] = []
    sign_rows: List[Dict[str, float]] = []
    sign_imported_sum = {k: np.zeros(n, dtype=float) for k in ["abs", "positive", "negative"]}
    sign_exported_sum = {k: np.zeros(n, dtype=float) for k in ["abs", "positive", "negative"]}

    for end in range(cfg.window - 1, len(returns)):
        date = returns.index[end]
        if date < pd.Timestamp(START_DATE) or date > pd.Timestamp(END_DATE):
            continue
        window_df = returns.iloc[end - cfg.window + 1 : end + 1]
        x = window_df.to_numpy(dtype=float)
        if not np.all(np.isfinite(x)):
            continue
        corr = np.corrcoef(x, rowvar=False)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        try:
            clean, raw_vals, _, lambda_plus = rmt_clean_correlation(corr, cfg.window)
            spec, _, _, _ = spectral_features(clean, raw_eigvals=raw_vals, lambda_plus=lambda_plus)
            rel_vol = window_df.std(axis=0, ddof=1).to_numpy(dtype=float) * math.sqrt(252.0)
            flow_abs = residual_flow_features(
                clean,
                relative_volatility=rel_vol,
                density=cfg.edge_density,
                alpha=cfg.alpha,
                path_length=cfg.path_length,
                path_type="abs",
            )
        except ValueError:
            continue

        avg_corr = float(np.mean(corr[upper]))
        lambda1_share_raw = float(np.max(raw_vals) / n)
        ew_ret = window_df.mean(axis=1)
        realized_vol_ew = float(ew_ret.std(ddof=1) * math.sqrt(252.0))
        mkt_ret_ew = float(returns.iloc[end].mean())
        row = {
            "Date": date,
            "rcse": spec.rcse,
            "mmc": spec.mmc,
            "rsec": spec.rsec,
            "egap": spec.egap,
            "entropy_total": spec.entropy_total,
            "entropy_residual": spec.entropy_residual,
            "entropy_rank_one_flat": spec.entropy_rank_one_flat,
            "residual_mass": spec.residual_mass,
            "n_positive_residual_excess": spec.n_positive_residual_excess,
            "residual_largest_share": spec.residual_largest_share,
            "residual_top2_share": spec.residual_top2_share,
            "residual_top3_share": spec.residual_top3_share,
            "residual_top5_share": spec.residual_top5_share,
            "residual_hhi": spec.residual_hhi,
            "residual_participation_ratio": spec.residual_participation_ratio,
            "residual_effective_rank": spec.residual_effective_rank,
            "residual_modes_above_flat": spec.residual_modes_above_flat,
            "residual_modes_above_flat_strict": spec.residual_modes_above_flat_strict,
            "residual_mp_outlier_count_nonleading": spec.residual_mp_outlier_count_nonleading,
            "residual_flat_kl": spec.residual_flat_kl,
            "normalized_residual_flat_kl": spec.normalized_residual_flat_kl,
            "avg_corr": avg_corr,
            "lambda1_share_raw": lambda1_share_raw,
            "lambda_plus": lambda_plus,
            "realized_vol_ew": realized_vol_ew,
            "mkt_ret_ew": mkt_ret_ew,
            "resid_exported_gini": flow_abs.exported_gini,
            "resid_imported_gini": flow_abs.imported_gini,
            "resid_imported_top5_share": flow_abs.imported_top5_share,
            "resid_imported_effective_n": flow_abs.imported_effective_n,
            "resid_indirect_share": flow_abs.indirect_share,
            "resid_source_gini": gini(flow_abs.source_weights),
            "resid_source_top5_share": top_share(flow_abs.source_weights),
        }
        rows.append(row)

        for idx, industry in enumerate(assets):
            industry_rows.append(
                {
                    "Date": date,
                    "industry": industry,
                    "resid_source_weight": float(flow_abs.source_weights[idx]),
                    "resid_exported_exposure": float(flow_abs.exported[idx]),
                    "resid_imported_exposure": float(flow_abs.imported[idx]),
                    "relative_volatility": float(rel_vol[idx] / np.mean(rel_vol)),
                    "rsec": spec.rsec,
                    "mmc": spec.mmc,
                    "residual_largest_share": spec.residual_largest_share,
                }
            )

        for path_type in ["abs", "positive", "negative"]:
            if path_type == "abs":
                flow = flow_abs
            else:
                flow = residual_flow_features(
                    clean,
                    relative_volatility=rel_vol,
                    density=cfg.edge_density,
                    alpha=cfg.alpha,
                    path_length=cfg.path_length,
                    path_type=path_type,
                )
            sign_imported_sum[path_type] += flow.imported
            sign_exported_sum[path_type] += flow.exported
            sign_rows.append(
                {
                    "Date": date,
                    "path_type": path_type,
                    "imported_gini": flow.imported_gini,
                    "imported_top5_share": flow.imported_top5_share,
                    "imported_effective_n": flow.imported_effective_n,
                    "exported_gini": flow.exported_gini,
                    "indirect_path_share": flow.indirect_share,
                }
            )

    features = pd.DataFrame(rows).sort_values("Date")
    industry = pd.DataFrame(industry_rows).sort_values(["Date", "industry"])
    sign_daily = pd.DataFrame(sign_rows).sort_values(["Date", "path_type"])
    features.to_csv(feature_path, index=False)
    industry.to_csv(industry_path, index=False)
    sign_daily.to_csv(sign_daily_path, index=False)
    save_flow_sign_robustness(sign_daily, sign_imported_sum, sign_exported_sum, assets, cfg)
    return features, industry, sign_daily


def build_residual_model_data(features: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    base = load_model_data(outdir)
    keep = ["Date", "stress", "vix", "signed_sle", "signed_conflict"]
    base = base[[c for c in keep if c in base.columns]]
    data = features.merge(base, on="Date", how="left").sort_values("Date")
    data.to_csv(outdir / "residual_model_data.csv", index=False)
    return data


def save_summary(data: pd.DataFrame, outdir: Path) -> None:
    cols = [
        "stress",
        "vix",
        "rcse",
        "mmc",
        "rsec",
        "egap",
        "residual_largest_share",
        "residual_top5_share",
        "residual_effective_rank",
        "residual_mp_outlier_count_nonleading",
        "avg_corr",
        "lambda1_share_raw",
        "realized_vol_ew",
        "resid_imported_gini",
        "resid_imported_top5_share",
        "resid_imported_effective_n",
        "resid_indirect_share",
    ]
    available = [c for c in cols if c in data.columns]
    data[available].describe(percentiles=[0.05, 0.5, 0.95]).T.to_csv(
        outdir / "residual_summary_statistics.csv"
    )


def save_redundancy(data: pd.DataFrame, outdir: Path) -> None:
    cols = [
        "stress",
        "vix",
        "rcse",
        "mmc",
        "rsec",
        "egap",
        "avg_corr",
        "lambda1_share_raw",
        "realized_vol_ew",
        "residual_largest_share",
        "residual_top2_share",
        "residual_top3_share",
        "residual_top5_share",
        "residual_hhi",
        "residual_participation_ratio",
        "residual_effective_rank",
        "residual_modes_above_flat",
        "residual_mp_outlier_count_nonleading",
        "resid_imported_gini",
        "resid_imported_top5_share",
    ]
    available = [c for c in cols if c in data.columns]
    corr = data[available].corr()
    corr.to_csv(outdir / "residual_redundancy_correlations.csv")

    key_rows = []
    for target in ["mmc", "avg_corr", "lambda1_share_raw", "stress", "vix", "residual_largest_share"]:
        key_rows.append(
            {
                "variable": target,
                "corr_with_rcse": float(corr.loc["rcse", target]),
                "corr_with_rsec": float(corr.loc["rsec", target]),
                "corr_with_egap": float(corr.loc["egap", target]),
            }
        )
    pd.DataFrame(key_rows).to_csv(outdir / "residual_key_correlations.csv", index=False)

    audit_vars = [
        "residual_largest_share",
        "residual_top2_share",
        "residual_top3_share",
        "residual_top5_share",
        "residual_hhi",
        "residual_participation_ratio",
        "residual_effective_rank",
        "residual_modes_above_flat",
        "residual_mp_outlier_count_nonleading",
    ]
    rows = []
    for var in audit_vars:
        if var not in data.columns:
            continue
        subset = data[[var, "rsec", "egap", "mmc", "avg_corr"]].dropna()
        rows.append(
            {
                "variable": var,
                "corr_with_rsec": subset[var].corr(subset["rsec"]),
                "corr_with_egap": subset[var].corr(subset["egap"]),
                "corr_with_mmc": subset[var].corr(subset["mmc"]),
                "corr_with_average_correlation": subset[var].corr(subset["avg_corr"]),
                "spearman_with_rsec": subset[var].corr(subset["rsec"], method="spearman"),
                "spearman_with_egap": subset[var].corr(subset["egap"], method="spearman"),
            }
        )
    pd.DataFrame(rows).to_csv(outdir / "residual_eigenvalue_redundancy_audit.csv", index=False)


def matching_rows(
    data: pd.DataFrame,
    industry: Optional[pd.DataFrame],
    strict_q2: bool,
) -> pd.DataFrame:
    needed = ["Date", "mmc", "rsec", "residual_largest_share"] + MATCHING_METRICS
    d = data.dropna(subset=[c for c in needed if c in data.columns]).copy()
    d["mmc_decile"] = pd.qcut(d["mmc"], 10, labels=False, duplicates="drop") + 1
    rows = []
    group_cols: List[str] = ["mmc_decile"]
    if strict_q2:
        d["q2_tercile"] = (
            d.groupby("mmc_decile", group_keys=False)["residual_largest_share"]
            .transform(lambda s: pd.qcut(s, 3, labels=False, duplicates="drop") + 1)
        )
        group_cols.append("q2_tercile")

    for keys, group in d.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        low_q = group["rsec"].quantile(1 / 3)
        high_q = group["rsec"].quantile(2 / 3)
        low = group[group["rsec"] <= low_q]
        high = group[group["rsec"] >= high_q]
        if len(low) < 20 or len(high) < 20:
            continue
        row: Dict[str, object] = {
            "mmc_decile": int(keys[0]),
            "n_low_rsec": int(len(low)),
            "n_high_rsec": int(len(high)),
            "mean_mmc_low": low["mmc"].mean(),
            "mean_mmc_high": high["mmc"].mean(),
            "mean_q2_low": low["residual_largest_share"].mean(),
            "mean_q2_high": high["residual_largest_share"].mean(),
            "mean_rsec_low": low["rsec"].mean(),
            "mean_rsec_high": high["rsec"].mean(),
        }
        if strict_q2:
            row["q2_tercile"] = int(keys[1])
        for col in MATCHING_METRICS:
            row[f"{col}_high_minus_low"] = high[col].mean() - low[col].mean()
        if industry is not None and "Date" in industry.columns:
            high_dates = set(high["Date"])
            low_dates = set(low["Date"])
            high_ind = industry[industry["Date"].isin(high_dates)]
            low_ind = industry[industry["Date"].isin(low_dates)]
            if not high_ind.empty and not low_ind.empty:
                imp = (
                    high_ind.groupby("industry")["resid_imported_exposure"].mean()
                    - low_ind.groupby("industry")["resid_imported_exposure"].mean()
                ).sort_values(ascending=False)
                row["top_receiving_industries"] = ";".join(imp.head(5).index.astype(str))
        rows.append(row)
    return pd.DataFrame(rows)


def matching_summary(rows: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {"n_bins": float(len(rows))}
    for col in MATCHING_METRICS:
        src = f"{col}_high_minus_low"
        if src in rows.columns:
            out[f"{src}_mean"] = float(rows[src].mean())
    return out


def save_matching_outputs(data: pd.DataFrame, industry: pd.DataFrame, outdir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    same_mmc = matching_rows(data, industry, strict_q2=False)
    same_mmc.to_csv(outdir / "same_mmc_rsec_matching.csv", index=False)
    pd.DataFrame([matching_summary(same_mmc)]).to_csv(outdir / "same_mmc_rsec_matching_summary.csv", index=False)

    strict = matching_rows(data, industry, strict_q2=True)
    strict.to_csv(outdir / "same_mmc_same_q2_rsec_matching.csv", index=False)
    pd.DataFrame([matching_summary(strict)]).to_csv(
        outdir / "same_mmc_same_q2_rsec_matching_summary.csv", index=False
    )
    return same_mmc, strict


def moving_block_bootstrap_ci(
    data: pd.DataFrame,
    strict_q2: bool,
    reps: int,
    block_length: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = data.sort_values("Date").reset_index(drop=True)
    n = len(d)
    if n == 0 or reps <= 0:
        return pd.DataFrame()
    original = matching_summary(matching_rows(d, None, strict_q2=strict_q2))
    metric_cols = [f"{m}_high_minus_low_mean" for m in MATCHING_METRICS]
    samples = {m: [] for m in metric_cols}
    starts_max = max(1, n - block_length + 1)
    for _ in range(reps):
        take: List[int] = []
        while len(take) < n:
            start = int(rng.integers(0, starts_max))
            take.extend(range(start, min(start + block_length, n)))
        b = d.iloc[take[:n]].copy()
        rows = matching_rows(b, None, strict_q2=strict_q2)
        summary = matching_summary(rows)
        for metric in metric_cols:
            samples[metric].append(summary.get(metric, np.nan))
    out_rows = []
    for metric in metric_cols:
        arr = np.asarray(samples[metric], dtype=float)
        arr = arr[np.isfinite(arr)]
        out_rows.append(
            {
                "metric": metric.replace("_high_minus_low_mean", ""),
                "estimate": original.get(metric, np.nan),
                "ci_low_95": float(np.quantile(arr, 0.025)) if arr.size else np.nan,
                "ci_high_95": float(np.quantile(arr, 0.975)) if arr.size else np.nan,
                "bootstrap_reps": int(reps),
                "block_length": int(block_length),
            }
        )
    return pd.DataFrame(out_rows)


def add_expanding_residualized_rsec(
    data: pd.DataFrame,
    controls: Sequence[str] = ("mmc", "avg_corr", "realized_vol_ew", "vix"),
    min_train: int = 750,
) -> pd.DataFrame:
    d = data.sort_values("Date").copy()
    controls = [c for c in controls if c in d.columns]
    d["rsec_res"] = np.nan
    x_all = d[controls].to_numpy(dtype=float)
    y_all = d["rsec"].to_numpy(dtype=float)
    for pos in range(min_train, len(d)):
        x_train = x_all[:pos]
        y_train = y_all[:pos]
        mask = np.isfinite(y_train) & np.all(np.isfinite(x_train), axis=1)
        if mask.sum() < min_train:
            continue
        x = np.column_stack([np.ones(mask.sum()), x_train[mask]])
        beta, *_ = np.linalg.lstsq(x, y_train[mask], rcond=None)
        x_test = x_all[pos]
        if np.all(np.isfinite(x_test)) and np.isfinite(y_all[pos]):
            d.iloc[pos, d.columns.get_loc("rsec_res")] = float(y_all[pos] - np.r_[1.0, x_test] @ beta)
    return d


def benchmark_columns(data: pd.DataFrame) -> List[str]:
    cols = ["stress", "mmc", "avg_corr", "realized_vol_ew", "mkt_ret_ew", "vix", "signed_sle", "signed_conflict"]
    return [c for c in cols if c in data.columns]


def run_predictive_regressions(data: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    import statsmodels.api as sm

    d0 = add_expanding_residualized_rsec(data)
    d0.to_csv(outdir / "residual_model_data_with_rsec_res.csv", index=False)
    bench = benchmark_columns(d0)
    model_terms = {"R": "rsec", "G": "egap", "R-res": "rsec_res"}
    rows = []
    for h in HORIZONS:
        d = d0.copy()
        d["target"] = d["stress"].shift(-h) - d["stress"]
        maxlags = int(math.ceil(1.5 * h))
        for model, term in model_terms.items():
            cols = bench + [term]
            dm = d.dropna(subset=["target"] + cols)
            if len(dm) < 100:
                continue
            x = sm.add_constant(dm[cols], has_constant="add")
            fit = sm.OLS(dm["target"], x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
            rows.append(
                {
                    "horizon": h,
                    "model": model,
                    "term": term,
                    "coef": float(fit.params[term]),
                    "std_err_hac": float(fit.bse[term]),
                    "t_stat_hac": float(fit.tvalues[term]),
                    "p_value_hac": float(fit.pvalues[term]),
                    "n_obs": int(fit.nobs),
                    "r_squared": float(fit.rsquared),
                    "hac_maxlags": maxlags,
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(outdir / "residualized_rsec_predictive_regressions.csv", index=False)
    result.to_csv(outdir / "residual_in_sample_predictive_regressions.csv", index=False)
    return result


def newey_west_variance(x: np.ndarray, maxlags: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    centered = x - x.mean()
    var = float(np.mean(centered * centered))
    for lag in range(1, min(maxlags, len(x) - 1) + 1):
        weight = 1.0 - lag / float(maxlags + 1)
        gamma = float(np.mean(centered[lag:] * centered[:-lag]))
        var += 2.0 * weight * gamma
    return max(var, 0.0)


def dm_test_loss_diff(loss_benchmark: np.ndarray, loss_model: np.ndarray, maxlags: int) -> Tuple[float, float, float]:
    from scipy.stats import norm

    d = np.asarray(loss_benchmark, dtype=float) - np.asarray(loss_model, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return np.nan, np.nan, np.nan
    mean_d = float(d.mean())
    var_d = newey_west_variance(d, maxlags=maxlags)
    if not np.isfinite(var_d) or var_d <= 0:
        return mean_d, np.nan, np.nan
    stat = mean_d / math.sqrt(var_d / len(d))
    return mean_d, float(stat), float(2.0 * (1.0 - norm.cdf(abs(stat))))


def residualize_train_test(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.Series, float]:
    controls = [c for c in ["mmc", "avg_corr", "realized_vol_ew", "vix"] if c in train.columns]
    tr = train.dropna(subset=["rsec"] + controls)
    x = np.column_stack([np.ones(len(tr)), tr[controls].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(x, tr["rsec"].to_numpy(dtype=float), rcond=None)
    train_res = train["rsec"] - np.column_stack([np.ones(len(train)), train[controls].to_numpy(dtype=float)]) @ beta
    test_res = float(test["rsec"].iloc[0] - np.r_[1.0, test[controls].iloc[0].to_numpy(dtype=float)] @ beta)
    return train_res, test_res


def run_oos_models(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    bench_cols = benchmark_columns(data)
    train_end_ts = pd.Timestamp(TRAIN_END)
    models = {"R": "rsec", "G": "egap", "R-res": "rsec_res"}
    rows = []
    for h in HORIZONS:
        d = data.copy().sort_values("Date").reset_index(drop=True)
        d["stress_future"] = d["stress"].shift(-h)
        d.loc[d["stress_future"].isna(), "event"] = np.nan
        valid = d.dropna(subset=bench_cols + ["rsec", "egap", "stress_future"]).copy().reset_index(drop=True)
        y_true: List[int] = []
        p_bench: List[float] = []
        p_model = {name: [] for name in models}
        used_dates: List[pd.Timestamp] = []
        thresholds: List[float] = []
        for pos in range(len(valid)):
            date = valid["Date"].iloc[pos]
            if date <= train_end_ts or pos % cfg.oos_step != 0:
                continue
            train_pos_end = pos - h
            if train_pos_end <= 250:
                continue
            train = valid.iloc[:train_pos_end].copy()
            test = valid.iloc[[pos]].copy()
            threshold = train["stress"].quantile(EVENT_QUANTILE)
            train["event"] = (train["stress_future"] > threshold).astype(int)
            y = int(test["stress_future"].iloc[0] > threshold)
            if train["event"].nunique() < 2:
                continue
            bench = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=2000))])
            bench.fit(train[bench_cols], train["event"])
            p_bench.append(float(bench.predict_proba(test[bench_cols])[:, 1][0]))
            for name, term in models.items():
                train_use = train.copy()
                test_use = test.copy()
                if name == "R-res":
                    train_res, test_res = residualize_train_test(train_use, test_use)
                    train_use["rsec_res"] = train_res
                    test_use["rsec_res"] = test_res
                cols = bench_cols + [term]
                dm = train_use.dropna(subset=cols + ["event"])
                if dm["event"].nunique() < 2:
                    p_model[name].append(np.nan)
                    continue
                model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=2000))])
                model.fit(dm[cols], dm["event"])
                p_model[name].append(float(model.predict_proba(test_use[cols])[:, 1][0]))
            y_true.append(y)
            used_dates.append(date)
            thresholds.append(float(threshold))

        y_arr = np.asarray(y_true, dtype=int)
        pb = np.asarray(p_bench, dtype=float)
        if len(y_arr) < 20 or len(set(y_arr)) < 2:
            continue
        for name in models:
            pm = np.asarray(p_model[name], dtype=float)
            mask = np.isfinite(pm) & np.isfinite(pb)
            yy = y_arr[mask]
            pf = pm[mask]
            pbb = pb[mask]
            if len(yy) < 20 or len(set(yy)) < 2:
                continue
            eps = 1e-12
            loss_model = -(yy * np.log(np.clip(pf, eps, 1 - eps)) + (1 - yy) * np.log(np.clip(1 - pf, eps, 1)))
            loss_bench = -(yy * np.log(np.clip(pbb, eps, 1 - eps)) + (1 - yy) * np.log(np.clip(1 - pbb, eps, 1)))
            dm_mean, dm_stat, dm_p = dm_test_loss_diff(loss_bench, loss_model, maxlags=int(math.ceil(1.5 * h)))
            rows.append(
                {
                    "horizon": h,
                    "model": name,
                    "n_oos": int(len(yy)),
                    "event_quantile": EVENT_QUANTILE,
                    "event_threshold_mean_expanding_train": float(np.mean(thresholds)),
                    "auc_model": float(roc_auc_score(yy, pf)),
                    "auc_benchmark": float(roc_auc_score(yy, pbb)),
                    "delta_auc_model_minus_benchmark": float(roc_auc_score(yy, pf) - roc_auc_score(yy, pbb)),
                    "brier_model": float(brier_score_loss(yy, pf)),
                    "brier_benchmark": float(brier_score_loss(yy, pbb)),
                    "delta_brier_model_minus_benchmark": float(brier_score_loss(yy, pf) - brier_score_loss(yy, pbb)),
                    "logloss_model": float(log_loss(yy, pf, labels=[0, 1])),
                    "logloss_benchmark": float(log_loss(yy, pbb, labels=[0, 1])),
                    "delta_logloss_model_minus_benchmark": float(log_loss(yy, pf, labels=[0, 1]) - log_loss(yy, pbb, labels=[0, 1])),
                    "dm_mean_loss_benchmark_minus_model": dm_mean,
                    "dm_stat": dm_stat,
                    "dm_p_value": dm_p,
                    "first_oos_date": str(min(used_dates).date()),
                    "last_oos_date": str(max(used_dates).date()),
                    "oos_step": cfg.oos_step,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(cfg.outdir / "residualized_rsec_oos_classification.csv", index=False)
    out.to_csv(cfg.outdir / "residual_oos_classification.csv", index=False)
    return out


def save_crisis_windows(data: pd.DataFrame, outdir: Path) -> None:
    calm = data[data["stress"] <= data["stress"].quantile(0.50)]
    calm_means = calm.mean(numeric_only=True)
    sample_means = data.mean(numeric_only=True)
    sample_stds = data.std(numeric_only=True, ddof=1)
    rows = []
    cols = ["stress", "rcse", "mmc", "rsec", "egap", "avg_corr", "vix", "resid_imported_gini", "resid_imported_top5_share"]
    for name, start, end in CRISIS_WINDOWS:
        sub = data[(data["Date"] >= pd.Timestamp(start)) & (data["Date"] <= pd.Timestamp(end))]
        row: Dict[str, object] = {"window": name, "start": start, "end": end, "n_obs": int(len(sub))}
        for col in cols:
            row[f"mean_{col}"] = sub[col].mean()
            row[f"delta_vs_calm_{col}"] = sub[col].mean() - calm_means[col]
            row[f"z_vs_full_sample_{col}"] = (sub[col].mean() - sample_means[col]) / sample_stds[col]
        rows.append(row)
    pd.DataFrame(rows).to_csv(outdir / "residual_crisis_window_diagnostics.csv", index=False)


def save_industry_shifts(data: pd.DataFrame, industry: pd.DataFrame, outdir: Path) -> None:
    date_state = data[["Date", "stress"]].copy()
    q90 = date_state["stress"].quantile(0.90)
    q50 = date_state["stress"].quantile(0.50)
    industry = industry.copy()
    industry["high_stress"] = industry["Date"].isin(set(date_state[date_state["stress"] >= q90]["Date"]))
    industry["calm"] = industry["Date"].isin(set(date_state[date_state["stress"] <= q50]["Date"]))
    rows = []
    for name, group in industry.groupby("industry"):
        high = group[group["high_stress"]]
        calm = group[group["calm"]]
        rows.append(
            {
                "industry": name,
                "source_high_minus_calm": high["resid_source_weight"].mean() - calm["resid_source_weight"].mean(),
                "exported_high_minus_calm": high["resid_exported_exposure"].mean() - calm["resid_exported_exposure"].mean(),
                "imported_high_minus_calm": high["resid_imported_exposure"].mean() - calm["resid_imported_exposure"].mean(),
                "mean_source_high": high["resid_source_weight"].mean(),
                "mean_exported_high": high["resid_exported_exposure"].mean(),
                "mean_imported_high": high["resid_imported_exposure"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "residual_exposure_flow_industry_summary.csv", index=False)
    summary.sort_values("imported_high_minus_calm", ascending=False).head(10).to_csv(
        outdir / "residual_top_imported_increases.csv", index=False
    )
    summary.sort_values("exported_high_minus_calm", ascending=False).head(10).to_csv(
        outdir / "residual_top_exported_increases.csv", index=False
    )
    summary.sort_values("source_high_minus_calm", ascending=False).head(10).to_csv(
        outdir / "residual_top_source_increases.csv", index=False
    )


def save_flow_sign_robustness(
    sign_daily: pd.DataFrame,
    imported_sum: Dict[str, np.ndarray],
    exported_sum: Dict[str, np.ndarray],
    assets: Sequence[str],
    cfg: Config,
) -> None:
    rows = []
    for path_type, group in sign_daily.groupby("path_type"):
        imported = imported_sum[path_type]
        exported = exported_sum[path_type]
        top_receivers = [assets[i] for i in np.argsort(imported)[::-1][:5]]
        top_sources = [assets[i] for i in np.argsort(exported)[::-1][:5]]
        rows.append(
            {
                "path_type": path_type,
                "imported_gini": float(group["imported_gini"].mean()),
                "imported_top5_share": float(group["imported_top5_share"].mean()),
                "imported_effective_n": float(group["imported_effective_n"].mean()),
                "exported_gini": float(group["exported_gini"].mean()),
                "indirect_path_share": float(group["indirect_path_share"].mean()),
                "top5_receivers": ";".join(top_receivers),
                "top5_sources": ";".join(top_sources),
            }
        )
    pd.DataFrame(rows).to_csv(cfg.outdir / "residual_flow_sign_robustness.csv", index=False)


def recompute_sensitivity_variant(
    returns: pd.DataFrame,
    assets: Sequence[str],
    baseline_top_receivers: Sequence[str],
    window: int,
    density: float,
    alpha: float,
    path_length: int,
    step: int,
) -> Dict[str, object]:
    n = len(assets)
    rows = []
    imported_sum = np.zeros(n, dtype=float)
    for end in range(window - 1, len(returns), step):
        date = returns.index[end]
        if date < pd.Timestamp(START_DATE) or date > pd.Timestamp(END_DATE):
            continue
        window_df = returns.iloc[end - window + 1 : end + 1]
        x = window_df.to_numpy(dtype=float)
        corr = np.corrcoef(x, rowvar=False)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        try:
            clean, raw_vals, _, lambda_plus = rmt_clean_correlation(corr, window)
            spec, _, _, _ = spectral_features(clean, raw_eigvals=raw_vals, lambda_plus=lambda_plus)
            rel_vol = window_df.std(axis=0, ddof=1).to_numpy(dtype=float) * math.sqrt(252.0)
            flow = residual_flow_features(clean, rel_vol, density=density, alpha=alpha, path_length=path_length)
        except ValueError:
            continue
        imported_sum += flow.imported
        rows.append(
            {
                "mmc": spec.mmc,
                "rsec": spec.rsec,
                "residual_largest_share": spec.residual_largest_share,
                "imported_gini": flow.imported_gini,
                "indirect_path_share": flow.indirect_share,
            }
        )
    df = pd.DataFrame(rows)
    top_receivers = [assets[i] for i in np.argsort(imported_sum)[::-1][:5]]
    overlap = len(set(top_receivers) & set(baseline_top_receivers)) / 5.0 if baseline_top_receivers else np.nan
    return {
        "window": window,
        "edge_density": density,
        "alpha": alpha,
        "path_length": path_length,
        "n_windows": int(len(df)),
        "corr_rsec_mmc": df["rsec"].corr(df["mmc"]) if len(df) else np.nan,
        "corr_rsec_residual_largest_share": df["rsec"].corr(df["residual_largest_share"]) if len(df) else np.nan,
        "top5_receivers": ";".join(top_receivers),
        "top5_receiver_jaccard_with_baseline": overlap,
        "imported_gini": df["imported_gini"].mean() if len(df) else np.nan,
        "indirect_path_share": df["indirect_path_share"].mean() if len(df) else np.nan,
    }


def run_sensitivity_grid(cfg: Config, sign_daily: pd.DataFrame) -> pd.DataFrame:
    returns = download_fama_french_returns(RAW_DIR, timeout=cfg.timeout, skip_download=True)
    returns = returns.dropna(how="any").sort_index()
    returns = returns.loc[
        (returns.index >= pd.Timestamp("1999-01-01")) & (returns.index <= pd.Timestamp(END_DATE))
    ]
    assets = list(returns.columns)
    sign = pd.read_csv(cfg.outdir / "residual_flow_sign_robustness.csv")
    baseline_receivers = (
        str(sign.loc[sign["path_type"] == "abs", "top5_receivers"].iloc[0]).split(";")
        if not sign.empty and (sign["path_type"] == "abs").any()
        else []
    )
    variants: List[Tuple[str, int, float, float, int]] = []
    for w in [126, 252, 504]:
        variants.append(("window", w, cfg.edge_density, cfg.alpha, cfg.path_length))
    for d in [0.05, 0.10, 0.20]:
        variants.append(("density", cfg.window, d, cfg.alpha, cfg.path_length))
    for a in [0.25, 0.50, 0.75]:
        variants.append(("alpha", cfg.window, cfg.edge_density, a, cfg.path_length))
    for L in [2, 4, 6]:
        variants.append(("path_length", cfg.window, cfg.edge_density, cfg.alpha, L))
    rows = []
    for family, window, density, alpha, path_length in variants:
        row = recompute_sensitivity_variant(
            returns,
            assets,
            baseline_receivers,
            window=window,
            density=density,
            alpha=alpha,
            path_length=path_length,
            step=cfg.sensitivity_step,
        )
        row["variant_family"] = family
        row["qualitative_stable"] = bool(
            np.isfinite(row["corr_rsec_mmc"])
            and abs(row["corr_rsec_mmc"]) < 0.6
            and row["top5_receiver_jaccard_with_baseline"] >= 0.4
        )
        rows.append(row)
    grid = pd.DataFrame(rows)
    grid.to_csv(cfg.outdir / "residual_sensitivity_grid.csv", index=False)
    summary = (
        grid.groupby("variant_family")
        .agg(
            n_variants=("variant_family", "size"),
            corr_rsec_mmc_min=("corr_rsec_mmc", "min"),
            corr_rsec_mmc_max=("corr_rsec_mmc", "max"),
            corr_rsec_q2_min=("corr_rsec_residual_largest_share", "min"),
            corr_rsec_q2_max=("corr_rsec_residual_largest_share", "max"),
            imported_gini_min=("imported_gini", "min"),
            imported_gini_max=("imported_gini", "max"),
            top5_jaccard_min=("top5_receiver_jaccard_with_baseline", "min"),
            stable_share=("qualitative_stable", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(cfg.outdir / "residual_sensitivity_summary.csv", index=False)
    return grid


def save_figures(data: pd.DataFrame, outdir: Path) -> None:
    import matplotlib.pyplot as plt

    def z(x: pd.Series) -> pd.Series:
        return (x - x.mean()) / x.std(ddof=1)

    monthly = data.set_index("Date")[["mmc", "rsec", "egap", "vix", "stress"]].resample("ME").mean().dropna()
    fig, ax = plt.subplots(figsize=(11, 5))
    for col, label in [("mmc", "MMC"), ("rsec", "RSEC"), ("egap", "EGAP"), ("vix", "VIX")]:
        ax.plot(monthly.index, z(monthly[col]), label=label, linewidth=1.4)
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_title("Residual spectral diagnostics and market stress proxies")
    ax.set_ylabel("Monthly z-score")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "figure_residual_spectral_series.png", dpi=220)
    plt.close(fig)

    ci_path = outdir / "same_mmc_rsec_matching_bootstrap_ci.csv"
    if ci_path.exists():
        ci = pd.read_csv(ci_path)
        show = ci[ci["metric"].isin(["vix", "realized_vol_ew", "resid_imported_gini", "resid_indirect_share"])].copy()
        show["label"] = show["metric"].map(DISPLAY_NAMES)
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        y = np.arange(len(show))
        err_low = show["estimate"] - show["ci_low_95"]
        err_high = show["ci_high_95"] - show["estimate"]
        ax.barh(y, show["estimate"], color="#4C78A8", alpha=0.85)
        ax.errorbar(show["estimate"], y, xerr=[err_low, err_high], fmt="none", ecolor="black", capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y, show["label"])
        ax.set_title("Same-market-mode high-minus-low RSEC differences with block-bootstrap CI")
        fig.tight_layout()
        fig.savefig(outdir / "figure_same_mmc_matching.png", dpi=220)
        plt.close(fig)

    flow_path = outdir / "residual_exposure_flow_industry_summary.csv"
    if flow_path.exists():
        flow = pd.read_csv(flow_path)
        top = flow.reindex(flow["imported_high_minus_calm"].abs().sort_values(ascending=False).index).head(12)
        matrix = top.set_index("industry")[["mean_imported_high", "imported_high_minus_calm", "mean_exported_high", "exported_high_minus_calm"]]
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="RdBu_r")
        ax.set_yticks(np.arange(len(matrix)), matrix.index)
        ax.set_xticks(np.arange(matrix.shape[1]), ["Imported high", "Imported shift", "Exported high", "Exported shift"], rotation=25, ha="right")
        ax.set_title("Residual exposure-flow heatmap")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(outdir / "figure_residual_flow_heatmap.png", dpi=220)
        plt.close(fig)

    audit_path = outdir / "residual_eigenvalue_redundancy_audit.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        show = audit[audit["variable"].isin(["residual_largest_share", "residual_top5_share", "residual_effective_rank", "residual_mp_outlier_count_nonleading"])]
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.barh(show["variable"], show["corr_with_rsec"], color="#F58518")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Correlation with RSEC")
        ax.set_title("Residual-spectrum redundancy audit")
        fig.tight_layout()
        fig.savefig(outdir / "figure_residual_eigenvalue_redundancy.png", dpi=220)
        plt.close(fig)


def save_results_readme(outdir: Path) -> None:
    text = """# results_final outputs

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
"""
    (outdir / "README_results.md").write_text(text)


def save_metadata(cfg: Config, data: pd.DataFrame) -> None:
    packages = {}
    for pkg in ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"]:
        try:
            packages[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            packages[pkg] = None
    outputs = sorted(p.name for p in cfg.outdir.glob("*") if p.is_file())
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": packages,
        "parameters": {
            "window": cfg.window,
            "edge_density": cfg.edge_density,
            "alpha": cfg.alpha,
            "path_length": cfg.path_length,
            "bootstrap_reps": cfg.bootstrap_reps,
            "block_length": cfg.block_length,
            "random_seed": cfg.seed,
            "oos_step": cfg.oos_step,
            "event_quantile": EVENT_QUANTILE,
            "sensitivity_step": cfg.sensitivity_step,
        },
        "data_date_range": {
            "start": str(data["Date"].min().date()),
            "end": str(data["Date"].max().date()),
            "n_windows": int(len(data)),
        },
        "output_files": outputs,
    }
    (cfg.outdir / "run_metadata.json").write_text(json.dumps(meta, indent=2))


def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
    parser = argparse.ArgumentParser(description="Residual market-mode manuscript pipeline")
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    parser.add_argument("--window", type=int, default=252)
    parser.add_argument("--edge-density", type=float, default=0.10)
    parser.add_argument("--alpha", type=float, default=0.50)
    parser.add_argument("--path-length", type=int, default=4)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--block-length", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--oos-step", type=int, default=5)
    parser.add_argument("--skip-download", action="store_true", default=True)
    parser.add_argument("--download", dest="skip_download", action="store_false")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--sensitivity-step", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)
    if args.window <= 49:
        raise ValueError("--window must exceed the 49-asset cross-section.")
    if not (0 < args.edge_density <= 1):
        raise ValueError("--edge-density must be in (0, 1].")
    if not (0 < args.alpha < 1):
        raise ValueError("--alpha must be in (0, 1).")
    if args.path_length < 1:
        raise ValueError("--path-length must be >= 1.")
    return Config(
        outdir=args.outdir,
        window=args.window,
        edge_density=args.edge_density,
        alpha=args.alpha,
        path_length=args.path_length,
        bootstrap_reps=args.bootstrap_reps,
        block_length=args.block_length,
        seed=args.seed,
        oos_step=args.oos_step,
        skip_download=args.skip_download,
        force_recompute=args.force_recompute,
        sensitivity_step=args.sensitivity_step,
        timeout=args.timeout,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = parse_args(argv)
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    features, industry, sign_daily = compute_residual_features(cfg)
    data = build_residual_model_data(features, cfg.outdir)
    save_summary(data, cfg.outdir)
    save_redundancy(data, cfg.outdir)
    save_matching_outputs(data, industry, cfg.outdir)
    moving_block_bootstrap_ci(data, strict_q2=False, reps=cfg.bootstrap_reps, block_length=cfg.block_length, seed=cfg.seed).to_csv(
        cfg.outdir / "same_mmc_rsec_matching_bootstrap_ci.csv", index=False
    )
    moving_block_bootstrap_ci(data, strict_q2=True, reps=cfg.bootstrap_reps, block_length=cfg.block_length, seed=cfg.seed + 1).to_csv(
        cfg.outdir / "same_mmc_same_q2_rsec_matching_bootstrap_ci.csv", index=False
    )
    save_crisis_windows(data, cfg.outdir)
    save_industry_shifts(data, industry, cfg.outdir)
    run_predictive_regressions(data, cfg.outdir)
    run_oos_models(data, cfg)
    if not (cfg.outdir / "residual_flow_sign_robustness.csv").exists():
        raise RuntimeError("residual_flow_sign_robustness.csv was not generated; rerun with --force-recompute.")
    run_sensitivity_grid(cfg, sign_daily)
    save_figures(data, cfg.outdir)
    save_results_readme(cfg.outdir)
    save_metadata(cfg, data)
    log(f"Done. Results saved under {cfg.outdir}.")


if __name__ == "__main__":
    main(sys.argv[1:])
