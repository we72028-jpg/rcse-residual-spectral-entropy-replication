#!/usr/bin/env python3
"""
Audit-ready experiment script for:
RMT-Cleaned Spectral Entropy of Signed Financial Correlation Networks.

The script downloads public data, computes rolling RMT-cleaned spectral
entropy measures, estimates HAC predictive regressions, and optionally runs
expanding-window out-of-sample stress-event classification.

Main data sources:
- Fama-French 49 Industry Portfolios Daily Returns
- OFR Financial Stress Index
- FRED VIXCLS, NFCI, ANFCI, STLFSI4

No empirical result should be reported in a paper until the generated tables
are reviewed against the mathematical and leakage audit checklist.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


FAMA_FRENCH_49_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "49_Industry_Portfolios_daily_CSV.zip"
)
OFR_FSI_CSV_URL = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

FRED_SERIES = {
    "vix": "VIXCLS",
    "nfci": "NFCI",
    "anfci": "ANFCI",
    "stlfsi4": "STLFSI4",
}


@dataclass
class ExperimentConfig:
    outdir: Path
    window: int
    edge_density: float
    horizons: List[int]
    stress: str
    train_end: str
    start_date: str
    end_date: Optional[str]
    run_oos: bool
    oos_step: int
    event_quantile: float
    skip_download: bool
    timeout: int


def log(msg: str) -> None:
    print(msg, flush=True)


def require_package_error(package: str) -> None:
    raise RuntimeError(
        f"Required package '{package}' is missing. Install requirements.txt first."
    )


def download_bytes(url: str, timeout: int = 60) -> bytes:
    try:
        import requests
    except ImportError:  # pragma: no cover
        require_package_error("requests")
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def parse_fama_french_49_daily_zip(content: bytes) -> pd.DataFrame:
    """Parse the Fama-French 49 industry daily zip into decimal returns."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("No CSV file found inside Fama-French zip file.")
        raw = zf.read(csv_names[0])

    text = raw.decode("latin1")
    lines = text.splitlines()

    header_idx = None
    for i, line in enumerate(lines):
        # Header usually starts with an empty first cell followed by industry names.
        if line.startswith(",") and ("Agric" in line or "Food" in line or "Soda" in line):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not locate the industry-return header row.")

    table_lines = [lines[header_idx]]
    for line in lines[header_idx + 1 :]:
        if not line.strip():
            break
        first = line.split(",", 1)[0].strip()
        if not re.fullmatch(r"\d{8}", first):
            break
        table_lines.append(line)

    if len(table_lines) < 2:
        raise ValueError("Parsed Fama-French table has no data rows.")

    df = pd.read_csv(io.StringIO("\n".join(table_lines)))
    first_col = df.columns[0]
    df = df.rename(columns={first_col: "Date"})
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Fama-French missing values are documented as -99.99 or -999.
    df = df.mask(df <= -99)
    # Fama-French returns are percentages; convert to decimals.
    df = df / 100.0
    return df


def download_fama_french_returns(raw_dir: Path, timeout: int, skip_download: bool) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_zip = raw_dir / "49_Industry_Portfolios_daily_CSV.zip"
    parsed_csv = raw_dir / "ff49_daily_returns_decimal.csv"

    if parsed_csv.exists() and skip_download:
        log(f"Reading cached parsed Fama-French returns: {parsed_csv}")
        return pd.read_csv(parsed_csv, parse_dates=["Date"]).set_index("Date").sort_index()

    if not raw_zip.exists() or not skip_download:
        log("Downloading Fama-French 49 industry daily returns...")
        content = download_bytes(FAMA_FRENCH_49_DAILY_URL, timeout=timeout)
        raw_zip.write_bytes(content)
    else:
        content = raw_zip.read_bytes()

    returns = parse_fama_french_49_daily_zip(content)
    returns.to_csv(parsed_csv, index_label="Date")
    return returns


def download_fred_series(series_id: str, raw_dir: Path, timeout: int, skip_download: bool) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"fred_{series_id}.csv"
    url = FRED_CSV_URL.format(series_id=series_id)

    if not csv_path.exists() or not skip_download:
        log(f"Downloading FRED series {series_id}...")
        content = download_bytes(url, timeout=timeout)
        csv_path.write_bytes(content)

    df = pd.read_csv(csv_path, na_values=[".", "", "NA"])
    date_col = "observation_date" if "observation_date" in df.columns else "DATE"
    if date_col not in df.columns:
        date_col = df.columns[0]
    value_cols = [c for c in df.columns if c != date_col]
    if not value_cols:
        raise ValueError(f"No value column found in FRED file for {series_id}.")
    value_col = value_cols[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    return df[[date_col, value_col]].rename(columns={date_col: "Date", value_col: series_id}).dropna(subset=["Date"]).set_index("Date").sort_index()


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def find_ofr_fsi_column(df: pd.DataFrame) -> str:
    candidates = [
        "OFR FSI",
        "Financial Stress Index",
        "FSI",
        "OFR Financial Stress Index",
        "Index",
    ]
    normalized = {normalize_name(c): c for c in df.columns}
    for candidate in candidates:
        key = normalize_name(candidate)
        if key in normalized:
            return normalized[key]

    # Fall back to first numeric non-date column with FSI in name.
    for col in df.columns:
        if col.lower() == "date":
            continue
        if "fsi" in col.lower() or "stress" in col.lower():
            return col

    numeric_cols = [c for c in df.columns if c.lower() != "date" and pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols:
        return numeric_cols[0]
    raise ValueError("Could not identify the main OFR FSI column in OFR CSV.")


def download_ofr_fsi(raw_dir: Path, timeout: int, skip_download: bool) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "ofr_fsi.csv"
    if not csv_path.exists() or not skip_download:
        log("Downloading OFR Financial Stress Index...")
        content = download_bytes(OFR_FSI_CSV_URL, timeout=timeout)
        csv_path.write_bytes(content)

    df = pd.read_csv(csv_path)
    if "Date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in df.columns:
        if col != "Date":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    main_col = find_ofr_fsi_column(df)
    df = df.rename(columns={main_col: "OFR_FSI"})
    return df.dropna(subset=["Date"]).set_index("Date").sort_index()


def entropy_from_psd(matrix: np.ndarray) -> float:
    """Von Neumann entropy for a positive semidefinite matrix."""
    matrix = (matrix + matrix.T) / 2.0
    eigvals = np.linalg.eigvalsh(matrix)
    eigvals = np.clip(eigvals, 0.0, None)
    total = eigvals.sum()
    if not np.isfinite(total) or total <= 0:
        return np.nan
    p = eigvals / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def rmt_clean_correlation(corr: np.ndarray, window: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Eigenvalue clipping with the Marchenko-Pastur upper edge."""
    n = corr.shape[0]
    q = n / float(window)
    lambda_plus = (1.0 + math.sqrt(q)) ** 2
    corr = (corr + corr.T) / 2.0

    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    eigvals = np.clip(eigvals, 0.0, None)

    info = eigvals > lambda_plus
    n_info = int(info.sum())
    if n_info == n:
        clipped = eigvals.copy()
        bulk_mean = np.nan
    else:
        bulk_mean = (n - eigvals[info].sum()) / float(n - n_info)
        bulk_mean = max(float(bulk_mean), 0.0)
        clipped = np.where(info, eigvals, bulk_mean)

    c0 = (eigvecs * clipped) @ eigvecs.T
    c0 = (c0 + c0.T) / 2.0
    diag = np.diag(c0)
    if np.any(diag <= 1e-12) or not np.all(np.isfinite(diag)):
        raise ValueError("Invalid diagonal after RMT clipping.")
    cleaned = c0 / np.sqrt(np.outer(diag, diag))
    cleaned = (cleaned + cleaned.T) / 2.0
    np.fill_diagonal(cleaned, 1.0)

    meta = {
        "q": q,
        "lambda_plus": lambda_plus,
        "n_info_eigs": n_info,
        "bulk_mean": bulk_mean,
        "raw_lambda1": float(eigvals[0]),
        "rmt_lambda1": float(np.linalg.eigvalsh(cleaned).max()),
    }
    return cleaned, meta


def signed_network_metrics(cleaned_corr: np.ndarray, edge_density: float) -> Dict[str, float]:
    n = cleaned_corr.shape[0]
    upper = np.triu_indices(n, k=1)
    weights = cleaned_corr[upper]
    abs_weights = np.abs(weights)
    n_edges = len(abs_weights)
    k = int(round(edge_density * n_edges))
    k = min(max(k, 1), n_edges)

    selected_flat = np.argpartition(abs_weights, -k)[-k:]
    s = np.zeros_like(cleaned_corr)
    rows = upper[0][selected_flat]
    cols = upper[1][selected_flat]
    s[rows, cols] = cleaned_corr[rows, cols]
    s[cols, rows] = cleaned_corr[rows, cols]
    np.fill_diagonal(s, 0.0)

    degree = np.abs(s).sum(axis=1)
    dmat = np.diag(degree)
    lap = dmat - s
    lap = (lap + lap.T) / 2.0
    eigvals = np.linalg.eigvalsh(lap)
    eig_min = float(np.min(eigvals))
    trace_lap = float(np.trace(lap))
    h_lap = entropy_from_psd(lap) if trace_lap > 0 else np.nan
    sle = 1.0 - h_lap / math.log(n) if np.isfinite(h_lap) else np.nan
    denom = float(np.trace(dmat) / n)
    conflict = eig_min / denom if denom > 0 else np.nan

    return {
        "signed_entropy": h_lap,
        "signed_sle": sle,
        "signed_conflict": conflict,
        "signed_lambda_min": eig_min,
        "signed_trace": trace_lap,
        "edge_density_actual": k / n_edges,
    }


def compute_rolling_features(
    returns: pd.DataFrame,
    window: int,
    edge_density: float,
) -> pd.DataFrame:
    if window <= returns.shape[1]:
        raise ValueError("window must be larger than the number of assets for q=N/W<1.")

    returns = returns.dropna(how="any")
    assets = list(returns.columns)
    n = len(assets)
    if n < 3:
        raise ValueError("Need at least three return series.")

    rows: List[Dict[str, float]] = []
    dates: List[pd.Timestamp] = []
    upper = np.triu_indices(n, k=1)

    for end in range(window - 1, len(returns)):
        window_df = returns.iloc[end - window + 1 : end + 1]
        x = window_df.to_numpy(dtype=float)
        if not np.all(np.isfinite(x)):
            continue

        corr = np.corrcoef(x, rowvar=False)
        corr = (corr + corr.T) / 2.0
        if not np.all(np.isfinite(corr)):
            continue
        np.fill_diagonal(corr, 1.0)

        raw_eigs = np.linalg.eigvalsh(corr)
        raw_h = entropy_from_psd(corr)
        raw_rcse = 1.0 - raw_h / math.log(n)
        avg_corr = float(np.mean(corr[upper]))
        lambda1_share = float(raw_eigs.max() / n)

        try:
            cleaned, meta = rmt_clean_correlation(corr, window)
        except ValueError:
            continue

        cleaned_h = entropy_from_psd(cleaned)
        rcse = 1.0 - cleaned_h / math.log(n)
        rmt_eigs = np.linalg.eigvalsh(cleaned)
        signed = signed_network_metrics(cleaned, edge_density=edge_density)

        ew_ret = window_df.mean(axis=1)
        realized_vol = float(ew_ret.std(ddof=1) * math.sqrt(252.0))
        current_mkt_ret = float(returns.iloc[end].mean())

        row = {
            "n_assets": n,
            "window": window,
            "avg_corr": avg_corr,
            "lambda1_share_raw": lambda1_share,
            "lambda1_share_rmt": float(rmt_eigs.max() / n),
            "entropy_raw": raw_h,
            "rcse_raw": raw_rcse,
            "entropy_rmt": cleaned_h,
            "rcse": rcse,
            "realized_vol_ew": realized_vol,
            "mkt_ret_ew": current_mkt_ret,
            **meta,
            **signed,
        }
        rows.append(row)
        dates.append(returns.index[end])

    features = pd.DataFrame(rows, index=pd.Index(dates, name="Date"))
    return features.sort_index()


def asof_join(base: pd.DataFrame, other: pd.DataFrame, column: str, out_name: str) -> pd.DataFrame:
    """Backward-looking merge: value at t is most recent observation dated <= t."""
    left = base.reset_index().sort_values("Date")
    right = other[[column]].reset_index().sort_values("Date")
    merged = pd.merge_asof(left, right, on="Date", direction="backward")
    merged = merged.set_index("Date")
    return merged.rename(columns={column: out_name})


def build_model_data(
    features: pd.DataFrame,
    vix: pd.DataFrame,
    stress_df: pd.DataFrame,
    stress_col: str,
    start_date: str,
    end_date: Optional[str],
) -> pd.DataFrame:
    data = features.copy().sort_index()
    data = asof_join(data, vix, "VIXCLS", "vix")
    data = asof_join(data, stress_df, stress_col, "stress")
    data = data.sort_index()
    if start_date:
        data = data.loc[data.index >= pd.Timestamp(start_date)]
    if end_date:
        data = data.loc[data.index <= pd.Timestamp(end_date)]
    return data


def select_stress_series(stress: str, ofr: pd.DataFrame, fred: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, str]:
    if stress == "ofr":
        return ofr, "OFR_FSI"
    if stress == "vix":
        return fred["vix"], "VIXCLS"
    if stress == "nfci":
        return fred["nfci"], "NFCI"
    if stress == "anfci":
        return fred["anfci"], "ANFCI"
    if stress == "stlfsi4":
        return fred["stlfsi4"], "STLFSI4"
    raise ValueError(f"Unsupported stress series: {stress}")


def feature_columns() -> List[str]:
    return [
        "rcse",
        "avg_corr",
        "lambda1_share_raw",
        "realized_vol_ew",
        "mkt_ret_ew",
        "vix",
        "signed_sle",
        "signed_conflict",
    ]


def benchmark_columns() -> List[str]:
    return [
        "avg_corr",
        "lambda1_share_raw",
        "realized_vol_ew",
        "mkt_ret_ew",
        "vix",
        "signed_sle",
        "signed_conflict",
    ]


def run_in_sample_regressions(data: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    try:
        import statsmodels.api as sm
    except ImportError:  # pragma: no cover
        require_package_error("statsmodels")

    rows = []
    cols = feature_columns()
    for h in horizons:
        d = data.copy()
        d["target"] = d["stress"].shift(-h) - d["stress"]
        d = d.dropna(subset=["target"] + cols)
        if len(d) < 100:
            log(f"Skipping h={h}: too few observations after dropping NA.")
            continue
        y = d["target"]
        x = sm.add_constant(d[cols], has_constant="add")
        maxlags = int(math.ceil(1.5 * h))
        fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        for name in fit.params.index:
            rows.append(
                {
                    "horizon": h,
                    "term": name,
                    "coef": float(fit.params[name]),
                    "std_err_hac": float(fit.bse[name]),
                    "t_stat_hac": float(fit.tvalues[name]),
                    "p_value_hac": float(fit.pvalues[name]),
                    "n_obs": int(fit.nobs),
                    "r_squared": float(fit.rsquared),
                    "hac_maxlags": maxlags,
                }
            )
    return pd.DataFrame(rows)


def newey_west_variance(x: np.ndarray, maxlags: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    centered = x - x.mean()
    gamma0 = float(np.mean(centered * centered))
    var = gamma0
    for lag in range(1, min(maxlags, n - 1) + 1):
        weight = 1.0 - lag / float(maxlags + 1)
        gamma = float(np.mean(centered[lag:] * centered[:-lag]))
        var += 2.0 * weight * gamma
    return max(var, 0.0)


def dm_test_loss_diff(loss_benchmark: np.ndarray, loss_full: np.ndarray, maxlags: int) -> Tuple[float, float, float]:
    try:
        from scipy.stats import norm
    except ImportError:  # pragma: no cover
        require_package_error("scipy")

    d = np.asarray(loss_benchmark, dtype=float) - np.asarray(loss_full, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return np.nan, np.nan, np.nan
    mean_d = float(d.mean())
    var_d = newey_west_variance(d, maxlags=maxlags)
    if not np.isfinite(var_d) or var_d <= 0:
        return mean_d, np.nan, np.nan
    stat = mean_d / math.sqrt(var_d / n)
    pval = 2.0 * (1.0 - norm.cdf(abs(stat)))
    return mean_d, float(stat), float(pval)


def run_oos_classification(
    data: pd.DataFrame,
    horizons: Iterable[int],
    train_end: str,
    event_quantile: float,
    step: int,
) -> pd.DataFrame:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:  # pragma: no cover
        require_package_error("scikit-learn")

    full_cols = feature_columns()
    bench_cols = benchmark_columns()
    rows = []
    train_end_ts = pd.Timestamp(train_end)

    for h in horizons:
        d = data.copy().sort_index()
        d["stress_future"] = d["stress"].shift(-h)
        initial_train = d.index <= train_end_ts
        threshold = d.loc[initial_train, "stress"].quantile(event_quantile)
        d["event"] = (d["stress_future"] > threshold).astype(float)
        d.loc[d["stress_future"].isna(), "event"] = np.nan

        needed = list(set(full_cols + bench_cols + ["event"]))
        valid = d.dropna(subset=needed).copy()
        if len(valid) < 250:
            log(f"Skipping OOS h={h}: too few valid observations.")
            continue

        y_true: List[int] = []
        p_full: List[float] = []
        p_bench: List[float] = []
        used_dates: List[pd.Timestamp] = []

        # Position-based loop prevents target leakage: a row j can train a forecast
        # at position i only if j+h <= i, so y_{j+h} would be known by date i.
        valid_positions = list(range(len(valid)))
        for pos in valid_positions:
            date = valid.index[pos]
            if date <= train_end_ts:
                continue
            if pos % max(step, 1) != 0:
                continue
            train_pos_end = pos - h
            if train_pos_end <= 50:
                continue
            train = valid.iloc[:train_pos_end]
            test = valid.iloc[[pos]]
            if train.index.max() > date:
                raise RuntimeError("Unexpected date ordering error.")
            if train["event"].nunique() < 2:
                continue

            full_model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("logit", LogisticRegression(max_iter=2000, solver="lbfgs")),
                ]
            )
            bench_model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("logit", LogisticRegression(max_iter=2000, solver="lbfgs")),
                ]
            )
            full_model.fit(train[full_cols], train["event"].astype(int))
            bench_model.fit(train[bench_cols], train["event"].astype(int))
            p_full.append(float(full_model.predict_proba(test[full_cols])[:, 1][0]))
            p_bench.append(float(bench_model.predict_proba(test[bench_cols])[:, 1][0]))
            y_true.append(int(test["event"].iloc[0]))
            used_dates.append(date)

        if len(y_true) < 20 or len(set(y_true)) < 2:
            log(f"Skipping OOS metrics h={h}: not enough classified events in test set.")
            continue

        y_arr = np.array(y_true, dtype=int)
        pf = np.array(p_full, dtype=float)
        pb = np.array(p_bench, dtype=float)
        eps = 1e-12
        pf_clip = np.clip(pf, eps, 1 - eps)
        pb_clip = np.clip(pb, eps, 1 - eps)
        loss_full = -(y_arr * np.log(pf_clip) + (1 - y_arr) * np.log(1 - pf_clip))
        loss_bench = -(y_arr * np.log(pb_clip) + (1 - y_arr) * np.log(1 - pb_clip))
        dm_mean, dm_stat, dm_p = dm_test_loss_diff(loss_bench, loss_full, maxlags=int(math.ceil(1.5 * h)))

        rows.append(
            {
                "horizon": h,
                "n_oos": len(y_arr),
                "event_quantile": event_quantile,
                "event_threshold_initial_train": float(threshold),
                "auc_full": float(roc_auc_score(y_arr, pf)),
                "auc_benchmark": float(roc_auc_score(y_arr, pb)),
                "delta_auc_full_minus_benchmark": float(roc_auc_score(y_arr, pf) - roc_auc_score(y_arr, pb)),
                "brier_full": float(brier_score_loss(y_arr, pf)),
                "brier_benchmark": float(brier_score_loss(y_arr, pb)),
                "delta_brier_full_minus_benchmark": float(brier_score_loss(y_arr, pf) - brier_score_loss(y_arr, pb)),
                "logloss_full": float(log_loss(y_arr, pf, labels=[0, 1])),
                "logloss_benchmark": float(log_loss(y_arr, pb, labels=[0, 1])),
                "delta_logloss_full_minus_benchmark": float(log_loss(y_arr, pf, labels=[0, 1]) - log_loss(y_arr, pb, labels=[0, 1])),
                "dm_mean_loss_benchmark_minus_full": dm_mean,
                "dm_stat": dm_stat,
                "dm_p_value": dm_p,
                "first_oos_date": str(min(used_dates).date()),
                "last_oos_date": str(max(used_dates).date()),
                "oos_step": step,
            }
        )
    return pd.DataFrame(rows)


def save_summary_statistics(data: pd.DataFrame, outdir: Path) -> None:
    cols = [
        "stress",
        "rcse",
        "rcse_raw",
        "entropy_rmt",
        "avg_corr",
        "lambda1_share_raw",
        "lambda1_share_rmt",
        "realized_vol_ew",
        "vix",
        "signed_sle",
        "signed_conflict",
    ]
    available = [c for c in cols if c in data.columns]
    summary = data[available].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T
    summary.to_csv(outdir / "summary_statistics.csv")


def save_plot(data: pd.DataFrame, outdir: Path, stress_name: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        log("matplotlib not installed; skipping plot.")
        return

    plot_df = data[["rcse", "stress"]].dropna().copy()
    if plot_df.empty:
        return
    plot_df["rcse_z"] = (plot_df["rcse"] - plot_df["rcse"].mean()) / plot_df["rcse"].std(ddof=1)
    plot_df["stress_z"] = (plot_df["stress"] - plot_df["stress"].mean()) / plot_df["stress"].std(ddof=1)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df.index, plot_df["rcse_z"], label="RCSE z-score")
    ax.plot(plot_df.index, plot_df["stress_z"], label=f"{stress_name} z-score")
    ax.set_title("RMT-cleaned spectral concentration versus stress index")
    ax.set_xlabel("Date")
    ax.set_ylabel("Z-score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "figure_rcse_stress.png", dpi=200)
    plt.close(fig)


def run_experiment(cfg: ExperimentConfig) -> None:
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    raw_dir = cfg.outdir / "raw"

    returns = download_fama_french_returns(raw_dir, timeout=cfg.timeout, skip_download=cfg.skip_download)
    returns = returns.dropna(how="any")

    fred = {
        key: download_fred_series(series_id, raw_dir, timeout=cfg.timeout, skip_download=cfg.skip_download)
        for key, series_id in FRED_SERIES.items()
    }
    ofr = download_ofr_fsi(raw_dir, timeout=cfg.timeout, skip_download=cfg.skip_download)

    log("Computing rolling spectral features...")
    features = compute_rolling_features(returns, window=cfg.window, edge_density=cfg.edge_density)
    features.to_csv(cfg.outdir / "features.csv", index_label="Date")

    stress_df, stress_col = select_stress_series(cfg.stress, ofr=ofr, fred=fred)
    model_data = build_model_data(
        features,
        vix=fred["vix"],
        stress_df=stress_df,
        stress_col=stress_col,
        start_date=cfg.start_date,
        end_date=cfg.end_date,
    )
    model_data.to_csv(cfg.outdir / "model_data.csv", index_label="Date")

    save_summary_statistics(model_data, cfg.outdir)
    save_plot(model_data, cfg.outdir, stress_name=cfg.stress.upper())

    log("Estimating in-sample HAC predictive regressions...")
    insample = run_in_sample_regressions(model_data, horizons=cfg.horizons)
    insample.to_csv(cfg.outdir / "in_sample_predictive_regressions.csv", index=False)

    if cfg.run_oos:
        log("Running expanding-window out-of-sample classification...")
        oos = run_oos_classification(
            model_data,
            horizons=cfg.horizons,
            train_end=cfg.train_end,
            event_quantile=cfg.event_quantile,
            step=cfg.oos_step,
        )
        oos.to_csv(cfg.outdir / "oos_classification.csv", index=False)
    else:
        log("Skipping OOS classification. Add --run-oos to run it.")

    log(f"Done. Results saved to: {cfg.outdir}")


def parse_args(argv: Optional[List[str]] = None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="RCSE systemic-stress experiment")
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    parser.add_argument("--window", type=int, default=252)
    parser.add_argument("--edge-density", type=float, default=0.10)
    parser.add_argument("--horizons", type=str, default="1,5,20,60")
    parser.add_argument("--stress", choices=["ofr", "vix", "nfci", "anfci", "stlfsi4"], default="ofr")
    parser.add_argument("--train-end", type=str, default="2010-12-31")
    parser.add_argument("--start-date", type=str, default="2000-01-01")
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--run-oos", action="store_true")
    parser.add_argument("--oos-step", type=int, default=1)
    parser.add_argument("--event-quantile", type=float, default=0.90)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    if not horizons:
        raise ValueError("At least one horizon must be supplied.")
    if not (0 < args.edge_density <= 1):
        raise ValueError("--edge-density must be in (0, 1].")
    if not (0 < args.event_quantile < 1):
        raise ValueError("--event-quantile must be in (0, 1).")
    if args.oos_step < 1:
        raise ValueError("--oos-step must be >= 1.")

    return ExperimentConfig(
        outdir=args.outdir,
        window=args.window,
        edge_density=args.edge_density,
        horizons=horizons,
        stress=args.stress,
        train_end=args.train_end,
        start_date=args.start_date,
        end_date=args.end_date,
        run_oos=args.run_oos,
        oos_step=args.oos_step,
        event_quantile=args.event_quantile,
        skip_download=args.skip_download,
        timeout=args.timeout,
    )


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    run_experiment(cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
