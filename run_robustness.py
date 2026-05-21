#!/usr/bin/env python3
"""One-factor-at-a-time robustness runner for the RCSE manuscript."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd

from experiment_rcse import (
    FRED_SERIES,
    build_model_data,
    compute_rolling_features,
    download_fama_french_returns,
    download_fred_series,
    download_ofr_fsi,
    run_in_sample_regressions,
    run_oos_classification,
    select_stress_series,
)


RAW_DIR = Path("results_final/raw")
OUTDIR = Path("results_robustness")
HORIZONS = [1, 5, 20, 60]
TRAIN_END = "2010-12-31"
START_DATE = "2000-01-01"
BASELINE = {
    "window": 252,
    "edge_density": 0.10,
    "stress": "ofr",
    "event_quantile": 0.90,
}


def config_name(label: str, cfg: Dict[str, object]) -> str:
    return (
        f"{label}_W{cfg['window']}_E{str(cfg['edge_density']).replace('.', 'p')}"
        f"_{cfg['stress']}_Q{str(cfg['event_quantile']).replace('.', 'p')}"
    )


def iter_configs() -> Iterable[Tuple[str, Dict[str, object]]]:
    yield "baseline", dict(BASELINE)
    for window in [126, 504]:
        cfg = dict(BASELINE)
        cfg["window"] = window
        yield f"window_{window}", cfg
    for edge_density in [0.05, 0.20]:
        cfg = dict(BASELINE)
        cfg["edge_density"] = edge_density
        yield f"edge_{edge_density}", cfg
    for stress in ["nfci", "stlfsi4", "vix"]:
        cfg = dict(BASELINE)
        cfg["stress"] = stress
        yield f"stress_{stress}", cfg
    for event_quantile in [0.85, 0.95]:
        cfg = dict(BASELINE)
        cfg["event_quantile"] = event_quantile
        yield f"threshold_{event_quantile}", cfg


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    returns = download_fama_french_returns(RAW_DIR, timeout=60, skip_download=True).dropna(how="any")
    fred = {
        key: download_fred_series(series_id, RAW_DIR, timeout=60, skip_download=True)
        for key, series_id in FRED_SERIES.items()
    }
    ofr = download_ofr_fsi(RAW_DIR, timeout=60, skip_download=True)

    feature_cache: Dict[Tuple[int, float], pd.DataFrame] = {}
    insample_rows = []
    oos_rows = []
    summary_rows = []

    for label, cfg in iter_configs():
        name = config_name(label, cfg)
        window = int(cfg["window"])
        edge_density = float(cfg["edge_density"])
        stress = str(cfg["stress"])
        event_quantile = float(cfg["event_quantile"])
        print(f"Running robustness config: {name}", flush=True)

        feature_key = (window, edge_density)
        if feature_key not in feature_cache:
            feature_path = OUTDIR / f"features_W{window}_E{str(edge_density).replace('.', 'p')}.csv"
            if feature_path.exists():
                feature_cache[feature_key] = (
                    pd.read_csv(feature_path, parse_dates=["Date"]).set_index("Date").sort_index()
                )
            else:
                features = compute_rolling_features(returns, window=window, edge_density=edge_density)
                features.to_csv(feature_path, index_label="Date")
                feature_cache[feature_key] = features

        stress_df, stress_col = select_stress_series(stress, ofr=ofr, fred=fred)
        model_data = build_model_data(
            feature_cache[feature_key],
            vix=fred["vix"],
            stress_df=stress_df,
            stress_col=stress_col,
            start_date=START_DATE,
            end_date=None,
        )

        insample = run_in_sample_regressions(model_data, HORIZONS)
        insample = insample[insample["term"] == "rcse"].copy()
        insample.insert(0, "config", name)
        insample.insert(1, "label", label)
        insample.insert(2, "window", window)
        insample.insert(3, "edge_density", edge_density)
        insample.insert(4, "stress", stress)
        insample.insert(5, "event_quantile", event_quantile)
        insample_rows.append(insample)

        oos = run_oos_classification(
            model_data,
            HORIZONS,
            train_end=TRAIN_END,
            event_quantile=event_quantile,
            step=5,
        )
        if not oos.empty:
            oos.insert(0, "config", name)
            oos.insert(1, "label", label)
            oos.insert(2, "window", window)
            oos.insert(3, "edge_density", edge_density)
            oos.insert(4, "stress", stress)
            oos_rows.append(oos)

        rcse_5_20_60 = insample[insample["horizon"].isin([5, 20, 60])]
        any_positive_sig = bool(
            ((rcse_5_20_60["coef"] > 0) & (rcse_5_20_60["p_value_hac"] < 0.05)).any()
        )
        if oos.empty:
            any_oos_loss_improvement = False
            mean_delta_brier = float("nan")
            mean_delta_logloss = float("nan")
        else:
            any_oos_loss_improvement = bool(
                ((oos["delta_brier_full_minus_benchmark"] < 0)
                 | (oos["delta_logloss_full_minus_benchmark"] < 0)).any()
            )
            mean_delta_brier = float(oos["delta_brier_full_minus_benchmark"].mean())
            mean_delta_logloss = float(oos["delta_logloss_full_minus_benchmark"].mean())

        summary_rows.append(
            {
                "config": name,
                "label": label,
                "window": window,
                "edge_density": edge_density,
                "stress": stress,
                "event_quantile": event_quantile,
                "any_positive_significant_rcse_main_horizons": any_positive_sig,
                "any_oos_loss_improvement": any_oos_loss_improvement,
                "mean_delta_brier_full_minus_benchmark": mean_delta_brier,
                "mean_delta_logloss_full_minus_benchmark": mean_delta_logloss,
            }
        )

    pd.concat(insample_rows, ignore_index=True).to_csv(
        OUTDIR / "robustness_in_sample_rcse.csv", index=False
    )
    pd.concat(oos_rows, ignore_index=True).to_csv(
        OUTDIR / "robustness_oos_classification.csv", index=False
    )
    pd.DataFrame(summary_rows).to_csv(OUTDIR / "robustness_grid_summary.csv", index=False)
    print(f"Done. Robustness summaries saved to {OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
