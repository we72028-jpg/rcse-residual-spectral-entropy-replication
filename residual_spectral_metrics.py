"""
Residual spectral entropy and market-mode-removed exposure-flow metrics.

This module implements the revised innovation layer for the manuscript:
1. total RMT-cleaned spectral concentration (RCSE) as a benchmark;
2. market-mode concentration (MMC = p1);
3. residual spectral entropy concentration (RSEC), conditioned on p1;
4. entropy gap relative to the rank-one-plus-flat benchmark (EGAP);
5. residual information-mode source weights; and
6. residual path-mediated exposure-flow matrix.

The functions are data-agnostic. Feed each rolling-window return matrix into
`window_features(...)` or use the lower-level functions directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np


_EPS = 1e-12


@dataclass
class ResidualSpectralFeatures:
    rcse: float
    mmc: float
    rsec: float
    egap: float
    entropy_total: float
    entropy_residual: float
    entropy_rank_one_flat: float
    residual_mass: float
    n_positive_residual_excess: int
    residual_largest_share: float
    residual_top2_share: float
    residual_top3_share: float
    residual_top5_share: float
    residual_hhi: float
    residual_participation_ratio: float
    residual_effective_rank: float
    residual_modes_above_flat: int
    residual_modes_above_flat_strict: int
    residual_mp_outlier_count_nonleading: float
    residual_flat_kl: float
    normalized_residual_flat_kl: float


@dataclass
class ResidualFlowFeatures:
    source_weights: np.ndarray
    residual_correlation: np.ndarray
    adjacency: np.ndarray
    path_kernel: np.ndarray
    flow: np.ndarray
    exported: np.ndarray
    imported: np.ndarray
    exported_gini: float
    imported_gini: float
    imported_top5_share: float
    imported_effective_n: float
    indirect_share: float


def _safe_eigh_symmetric(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return descending eigenvalues and matching eigenvectors for a symmetric matrix."""
    matrix = np.asarray(matrix, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    vals, vecs = np.linalg.eigh(matrix)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    vals = np.where(vals < 0.0, np.maximum(vals, -1e-10), vals)
    vals = np.clip(vals, 0.0, None)
    return vals, vecs


def rmt_clean_correlation(corr: np.ndarray, window_length: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    RMT eigenvalue clipping for a sample correlation matrix.

    Parameters
    ----------
    corr:
        N x N sample correlation matrix.
    window_length:
        Rolling-window length W used to estimate corr.

    Returns
    -------
    clean_corr:
        Unit-diagonal PSD cleaned correlation matrix after diagonal rescaling.
    raw_eigvals:
        Descending raw eigenvalues of corr.
    clipped_eigvals:
        Descending clipped eigenvalues before diagonal rescaling.
    lambda_plus:
        Marchenko-Pastur upper edge.
    """
    corr = np.asarray(corr, dtype=float)
    n = corr.shape[0]
    if corr.shape != (n, n):
        raise ValueError("corr must be square")
    if window_length <= n:
        raise ValueError("This implementation assumes W > N; adjust RMT cleaning for W <= N.")

    raw_vals, raw_vecs = _safe_eigh_symmetric(corr)
    q = n / float(window_length)
    lambda_plus = (1.0 + np.sqrt(q)) ** 2
    signal = raw_vals > lambda_plus
    if np.any(~signal):
        bulk_mean = (n - raw_vals[signal].sum()) / max(1, np.count_nonzero(~signal))
    else:
        bulk_mean = 0.0
    clipped_vals = np.where(signal, raw_vals, bulk_mean)
    clipped_vals = np.clip(clipped_vals, 0.0, None)

    c0 = (raw_vecs * clipped_vals) @ raw_vecs.T
    c0 = 0.5 * (c0 + c0.T)
    d = np.diag(c0).copy()
    if np.any(d <= 0):
        raise ValueError("Non-positive diagonal after RMT clipping; cannot rescale to correlation.")
    inv_sqrt_d = np.diag(1.0 / np.sqrt(d))
    clean_corr = inv_sqrt_d @ c0 @ inv_sqrt_d
    clean_corr = 0.5 * (clean_corr + clean_corr.T)
    np.fill_diagonal(clean_corr, 1.0)
    return clean_corr, raw_vals, clipped_vals, lambda_plus


def spectral_features(
    clean_corr: np.ndarray,
    raw_eigvals: Optional[np.ndarray] = None,
    lambda_plus: Optional[float] = None,
) -> Tuple[ResidualSpectralFeatures, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute RCSE, MMC, RSEC, and EGAP from a cleaned correlation matrix.

    Returns features plus eigenvalue probabilities p, residual probabilities q_resid,
    and eigenvectors U.
    """
    clean_corr = np.asarray(clean_corr, dtype=float)
    n = clean_corr.shape[0]
    vals, vecs = _safe_eigh_symmetric(clean_corr)
    trace = vals.sum()
    if trace <= 0:
        raise ValueError("clean_corr has non-positive trace")
    p = vals / trace
    p = np.clip(p, 0.0, None)
    p = p / p.sum()

    entropy_total = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
    rcse = float(1.0 - entropy_total / np.log(n))
    mmc = float(p[0])
    residual_mass = max(0.0, 1.0 - mmc)

    if residual_mass <= _EPS:
        q_resid = np.full(n - 1, 1.0 / (n - 1))
        entropy_residual = 0.0
        rsec = 1.0
        h_rank_one_flat = entropy_total
        egap = 0.0
    else:
        q_resid = p[1:] / residual_mass
        q_resid = np.clip(q_resid, 0.0, None)
        q_resid = q_resid / q_resid.sum()
        entropy_residual = float(-np.sum(q_resid[q_resid > 0] * np.log(q_resid[q_resid > 0])))
        rsec = float(1.0 - entropy_residual / np.log(n - 1))
        h_rank_one_flat = float(-mmc * np.log(mmc) - residual_mass * np.log(residual_mass / (n - 1)))
        egap = float(h_rank_one_flat - entropy_total)

    excess = np.maximum(q_resid - 1.0 / (n - 1), 0.0)
    flat = 1.0 / (n - 1)
    residual_flat_kl = float(np.log(n - 1) - entropy_residual)
    normalized_residual_flat_kl = float(residual_flat_kl / np.log(n - 1))
    residual_hhi = float(np.sum(q_resid ** 2))
    residual_participation_ratio = float(1.0 / residual_hhi) if residual_hhi > _EPS else float("nan")
    residual_effective_rank = float(np.exp(entropy_residual))
    sorted_q = np.sort(q_resid)[::-1]
    residual_largest_share = float(sorted_q[0]) if sorted_q.size else float("nan")
    residual_top2_share = float(sorted_q[: min(2, sorted_q.size)].sum())
    residual_top3_share = float(sorted_q[: min(3, sorted_q.size)].sum())
    residual_top5_share = float(sorted_q[: min(5, sorted_q.size)].sum())
    residual_modes_above_flat = int(np.count_nonzero(q_resid > flat))
    residual_modes_above_flat_strict = int(np.count_nonzero(q_resid > flat + 1e-10))
    if raw_eigvals is not None and lambda_plus is not None and np.isfinite(lambda_plus):
        raw_vals = np.asarray(raw_eigvals, dtype=float).ravel()
        raw_vals = np.sort(raw_vals)[::-1]
        raw_nonleading = int(np.count_nonzero(raw_vals[1:] > lambda_plus + 1e-10))
        clean_nonleading = int(np.count_nonzero(vals[1:] > lambda_plus + 1e-10))
        residual_mp_outlier_count_nonleading = float(max(raw_nonleading, clean_nonleading))
    else:
        residual_mp_outlier_count_nonleading = float("nan")

    if abs(normalized_residual_flat_kl - rsec) > 1e-9:
        raise AssertionError("normalized_residual_flat_kl and rsec differ beyond tolerance")
    if not (-1e-9 <= rsec <= 1.0 + 1e-9):
        raise AssertionError("rsec outside [0, 1] beyond numerical tolerance")
    if abs(residual_effective_rank - np.exp(entropy_residual)) > 1e-9:
        raise AssertionError("residual effective rank check failed")
    if not np.isfinite(residual_participation_ratio):
        raise AssertionError("residual participation ratio is not finite")

    features = ResidualSpectralFeatures(
        rcse=rcse,
        mmc=mmc,
        rsec=rsec,
        egap=egap,
        entropy_total=entropy_total,
        entropy_residual=entropy_residual,
        entropy_rank_one_flat=h_rank_one_flat,
        residual_mass=residual_mass,
        n_positive_residual_excess=int(np.count_nonzero(excess > _EPS)),
        residual_largest_share=residual_largest_share,
        residual_top2_share=residual_top2_share,
        residual_top3_share=residual_top3_share,
        residual_top5_share=residual_top5_share,
        residual_hhi=residual_hhi,
        residual_participation_ratio=residual_participation_ratio,
        residual_effective_rank=residual_effective_rank,
        residual_modes_above_flat=residual_modes_above_flat,
        residual_modes_above_flat_strict=residual_modes_above_flat_strict,
        residual_mp_outlier_count_nonleading=residual_mp_outlier_count_nonleading,
        residual_flat_kl=residual_flat_kl,
        normalized_residual_flat_kl=normalized_residual_flat_kl,
    )
    return features, p, q_resid, vecs


def residual_source_weights(clean_corr: np.ndarray) -> np.ndarray:
    """Industry source weights based on positive residual spectral excess."""
    features, p, q_resid, vecs = spectral_features(clean_corr)
    n = clean_corr.shape[0]
    excess = np.maximum(q_resid - 1.0 / (n - 1), 0.0)
    denom = excess.sum()
    if denom <= _EPS:
        return np.full(n, 1.0 / n)
    # vecs[:, 1:] corresponds to residual modes k=2,...,N.
    weights = (vecs[:, 1:] ** 2) @ (excess / denom)
    weights = np.clip(weights, 0.0, None)
    return weights / weights.sum()


def market_mode_removed_correlation(clean_corr: np.ndarray) -> np.ndarray:
    """Remove the leading eigen-component from the cleaned correlation matrix."""
    vals, vecs = _safe_eigh_symmetric(clean_corr)
    residual = clean_corr - vals[0] * np.outer(vecs[:, 0], vecs[:, 0])
    residual = 0.5 * (residual + residual.T)
    np.fill_diagonal(residual, 0.0)
    return residual


def top_residual_adjacency(matrix: np.ndarray, density: float = 0.10, path_type: str = "abs") -> np.ndarray:
    """Keep the top density fraction of off-diagonal residual links.

    path_type can be:
    - "abs": absolute residual correlations;
    - "positive": positive residual correlations only;
    - "negative": magnitudes of negative residual correlations only.
    """
    if not (0 < density <= 1):
        raise ValueError("density must be in (0, 1]")
    m = np.asarray(matrix, dtype=float)
    n = m.shape[0]
    if m.shape != (n, n):
        raise ValueError("matrix must be square")
    if path_type == "abs":
        weights = np.abs(m).copy()
    elif path_type in {"positive", "positive_only"}:
        weights = np.maximum(m, 0.0)
    elif path_type in {"negative", "negative_only"}:
        weights = np.maximum(-m, 0.0)
    else:
        raise ValueError("path_type must be 'abs', 'positive', or 'negative'")
    np.fill_diagonal(weights, 0.0)
    tri = np.triu_indices(n, k=1)
    values = weights[tri]
    values = values[values > _EPS]
    if values.size == 0:
        return np.zeros_like(weights)
    n_edges = max(1, int(np.ceil(density * len(values))))
    cutoff = np.partition(values, -n_edges)[-n_edges]
    adj = np.where(weights >= cutoff, weights, 0.0)
    np.fill_diagonal(adj, 0.0)
    # Ensure exact symmetry and avoid possible threshold asymmetry.
    adj = np.maximum(adj, adj.T)
    return adj


def top_abs_adjacency(matrix: np.ndarray, density: float = 0.10) -> np.ndarray:
    """Backward-compatible absolute residual adjacency."""
    return top_residual_adjacency(matrix, density=density, path_type="abs")


def path_kernel(adjacency: np.ndarray, alpha: float = 0.50, path_length: int = 4) -> Tuple[np.ndarray, float]:
    """Direct-and-indirect path kernel sum_{l=1}^L alpha^l Ahat^l."""
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0, 1)")
    if path_length < 1:
        raise ValueError("path_length must be >= 1")
    adj = np.asarray(adjacency, dtype=float)
    vals = np.linalg.eigvalsh(0.5 * (adj + adj.T))
    rho = float(np.max(np.abs(vals)))
    if rho <= _EPS:
        return np.zeros_like(adj), 0.0
    ahat = adj / rho
    kernel = np.zeros_like(adj)
    power = np.eye(adj.shape[0])
    for ell in range(1, path_length + 1):
        power = power @ ahat
        kernel += (alpha ** ell) * power
    np.fill_diagonal(kernel, 0.0)
    return kernel, rho


def gini(x: np.ndarray) -> float:
    """Gini coefficient for a nonnegative vector."""
    x = np.asarray(x, dtype=float).ravel()
    if np.any(x < -_EPS):
        raise ValueError("gini input must be nonnegative")
    x = np.clip(x, 0.0, None)
    total = x.sum()
    if total <= _EPS:
        return 0.0
    xs = np.sort(x)
    n = len(xs)
    return float((2.0 * np.sum((np.arange(1, n + 1)) * xs) / (n * total)) - (n + 1.0) / n)


def effective_n(x: np.ndarray) -> float:
    """Entropy effective number for a nonnegative vector."""
    x = np.asarray(x, dtype=float).ravel()
    x = np.clip(x, 0.0, None)
    total = x.sum()
    if total <= _EPS:
        return 0.0
    p = x / total
    h = -np.sum(p[p > 0] * np.log(p[p > 0]))
    return float(np.exp(h))


def residual_flow_features(
    clean_corr: np.ndarray,
    relative_volatility: Optional[np.ndarray] = None,
    density: float = 0.10,
    alpha: float = 0.50,
    path_length: int = 4,
    path_type: str = "abs",
) -> ResidualFlowFeatures:
    """Compute residual path-mediated exposure-flow features."""
    n = clean_corr.shape[0]
    source = residual_source_weights(clean_corr)
    residual_corr = market_mode_removed_correlation(clean_corr)
    adj = top_residual_adjacency(residual_corr, density=density, path_type=path_type)
    kernel, _ = path_kernel(adj, alpha=alpha, path_length=path_length)

    if relative_volatility is None:
        rel_vol = np.ones(n)
    else:
        rel_vol = np.asarray(relative_volatility, dtype=float).ravel()
        if rel_vol.shape[0] != n:
            raise ValueError("relative_volatility length must match clean_corr dimension")
        rel_vol = np.clip(rel_vol, _EPS, None)
        rel_vol = rel_vol / np.mean(rel_vol)

    raw_flow = source[:, None] * kernel * rel_vol[None, :]
    denom = raw_flow.sum()
    if denom <= _EPS:
        flow = np.zeros_like(raw_flow)
    else:
        flow = raw_flow / denom

    exported = flow.sum(axis=1)
    imported = flow.sum(axis=0)

    # Direct share uses only the first path term alpha * Ahat. If rho=0, both are zero.
    vals = np.linalg.eigvalsh(0.5 * (adj + adj.T))
    rho = float(np.max(np.abs(vals))) if vals.size else 0.0
    if rho > _EPS:
        ahat = adj / rho
        direct_kernel = alpha * ahat
        direct_raw = source[:, None] * direct_kernel * rel_vol[None, :]
        direct_share = float(direct_raw.sum() / raw_flow.sum()) if raw_flow.sum() > _EPS else 0.0
    else:
        direct_share = 0.0
    indirect_share = max(0.0, 1.0 - direct_share)

    imported_sorted = np.sort(imported)[::-1]
    top5_share = float(imported_sorted[: min(5, n)].sum())

    return ResidualFlowFeatures(
        source_weights=source,
        residual_correlation=residual_corr,
        adjacency=adj,
        path_kernel=kernel,
        flow=flow,
        exported=exported,
        imported=imported,
        exported_gini=gini(exported),
        imported_gini=gini(imported),
        imported_top5_share=top5_share,
        imported_effective_n=effective_n(imported),
        indirect_share=indirect_share,
    )


def window_features(
    standardized_returns_window: np.ndarray,
    density: float = 0.10,
    alpha: float = 0.50,
    path_length: int = 4,
) -> Dict[str, float]:
    """
    Convenience wrapper for one rolling window.

    standardized_returns_window must be W x N or N x W. The function infers the
    orientation by assuming W > N.
    """
    z = np.asarray(standardized_returns_window, dtype=float)
    if z.ndim != 2:
        raise ValueError("standardized_returns_window must be 2D")
    # Orient to W x N.
    if z.shape[0] < z.shape[1]:
        z = z.T
    w, n = z.shape
    corr = np.corrcoef(z, rowvar=False)
    clean_corr, _, _, lambda_plus = rmt_clean_correlation(corr, window_length=w)
    spec, _, _, _ = spectral_features(clean_corr)
    rel_vol = np.std(z, axis=0, ddof=1)
    rel_vol = rel_vol / np.mean(rel_vol)
    flow = residual_flow_features(clean_corr, rel_vol, density=density, alpha=alpha, path_length=path_length)
    return {
        "lambda_plus": lambda_plus,
        "rcse": spec.rcse,
        "mmc": spec.mmc,
        "rsec": spec.rsec,
        "egap": spec.egap,
        "entropy_total": spec.entropy_total,
        "entropy_residual": spec.entropy_residual,
        "entropy_rank_one_flat": spec.entropy_rank_one_flat,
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
        "resid_exported_gini": flow.exported_gini,
        "resid_imported_gini": flow.imported_gini,
        "resid_imported_top5_share": flow.imported_top5_share,
        "resid_imported_effective_n": flow.imported_effective_n,
        "resid_indirect_share": flow.indirect_share,
    }


if __name__ == "__main__":
    # Smoke test on simulated data with one market factor and two residual factors.
    rng = np.random.default_rng(123)
    w, n = 252, 49
    market = rng.normal(size=(w, 1))
    sector1 = rng.normal(size=(w, 1))
    sector2 = rng.normal(size=(w, 1))
    eps = rng.normal(size=(w, n))
    load = np.zeros((1, n)) + 0.45
    load_sector = np.zeros((2, n))
    load_sector[0, :20] = 0.25
    load_sector[1, 20:35] = 0.20
    x = market @ load + np.c_[sector1, sector2] @ load_sector + 0.75 * eps
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    print(window_features(x))
