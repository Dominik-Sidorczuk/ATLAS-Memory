"""Vectorized Statistical Core (Single Source of Truth for ATLAS DS Math)."""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
from scipy.signal import lombscargle
from scipy.spatial import cKDTree
from scipy.spatial.distance import jensenshannon
from scipy.special import digamma, ndtri
from scipy.stats import chi2, entropy, ks_2samp, mannwhitneyu, pearsonr, wasserstein_distance, wilcoxon
from scipy.stats import t as student_t
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.mixture import GaussianMixture
from statsmodels.tsa.stattools import adfuller, kpss


def safe_float(val: Any, default: float | None = None) -> float | None:
    """Converts `val` to a finite Python float, returning `default` for None/bool/NaN/Inf."""
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _clean_1d(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]


def _lag1_autocorr(arr: np.ndarray) -> float:
    n = int(arr.size)
    if n < 3 or float(np.std(arr)) <= 1e-12:
        return 0.0
    x0 = arr[:-1] - float(np.mean(arr[:-1]))
    x1 = arr[1:] - float(np.mean(arr[1:]))
    denom = float(np.sqrt(np.dot(x0, x0) * np.dot(x1, x1)))
    if denom <= 1e-15:
        return 0.0
    rho1 = float(np.dot(x0, x1) / denom)
    return float(max(-0.999999, min(0.999999, rho1)))


def _adaptive_block_len(n: int, rho1: float, block_len: int | None) -> int:
    if block_len is not None:
        return max(1, min(max(1, n), int(block_len)))
    if n < 8:
        return max(1, n // 2)
    cube_len = int(round((n ** (1.0 / 3.0)) * 1.5))
    rho_len = int(round(1.0 / max(0.02, 1.0 - max(0.0, rho1))))
    upper = max(4, min(64, n // 4))
    return max(4, min(upper, max(cube_len, rho_len)))


def effective_sample_size(x: Any) -> dict[str, Any]:
    """Computes lag-1 autocorrelation and conservative AR(1) effective sample size."""
    arr = _clean_1d(x)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "rho1": 0.0, "n_eff": 0.0, "inflation_factor": 1.0}
    if n < 2 or float(np.std(arr)) <= 1e-12:
        return {"n": n, "rho1": 0.0, "n_eff": float(n), "inflation_factor": 1.0}
    rho1 = _lag1_autocorr(arr)
    r_pos = max(0.0, rho1)
    n_eff = float(n) * (1.0 - r_pos) / (1.0 + r_pos)
    n_eff = max(1.0, min(float(n), n_eff))
    inflation = float(n) / max(1.0, n_eff)
    return {
        "n": n,
        "rho1": round(rho1, 6),
        "n_eff": round(n_eff, 4),
        "inflation_factor": round(inflation, 4),
    }


def _block_resample_matrix(
    arr: np.ndarray,
    *,
    b_len: int,
    n_boot: int,
    rng: np.random.Generator,
    circular: bool = True,
) -> np.ndarray:
    n = int(arr.size)
    k_blocks = int(math.ceil(n / b_len))
    if circular:
        starts = rng.integers(0, n, size=(n_boot, k_blocks))
        offsets = np.arange(b_len)[None, None, :]
        idx = ((starts[:, :, None] + offsets) % n).reshape(n_boot, k_blocks * b_len)[:, :n]
    else:
        max_start = max(1, n - b_len + 1)
        starts = rng.integers(0, max_start, size=(n_boot, k_blocks))
        offsets = np.arange(b_len)[None, None, :]
        idx = (starts[:, :, None] + offsets).reshape(n_boot, k_blocks * b_len)[:, :n]
    return arr[idx]


def moving_block_bootstrap_ci(
    x: Any,
    stat_fn: Callable[..., Any] = np.mean,
    *,
    block_len: int | None = None,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Vectorized circular moving-block bootstrap confidence interval."""
    arr = _clean_1d(x)
    n = int(arr.size)
    if n == 0:
        return {
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "std_err": None,
            "block_len": 0,
            "n": 0,
        }
    est = safe_float(stat_fn(arr))
    if n < 4 or float(np.std(arr)) <= 1e-12:
        return {
            "estimate": est,
            "ci_low": est,
            "ci_high": est,
            "std_err": 0.0,
            "block_len": max(1, n),
            "n": n,
        }
    rho1 = _lag1_autocorr(arr)
    b_len = _adaptive_block_len(n, rho1, block_len)
    rng = np.random.default_rng(seed)
    samples = _block_resample_matrix(arr, b_len=b_len, n_boot=max(10, int(n_boot)), rng=rng, circular=True)

    if stat_fn is np.mean:
        boot_stats = np.mean(samples, axis=1)
    elif stat_fn is np.median:
        boot_stats = np.median(samples, axis=1)
    else:
        try:
            boot_stats = np.asarray(stat_fn(samples, axis=1), dtype=np.float64)
            if boot_stats.shape != (samples.shape[0],):
                raise TypeError("unexpected shape")
        except TypeError:
            boot_stats = np.asarray([float(stat_fn(row)) for row in samples], dtype=np.float64)

    boot_stats = boot_stats[np.isfinite(boot_stats)]
    if boot_stats.size == 0:
        return {
            "estimate": est,
            "ci_low": est,
            "ci_high": est,
            "std_err": 0.0,
            "block_len": b_len,
            "n": n,
        }
    ci_low = safe_float(np.quantile(boot_stats, alpha / 2.0))
    ci_high = safe_float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    std_err = safe_float(np.std(boot_stats, ddof=1) if boot_stats.size > 1 else 0.0, 0.0)
    return {
        "estimate": est,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std_err": std_err,
        "block_len": b_len,
        "n": n,
    }


def block_bootstrap_theil_sen(
    x: Any,
    t: Any = None,
    *,
    block_len: int | None = None,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Consistent OLS trend estimator with autocorrelation-aware moving-block bootstrap & HAC calibration."""
    x_raw = np.asarray(x, dtype=np.float64).ravel()
    if t is None:
        mask = np.isfinite(x_raw)
        x_arr = x_raw[mask]
        t_arr = np.arange(x_arr.size, dtype=np.float64)
    else:
        t_raw = np.asarray(t, dtype=np.float64).ravel()
        m = min(x_raw.size, t_raw.size)
        x_raw, t_raw = x_raw[:m], t_raw[:m]
        mask = np.isfinite(x_raw) & np.isfinite(t_raw)
        x_arr = x_raw[mask]
        t_arr = t_raw[mask]
        if t_arr.size > 1:
            order = np.argsort(t_arr, kind="mergesort")
            t_arr = t_arr[order]
            x_arr = x_arr[order]

    n = int(x_arr.size)
    ess = effective_sample_size(x_arr)
    if n < 6 or float(np.std(x_arr)) <= 1e-12 or float(np.std(t_arr)) <= 1e-12:
        med = safe_float(np.median(x_arr) if n > 0 else 0.0, 0.0)
        return {
            "estimator": "ols_block_bootstrap_hac",
            "slope": 0.0,
            "intercept": med,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant": False,
            "block_len": max(1, n),
            "n": n,
            "n_eff": ess["n_eff"],
        }

    rng = np.random.default_rng(seed)
    t_mean = float(np.mean(t_arr))
    x_mean = float(np.mean(x_arr))
    t_c = t_arr - t_mean
    x_c = x_arr - x_mean
    denom = float(np.dot(t_c, t_c))
    obs_slope = float(np.dot(t_c, x_c) / max(1e-18, denom))
    obs_intercept = float(x_mean - obs_slope * t_mean)

    residuals = x_arr - (obs_intercept + obs_slope * t_arr)
    rho_r = _lag1_autocorr(residuals)
    r_pos = max(0.0, rho_r)
    n_eff_r = max(3.0, float(n) * (1.0 - r_pos) / (1.0 + r_pos))
    b_len = _adaptive_block_len(n, rho_r, block_len)

    n_b = max(20, int(n_boot))
    r_boot = _block_resample_matrix(residuals, b_len=b_len, n_boot=n_b, rng=rng, circular=False)
    r_boot_c = r_boot - np.mean(r_boot, axis=1, keepdims=True)
    delta_slopes = (r_boot_c @ t_c) / max(1e-18, denom)

    # Andrews/Bartlett HAC variance floor prevents block-truncation undercoverage under strong AR(1)
    rc = residuals - float(np.mean(residuals))
    lag_l = min(n // 3, max(b_len, int(round(2.5 / max(0.02, 1.0 - r_pos)))))
    lrv = float(np.dot(rc, rc)) / n
    for k in range(1, lag_l + 1):
        w = 1.0 - k / (lag_l + 1.0)
        lrv += 2.0 * w * float(np.dot(rc[:-k], rc[k:])) / n
    ar1_lrv = float(np.var(rc)) * (1.0 + r_pos) / max(0.02, 1.0 - r_pos)
    dof = max(1.0, n_eff_r - 2.0)
    eff_lrv = max(lrv, ar1_lrv) * (n_eff_r / dof)
    se_hac = float(np.sqrt(max(1e-24, eff_lrv / max(1e-18, denom))))
    t_crit_ratio = float(student_t.ppf(1.0 - alpha / 2.0, df=max(2.0, dof))) / 1.959963984540054
    se_boot = float(np.std(delta_slopes, ddof=1)) if delta_slopes.size > 1 else 0.0
    scale = max(1.0, (se_hac * t_crit_ratio) / max(1e-18, se_boot)) if se_boot > 0.0 else 1.0

    scaled_deltas = delta_slopes * scale
    ci_slopes = obs_slope + scaled_deltas
    ci_low = float(np.quantile(ci_slopes, alpha / 2.0))
    ci_high = float(np.quantile(ci_slopes, 1.0 - alpha / 2.0))
    centered_null = scaled_deltas - float(np.mean(scaled_deltas))
    p_value = float((1.0 + np.sum(np.abs(centered_null) >= abs(obs_slope))) / (n_b + 1.0))
    significant = bool(p_value < alpha and not (ci_low <= 0.0 <= ci_high))

    return {
        "estimator": "ols_block_bootstrap_hac",
        "slope": safe_float(obs_slope, 0.0),
        "intercept": safe_float(obs_intercept, 0.0),
        "ci_low": safe_float(ci_low, 0.0),
        "ci_high": safe_float(ci_high, 0.0),
        "p_value": safe_float(p_value, 1.0),
        "significant": significant,
        "block_len": b_len,
        "n": n,
        "n_eff": ess["n_eff"],
    }


def paired_bootstrap_mean(
    deltas: Any,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap over pre-post difference vector preserving unit pairing."""
    clean = _clean_1d(deltas)
    n = int(clean.size)
    if n == 0:
        return {
            "n": 0,
            "paired": True,
            "mean_delta": None,
            "median_delta": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": 1.0,
            "significant": False,
        }
    obs_mean = float(np.mean(clean))
    obs_med = float(np.median(clean))
    if n == 1:
        return {
            "n": 1,
            "paired": True,
            "mean_delta": safe_float(obs_mean, 0.0),
            "median_delta": safe_float(obs_med, 0.0),
            "ci_low": safe_float(obs_mean, 0.0),
            "ci_high": safe_float(obs_mean, 0.0),
            "p_value": 1.0,
            "significant": False,
        }

    rng = np.random.default_rng(seed)
    n_b = max(50, int(n_boot))
    idx = rng.integers(0, n, size=(n_b, n))
    boot_means = np.mean(clean[idx], axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    centered = boot_means - float(np.mean(boot_means))
    p_val = float((1.0 + np.sum(np.abs(centered) >= abs(obs_mean))) / (n_b + 1.0))
    sig = bool(p_val < alpha and not (ci_low <= 0.0 <= ci_high))
    return {
        "n": n,
        "paired": True,
        "mean_delta": safe_float(obs_mean, 0.0),
        "median_delta": safe_float(obs_med, 0.0),
        "ci_low": safe_float(ci_low, 0.0),
        "ci_high": safe_float(ci_high, 0.0),
        "p_value": safe_float(p_val, 1.0),
        "significant": sig,
    }


def cliffs_delta(a: Any, b: Any) -> float:
    """Exact O((n+m) log m) Cliff's delta P(a > b) - P(a < b) in [-1, 1]."""
    aa = _clean_1d(a)
    bb = _clean_1d(b)
    if aa.size == 0 or bb.size == 0:
        return 0.0
    b_sorted = np.sort(bb)
    lt = np.searchsorted(b_sorted, aa, side="left")
    gt = b_sorted.size - np.searchsorted(b_sorted, aa, side="right")
    delta = float(np.sum(lt) - np.sum(gt)) / float(aa.size * bb.size)
    return max(-1.0, min(1.0, delta))


def wasserstein1(a: Any, b: Any) -> float:
    """1-Wasserstein earth-mover distance between two 1D finite arrays."""
    aa = _clean_1d(a)
    bb = _clean_1d(b)
    if aa.size == 0 or bb.size == 0:
        return 0.0
    val = float(wasserstein_distance(aa, bb))
    return val if math.isfinite(val) else 0.0


def psi_detailed(a: Any, b: Any, bins: int = 10) -> dict[str, Any]:
    """Population Stability Index with guaranteed probability renormalization & empty-bin flag."""
    aa = _clean_1d(a)
    bb = _clean_1d(b)
    if aa.size < 2 or bb.size < 2 or float(np.std(aa)) <= 1e-12:
        return {"psi": 0.0, "empty_bin_clipped": False, "n_bins": 0}
    n_bins = max(2, int(bins))
    edges = np.quantile(aa, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if edges.size < 2:
        return {"psi": 0.0, "empty_bin_clipped": False, "n_bins": 0}
    edges[0] = -np.inf
    edges[-1] = np.inf
    c_a, _ = np.histogram(aa, bins=edges)
    c_b, _ = np.histogram(bb, bins=edges)
    clipped = bool(np.any(c_a == 0) or np.any(c_b == 0))
    eps = 1e-6
    p_a = np.maximum(eps, c_a.astype(np.float64) / float(aa.size))
    p_b = np.maximum(eps, c_b.astype(np.float64) / float(bb.size))
    p_a /= float(np.sum(p_a))
    p_b /= float(np.sum(p_b))
    val = float(np.sum((p_b - p_a) * np.log(p_b / p_a)))
    return {
        "psi": max(0.0, val) if math.isfinite(val) else 0.0,
        "empty_bin_clipped": clipped,
        "n_bins": int(edges.size - 1),
    }


def psi(a: Any, b: Any, bins: int = 10) -> float:
    """Population Stability Index (quantile-binned on `a`) comparing `b` vs reference `a`."""
    return float(psi_detailed(a, b, bins=bins)["psi"])


def bh_fdr(pvals: Any, alpha: float = 0.05) -> dict[str, Any]:
    """Benjamini-Hochberg step-up False Discovery Rate adjustment."""
    raw = list(pvals)
    m = len(raw)
    if m == 0:
        return {"p_values": [], "q_values": [], "rejected": [], "n_rejected": 0, "alpha": float(alpha)}
    clean_p = np.asarray(
        [min(1.0, max(0.0, safe_float(v, 1.0) or 1.0)) for v in raw],
        dtype=np.float64,
    )
    order = np.argsort(clean_p, kind="mergesort")
    ranked = clean_p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = ranked * (float(m) / ranks)
    # Enforce monotonicity from largest to smallest rank
    monotone_q = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])
    q_values = np.empty(m, dtype=np.float64)
    q_values[order] = monotone_q
    rejected = [bool(q <= alpha) for q in q_values]
    return {
        "p_values": [round(float(p), 6) for p in clean_p],
        "q_values": [round(float(q), 6) for q in q_values],
        "rejected": rejected,
        "n_rejected": sum(rejected),
        "alpha": float(alpha),
    }


def block_bootstrap_diff(
    pre: Any,
    post: Any,
    *,
    block_len: int | None = None,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Moving-block bootstrap difference test (`post - pre`) with Cliff's delta & rank fallbacks."""
    a_pre = _clean_1d(pre)
    a_post = _clean_1d(post)
    n_pre, n_post = int(a_pre.size), int(a_post.size)
    if n_pre == 0 or n_post == 0:
        return {
            "delta_mean": None,
            "delta_median": None,
            "ci_low": None,
            "ci_high": None,
            "cliffs_delta": 0.0,
            "p_value": 1.0,
            "mannwhitney_p": None,
            "wilcoxon_p": None,
            "significant": False,
            "n_pre": n_pre,
            "n_post": n_post,
            "block_len_pre": 0,
            "block_len_post": 0,
        }

    delta_mean = float(np.mean(a_post) - np.mean(a_pre))
    delta_median = float(np.median(a_post) - np.median(a_pre))
    cd = cliffs_delta(a_post, a_pre)

    try:
        mw_p = safe_float(mannwhitneyu(a_post, a_pre, alternative="two-sided").pvalue, 1.0)
    except ValueError:
        mw_p = 1.0

    wil_p: float | None = None
    if n_pre == n_post and n_pre >= 6:
        try:
            wil_p = safe_float(wilcoxon(a_post, a_pre, zero_method="wilcox").pvalue)
        except ValueError:
            wil_p = 1.0

    b_pre = _adaptive_block_len(n_pre, _lag1_autocorr(a_pre), block_len)
    b_post = _adaptive_block_len(n_post, _lag1_autocorr(a_post), block_len)

    if n_pre < 4 or n_post < 4 or (float(np.std(a_pre)) <= 1e-12 and float(np.std(a_post)) <= 1e-12):
        sig = bool(mw_p is not None and mw_p < alpha and abs(delta_mean) > 1e-12)
        return {
            "delta_mean": safe_float(delta_mean, 0.0),
            "delta_median": safe_float(delta_median, 0.0),
            "ci_low": safe_float(delta_mean, 0.0),
            "ci_high": safe_float(delta_mean, 0.0),
            "cliffs_delta": round(cd, 6),
            "p_value": mw_p if mw_p is not None else 1.0,
            "mannwhitney_p": mw_p,
            "wilcoxon_p": wil_p,
            "significant": sig,
            "n_pre": n_pre,
            "n_post": n_post,
            "block_len_pre": b_pre,
            "block_len_post": b_post,
        }

    n_b = max(20, int(n_boot))
    rng = np.random.default_rng(seed)
    pre_boot = _block_resample_matrix(a_pre, b_len=b_pre, n_boot=n_b, rng=rng, circular=True)
    post_boot = _block_resample_matrix(a_post, b_len=b_post, n_boot=n_b, rng=rng, circular=True)
    boot_diffs = np.mean(post_boot, axis=1) - np.mean(pre_boot, axis=1)

    ci_low = float(np.quantile(boot_diffs, alpha / 2.0))
    ci_high = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    centered = boot_diffs - float(np.mean(boot_diffs))
    p_value = float((1.0 + np.sum(np.abs(centered) >= abs(delta_mean))) / (n_b + 1.0))
    significant = bool(p_value < alpha and not (ci_low <= 0.0 <= ci_high))

    return {
        "delta_mean": safe_float(delta_mean, 0.0),
        "delta_median": safe_float(delta_median, 0.0),
        "ci_low": safe_float(ci_low, 0.0),
        "ci_high": safe_float(ci_high, 0.0),
        "cliffs_delta": round(cd, 6),
        "p_value": safe_float(p_value, 1.0),
        "mannwhitney_p": mw_p,
        "wilcoxon_p": wil_p,
        "significant": significant,
        "n_pre": n_pre,
        "n_post": n_post,
        "block_len_pre": b_pre,
        "block_len_post": b_post,
    }


def dynamic_time_window_series(
    df: pl.DataFrame,
    col: str,
    *,
    ts_col: str = "epoch_s",
    every: str = "60s",
    agg: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregates irregular telemetry into regular time buckets via Polars `group_by_dynamic`."""
    if df.height == 0 or col not in df.columns or ts_col not in df.columns:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    allowed_aggs = {"mean", "median", "max", "min", "sum", "first", "last"}
    agg_name = agg if agg in allowed_aggs else "mean"

    clean = (
        df.select([
            pl.col(ts_col).cast(pl.Float64).alias("_ts"),
            pl.col(col).cast(pl.Float64).alias("_val"),
        ])
        .filter(
            pl.col("_ts").is_finite()
            & pl.col("_val").is_finite()
            & (pl.col("_ts") >= 0.0)
            & (pl.col("_ts") < 1e11)
        )
        .with_columns(
            pl.from_epoch((pl.col("_ts") * 1_000_000.0).cast(pl.Int64), time_unit="us").alias("_dt")
        )
        .sort("_dt")
    )
    if clean.height == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    def _run_bucket(interval: str) -> pl.DataFrame:
        val_expr = getattr(pl.col("_val"), agg_name)().alias("_agg_val")
        return clean.group_by_dynamic("_dt", every=interval).agg([
            pl.col("_ts").mean().alias("_agg_ts"),
            val_expr,
        ])

    out = _run_bucket(every)
    if out.height < 12 and clean.height >= 12:
        for finer in ("15s", "5s", "1s", "100ms", "10ms", "1ms"):
            cand = _run_bucket(finer)
            if cand.height > out.height:
                out = cand
            if out.height >= 12:
                break

    return (
        out["_agg_ts"].to_numpy().astype(np.float64, copy=False),
        out["_agg_val"].to_numpy().astype(np.float64, copy=False),
    )


def adf_kpss_verdict(x: np.ndarray, *, max_n: int = 800) -> dict[str, Any]:
    """Runs ADF + KPSS stationarity tests on contiguous tail (no `[::step]` subsampling)."""
    arr = _clean_1d(x)
    n = int(arr.size)
    if n < 20:
        return {
            "verdict": "insufficient_data",
            "status": "insufficient_data",
            "adf_p": None,
            "kpss_p": None,
            "n_used": n,
        }
    if float(np.std(arr)) <= 1e-12:
        return {
            "verdict": "constant",
            "status": "constant",
            "adf_p": None,
            "kpss_p": None,
            "n_used": n,
        }
    sub = arr[-int(max_n):] if n > max_n else arr
    adf_p: float | None = None
    kpss_p: float | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            adf_p = safe_float(adfuller(sub, autolag="AIC")[1])
        except Exception:
            adf_p = None
        try:
            kpss_p = safe_float(kpss(sub, regression="c", nlags="auto")[1])
        except Exception:
            kpss_p = None

    adf_stat = adf_p is not None and adf_p < 0.05
    kpss_stat = kpss_p is not None and kpss_p >= 0.05
    if adf_p is None and kpss_p is None:
        verdict = "error"
    elif adf_stat and kpss_stat:
        verdict = "stationary"
    elif (not adf_stat) and (not kpss_stat):
        verdict = "non_stationary"
    elif adf_stat and (not kpss_stat):
        verdict = "difference_stationary"
    else:
        verdict = "inconclusive"

    return {
        "verdict": verdict,
        "status": verdict,
        "adf_p": adf_p,
        "kpss_p": kpss_p,
        "n_used": int(sub.size),
    }


def lomb_scargle_periodogram(t: np.ndarray, x: np.ndarray, *, n_freqs: int = 256) -> dict[str, Any]:
    """Lomb-Scargle periodogram for irregularly sampled telemetry time series."""
    t_raw = np.asarray(t, dtype=np.float64).ravel()
    x_raw = np.asarray(x, dtype=np.float64).ravel()
    m = min(t_raw.size, x_raw.size)
    mask = np.isfinite(t_raw[:m]) & np.isfinite(x_raw[:m])
    t_arr = t_raw[:m][mask]
    x_arr = x_raw[:m][mask]
    n = int(t_arr.size)
    if n < 16 or float(np.std(x_arr)) <= 1e-12:
        return {"peak_period_s": None, "peak_power": 0.0, "n_used": n}

    order = np.argsort(t_arr, kind="mergesort")
    t_arr = t_arr[order]
    x_arr = x_arr[order]
    if n > 4096:
        t_arr = t_arr[-4096:]
        x_arr = x_arr[-4096:]
        n = 4096

    tc = t_arr - float(t_arr[0])
    span = float(tc[-1])
    if span <= 1e-6:
        return {"peak_period_s": None, "peak_power": 0.0, "n_used": n}

    diffs = np.diff(tc)
    pos_diffs = diffs[diffs > 1e-6]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(1, n - 1)
    f_min = 1.0 / span
    f_max = min(0.5 / max(dt_med, 1e-3), f_min * 128.0)
    if f_max <= f_min * 1.01:
        f_max = f_min * 32.0

    ang_freqs = 2.0 * np.pi * np.linspace(f_min, f_max, max(16, int(n_freqs)))
    xc = x_arr - float(np.mean(x_arr))
    pwr = lombscargle(tc, xc, ang_freqs, precenter=True, normalize=True)
    pwr = np.where(np.isfinite(pwr), pwr, 0.0)
    best = int(np.argmax(pwr))
    peak_freq = float(ang_freqs[best] / (2.0 * np.pi))
    peak_period = 1.0 / peak_freq if peak_freq > 1e-15 else None
    return {
        "peak_period_s": safe_float(peak_period),
        "peak_power": safe_float(pwr[best], 0.0),
        "n_used": n,
    }


def stratified_regime_sample(
    df: pl.DataFrame,
    regime_col: str = "regime_id",
    max_n: int = 1200,
    seed: int = 0,
) -> tuple[pl.DataFrame, int, int]:
    """Proportional stratified deterministic sample across regimes preserving temporal order."""
    n_total = df.height
    if n_total == 0 or max_n <= 0:
        return df.head(0), 0, n_total
    if n_total <= max_n:
        return df, n_total, n_total

    rng = np.random.default_rng(seed)
    if regime_col not in df.columns:
        idx = np.sort(rng.choice(n_total, size=max_n, replace=False))
        sampled = df[idx.tolist()]
        return sampled, sampled.height, n_total

    indexed = df.select([
        pl.arange(0, n_total, eager=False).alias("_row_idx"),
        pl.col(regime_col).alias("_reg"),
    ])
    groups = indexed.partition_by("_reg", as_dict=False, maintain_order=True)
    counts = [g.height for g in groups]
    raw_alloc = [max(1, int(round(max_n * c / n_total))) for c in counts]
    # Trim or expand to stay <= max_n while respecting group capacity
    alloc = [min(a, c) for a, c in zip(raw_alloc, counts, strict=True)]
    while sum(alloc) > max_n:
        largest = int(np.argmax(alloc))
        if alloc[largest] <= 1:
            break
        alloc[largest] -= 1

    chosen: list[np.ndarray] = []
    for grp, k_take in zip(groups, alloc, strict=True):
        if k_take <= 0:
            continue
        r_idx = grp["_row_idx"].to_numpy()
        if k_take >= r_idx.size:
            chosen.append(r_idx)
        else:
            chosen.append(rng.choice(r_idx, size=k_take, replace=False))

    if not chosen:
        return df.head(0), 0, n_total
    all_idx = np.sort(np.concatenate(chosen))[:max_n]
    sampled = df[all_idx.tolist()]
    return sampled, sampled.height, n_total


def distance_correlation(x: Any, y: Any) -> float:
    """Szekely-Rizzo empirical distance correlation in [0, 1] (capped at 800 pts for O(N^2))."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    m = min(xa.size, ya.size)
    mask = np.isfinite(xa[:m]) & np.isfinite(ya[:m])
    xv, yv = xa[:m][mask], ya[:m][mask]
    n = int(xv.size)
    if n < 5 or float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return 0.0
    if n > 800:
        idx = np.random.default_rng(42).choice(n, size=800, replace=False)
        xv, yv = xv[idx], yv[idx]
    a = np.abs(xv[:, None] - xv[None, :])
    b = np.abs(yv[:, None] - yv[None, :])
    a_c = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    b_c = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float(np.mean(a_c * b_c))
    dcov2_xx = float(np.mean(a_c * a_c))
    dcov2_yy = float(np.mean(b_c * b_c))
    denom = float(np.sqrt(max(0.0, dcov2_xx) * max(0.0, dcov2_yy)))
    if denom <= 1e-15:
        return 0.0
    val = float(math.sqrt(max(0.0, dcov2_xy) / denom))
    return min(1.0, max(0.0, val)) if math.isfinite(val) else 0.0


def _standardize_or_copula(arr: np.ndarray, rng: np.random.Generator, *, jitter_scale: float = 1e-9) -> np.ndarray:
    """Normalizes 1D continuous arrays or uses tie-breaking rank-copula transform when exact ties > 5%."""
    n = int(arr.size)
    tie_frac = 1.0 - (float(np.unique(arr).size) / float(max(1, n)))
    if tie_frac > 0.05:
        perm = rng.permutation(n)
        order = np.argsort(arr[perm], kind="mergesort")
        orig_idx = perm[order]
        ranks = np.empty(n, dtype=np.float64)
        ranks[orig_idx] = np.sort(rng.uniform(1e-6, 1.0 - 1e-6, n))
        return np.asarray(ndtri(ranks), dtype=np.float64)
    sd = float(np.std(arr))
    normed = (arr - float(np.mean(arr))) / sd if sd > 1e-12 else np.zeros_like(arr)
    return normed + rng.normal(0.0, jitter_scale, n)


def ksg_mutual_information(x: Any, y: Any, k: int = 5) -> float:
    """Kraskov-Stogbauer-Grassberger KSG-1 mutual information estimator in nats (>= 0.0)."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    m = min(xa.size, ya.size)
    mask = np.isfinite(xa[:m]) & np.isfinite(ya[:m])
    xv, yv = xa[:m][mask], ya[:m][mask]
    n = int(xv.size)
    if n <= k + 5 or float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return 0.0
    rng = np.random.default_rng(42)
    xz = _standardize_or_copula(xv, rng, jitter_scale=1e-9)
    yz = _standardize_or_copula(yv, rng, jitter_scale=1e-9)
    pts = np.column_stack((xz, yz))
    dists, _ = cKDTree(pts).query(pts, k=k + 1, p=np.inf)
    eps = np.maximum(1e-12, dists[:, -1] - 1e-15)
    nx = cKDTree(xz[:, None]).query_ball_point(xz[:, None], r=eps, p=np.inf, return_length=True) - 1
    ny = cKDTree(yz[:, None]).query_ball_point(yz[:, None], r=eps, p=np.inf, return_length=True) - 1
    mi = float(digamma(k) + digamma(n) - np.mean(digamma(np.maximum(1, nx + 1)) + digamma(np.maximum(1, ny + 1))))
    return max(0.0, mi) if math.isfinite(mi) else 0.0


def ledoit_wolf_partial_corr(X: np.ndarray, col_names: list[str]) -> dict[str, Any]:
    """Ledoit-Wolf shrinkage precision matrix and pairwise partial correlations."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(col_names):
        return {
            "columns": list(col_names),
            "active_columns": [],
            "partial_corr": [],
            "top_pairs": [],
            "shrinkage": None,
        }
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if arr.shape[0] < 5:
        return {
            "columns": list(col_names),
            "active_columns": [],
            "partial_corr": [],
            "top_pairs": [],
            "shrinkage": None,
        }
    stds = np.std(arr, axis=0)
    active_idx = [i for i, s in enumerate(stds) if float(s) > 1e-12]
    active_cols = [col_names[i] for i in active_idx]
    p = len(active_idx)
    if p < 2 or arr.shape[0] < max(10, p + 2):
        return {
            "columns": list(col_names),
            "active_columns": active_cols,
            "partial_corr": [],
            "top_pairs": [],
            "shrinkage": None,
        }
    sub = arr[:, active_idx]
    xz = (sub - np.mean(sub, axis=0)) / np.std(sub, axis=0)
    lw = LedoitWolf(assume_centered=True).fit(xz)
    prec = lw.precision_
    diag = np.sqrt(np.maximum(1e-15, np.diag(prec)))
    pcorr = -prec / np.outer(diag, diag)
    np.fill_diagonal(pcorr, 1.0)
    pcorr = np.clip(np.where(np.isfinite(pcorr), pcorr, 0.0), -1.0, 1.0)

    pairs: list[dict[str, Any]] = []
    for i in range(p):
        for j in range(i + 1, p):
            pairs.append({
                "col_a": active_cols[i],
                "col_b": active_cols[j],
                "partial_corr": round(float(pcorr[i, j]), 6),
            })
    pairs.sort(key=lambda r: abs(r["partial_corr"]), reverse=True)
    return {
        "columns": list(col_names),
        "active_columns": active_cols,
        "partial_corr": [[round(float(v), 6) for v in row] for row in pcorr],
        "top_pairs": pairs[:20],
        "shrinkage": safe_float(lw.shrinkage_),
    }


def compute_vif(X: np.ndarray, col_names: list[str]) -> dict[str, float]:
    """Vectorized Variance Inflation Factor via correlation matrix pseudoinverse diagonal."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(col_names):
        return {}
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    out: dict[str, float] = {c: 1.0 for c in col_names}
    if arr.shape[0] < 5:
        return out
    stds = np.std(arr, axis=0)
    active_idx = [i for i, s in enumerate(stds) if float(s) > 1e-12]
    if len(active_idx) < 2 or arr.shape[0] <= len(active_idx):
        return out
    sub = arr[:, active_idx]
    xz = (sub - np.mean(sub, axis=0)) / np.std(sub, axis=0)
    corr = np.corrcoef(xz, rowvar=False)
    inv_corr = np.linalg.pinv(corr, rcond=1e-9)
    diag = np.diag(inv_corr)
    for k, orig_i in enumerate(active_idx):
        val = safe_float(diag[k], 1.0) or 1.0
        out[col_names[orig_i]] = round(min(1e6, max(1.0, val)), 4)
    return out


def _plateau_safe_covariance(
    fit_x: np.ndarray,
    *,
    support_fraction: float | None = None,
    population_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Covariance estimator hardened against plateau (constant-run) data.

    Adjacent duplicate rows are collapsed before the fit: a plateau run is one
    observation, not hundreds, and feeding the repeats to MinCovDet made its
    subset search degenerate ("Determinant has increased" + absurd Mahalanobis
    D^2). MinCovDet is accepted only when its covariance is finite, well
    conditioned (cond < 1e4) and non-singular (|det| > 1e-12); otherwise the
    estimate falls back to LedoitWolf on the same de-duplicated matrix.
    `population_ref` (per-column variance of the full sample) keeps the smallest
    eigenvalue above 2% of the mean population variance, so a plateau-only core
    cannot turn one 8-sigma spike into a D^2 of 1e5+ (sane-D2 guard).
    Nothing is silenced here: the wall is built from data, not from filters.
    """
    mat = np.asarray(fit_x, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("plateau-safe covariance needs a non-empty 2-D matrix")
    if mat.shape[0] > 1:
        keep = np.ones(mat.shape[0], dtype=bool)
        keep[1:] = np.any(mat[1:] != mat[:-1], axis=1)
        mat = mat[keep]
    p = int(mat.shape[1])
    if mat.shape[0] < 2:
        mat = np.vstack((mat, mat))
    model = None
    if mat.shape[0] >= max(20, 2 * p + 2):
        try:
            cand = MinCovDet(support_fraction=support_fraction, random_state=0).fit(mat)
            cov = np.asarray(cand.covariance_, dtype=np.float64)
            loc = np.asarray(cand.location_, dtype=np.float64)
            if np.all(np.isfinite(cov)) and np.all(np.isfinite(loc)):
                sym = 0.5 * (cov + cov.T)
                ev = np.linalg.eigvalsh(sym)
                lo, hi = abs(float(ev[0])), abs(float(ev[-1]))
                cond = hi / lo if lo > 0.0 else float("inf")
                det = float(np.linalg.det(sym))
                if np.isfinite(cond) and cond < 1e4 and np.isfinite(det) and abs(det) > 1e-12:
                    model = cand
        except Exception:
            model = None
    if model is None:
        model = LedoitWolf().fit(mat)
    cov = np.asarray(model.covariance_, dtype=np.float64)
    loc = np.asarray(model.location_, dtype=np.float64)
    if population_ref is not None:
        ref = np.asarray(population_ref, dtype=np.float64).ravel()
        if ref.size == cov.shape[0] and np.all(np.isfinite(ref)):
            mu = float(np.mean(np.abs(ref)))
            lam_min = 0.02 * mu
            sym = 0.5 * (cov + cov.T)
            lo = float(np.linalg.eigvalsh(sym)[0])
            if np.isfinite(lam_min) and lam_min > 0.0 and lo < lam_min:
                cov = sym + (lam_min - lo) * np.eye(cov.shape[0])
    return cov, loc


def mcd_mahalanobis(X: np.ndarray, *, support_fraction: float | None = None) -> dict[str, Any]:
    """Minimum Covariance Determinant robust Mahalanobis outlier detection."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        return {
            "n": 0,
            "p": 0,
            "outlier_count": 0,
            "outlier_frac": 0.0,
            "chi2_threshold": None,
            "max_mahalanobis2": None,
            "p95_mahalanobis2": None,
        }
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    n = int(arr.shape[0])
    if n == 0 or arr.shape[1] == 0:
        return {
            "n": n,
            "p": 0,
            "outlier_count": 0,
            "outlier_frac": 0.0,
            "chi2_threshold": None,
            "max_mahalanobis2": None,
            "p95_mahalanobis2": None,
        }
    stds = np.std(arr, axis=0)
    active = arr[:, stds > 1e-12]
    p = int(active.shape[1])
    if p < 1 or n < max(20, 2 * p + 2):
        return {
            "n": n,
            "p": p,
            "outlier_count": 0,
            "outlier_frac": 0.0,
            "chi2_threshold": None,
            "max_mahalanobis2": None,
            "p95_mahalanobis2": None,
        }
    xz = (active - np.mean(active, axis=0)) / np.std(active, axis=0)
    fit_x = xz
    if n > 4000:
        idx = np.random.default_rng(0).choice(n, size=4000, replace=False)
        fit_x = xz[idx]

    cov, loc = _plateau_safe_covariance(
        fit_x, support_fraction=support_fraction, population_ref=np.var(xz, axis=0)
    )
    sym = 0.5 * (cov + cov.T)
    if float(np.linalg.eigvalsh(sym).min()) < 1e-8:
        sym = sym + 1e-6 * np.eye(sym.shape[0])
    diff = xz - loc
    d2 = np.einsum("ni,ij,nj->n", diff, np.linalg.pinv(sym, rtol=1e-5), diff)

    d2 = d2[np.isfinite(d2)]
    if d2.size == 0:
        return {
            "n": n,
            "p": p,
            "outlier_count": 0,
            "outlier_frac": 0.0,
            "chi2_threshold": None,
            "max_mahalanobis2": None,
            "p95_mahalanobis2": None,
        }
    thresh = float(chi2.ppf(0.975, df=p))
    outliers = d2 > thresh
    return {
        "n": n,
        "p": p,
        "outlier_count": int(np.sum(outliers)),
        "outlier_frac": safe_float(float(np.mean(outliers)), 0.0),
        "chi2_threshold": safe_float(thresh),
        "max_mahalanobis2": safe_float(float(np.max(d2))),
        "p95_mahalanobis2": safe_float(float(np.quantile(d2, 0.95))),
    }


def binseg_changepoints(
    series: Any,
    *,
    max_cps: int = 4,
    min_seg: int = 10,
    pen_scale: float = 2.5,
) -> list[int]:
    """Vectorized L2 Binary Segmentation changepoint detector using prefix sums."""
    arr = _clean_1d(series)
    n = int(arr.size)
    m_seg = max(2, int(min_seg))
    if n < 2 * m_seg or float(np.std(arr)) <= 1e-12 or max_cps <= 0:
        return []

    csum = np.concatenate(([0.0], np.cumsum(arr)))
    csum2 = np.concatenate(([0.0], np.cumsum(arr * arr)))

    def _seg_sse(a: int, b: int) -> float:
        s = float(csum[b] - csum[a])
        s2 = float(csum2[b] - csum2[a])
        return max(0.0, s2 - (s * s) / float(b - a))

    sigma2 = float(np.var(arr))
    pen = float(pen_scale) * sigma2 * math.log(max(2, n))
    segments: list[tuple[int, int]] = [(0, n)]
    cps: list[int] = []

    for _ in range(int(max_cps)):
        best_gain = -1.0
        best_split: int | None = None
        best_seg_idx = -1
        for seg_idx, (a, b) in enumerate(segments):
            if b - a < 2 * m_seg:
                continue
            k = np.arange(a + m_seg, b - m_seg + 1, dtype=np.int64)
            left_len = (k - a).astype(np.float64)
            right_len = (b - k).astype(np.float64)
            s_left = csum[k] - csum[a]
            s_right = csum[b] - csum[k]
            sse_left = (csum2[k] - csum2[a]) - (s_left * s_left) / left_len
            sse_right = (csum2[b] - csum2[k]) - (s_right * s_right) / right_len
            gains = _seg_sse(a, b) - (sse_left + sse_right)
            loc = int(np.argmax(gains))
            gain = float(gains[loc])
            if gain > best_gain:
                best_gain = gain
                best_split = int(k[loc])
                best_seg_idx = seg_idx

        if best_split is None or best_gain <= pen:
            break
        a, b = segments.pop(best_seg_idx)
        segments.append((a, best_split))
        segments.append((best_split, b))
        cps.append(best_split)

    return sorted(cps)


def gmm_bic_details(x: Any, seed: int = 0) -> dict[str, Any]:
    """Fits 1-component vs 2-component 1D GMM and returns JSON-safe sorted mode parameters & BIC delta."""
    arr = _clean_1d(x)
    n = int(arr.size)
    if n < 30 or float(np.std(arr)) <= 1e-12 or int(np.unique(arr).size) < 2:
        mu_fallback = safe_float(np.mean(arr)) if n > 0 else None
        return {
            "bimodal": False,
            "bic1": None,
            "bic2": None,
            "delta_bic": None,
            "mu1": mu_fallback,
            "mu2": mu_fallback,
            "sigma1": 0.0 if n > 0 else None,
            "sigma2": 0.0 if n > 0 else None,
            "w1": 1.0 if n > 0 else None,
            "w2": 0.0 if n > 0 else None,
        }

    if n > 1500:
        idx = np.random.default_rng(seed).choice(n, size=1500, replace=False)
        x2d = arr[idx].reshape(-1, 1)
    else:
        x2d = arr.reshape(-1, 1)

    g1 = GaussianMixture(n_components=1, random_state=seed, n_init=3, reg_covar=1e-6).fit(x2d)
    g2 = GaussianMixture(n_components=2, random_state=seed, n_init=3, reg_covar=1e-6).fit(x2d)
    bic1 = float(g1.bic(x2d))
    bic2 = float(g2.bic(x2d))
    delta_bic = bic1 - bic2

    means = g2.means_.ravel()
    order = np.argsort(means)
    covs = g2.covariances_.ravel()
    weights = g2.weights_.ravel()
    i1, i2 = int(order[0]), int(order[1])
    mu1, mu2 = float(means[i1]), float(means[i2])
    sigma1 = float(math.sqrt(max(0.0, float(covs[i1]))))
    sigma2 = float(math.sqrt(max(0.0, float(covs[i2]))))
    w1, w2 = float(weights[i1]), float(weights[i2])
    bimodal = bool(delta_bic > 6.0 and abs(mu2 - mu1) > 1e-6)
    return {
        "bimodal": bimodal,
        "bic1": safe_float(round(bic1, 4)),
        "bic2": safe_float(round(bic2, 4)),
        "delta_bic": safe_float(round(delta_bic, 4)),
        "mu1": safe_float(round(mu1, 6)),
        "mu2": safe_float(round(mu2, 6)),
        "sigma1": safe_float(round(sigma1, 6)),
        "sigma2": safe_float(round(sigma2, 6)),
        "w1": safe_float(round(w1, 4)),
        "w2": safe_float(round(w2, 4)),
    }


def gmm_bic_multimodality(
    x: Any,
    seed: int = 0,
    return_details: bool = False,
) -> bool | dict[str, Any]:
    """Returns True when GMM-2 beats GMM-1 by delta_BIC > 6.0 and |mu2 - mu1| > 1e-6 (n >= 30)."""
    details = gmm_bic_details(x, seed=seed)
    return details if return_details else bool(details["bimodal"])


# --- V365: ports of unique legacy capabilities (cognitive_data_science_discovery.py) ---


def two_group_nonparametric(a: Any, b: Any) -> dict[str, Any]:
    """Mann-Whitney U, two-sample KS, exact Cliff's delta and rank-biserial r for two groups."""
    arr_a = np.asarray(a, dtype=np.float64).ravel()
    arr_b = np.asarray(b, dtype=np.float64).ravel()
    arr_a = arr_a[np.isfinite(arr_a)]
    arr_b = arr_b[np.isfinite(arr_b)]
    if arr_a.size < 2 or arr_b.size < 2:
        return {"status": "insufficient_data", "n_a": int(arr_a.size), "n_b": int(arr_b.size)}
    u_stat, mw_p = mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    ks_stat, ks_p = ks_2samp(arr_a, arr_b, alternative="two-sided")
    return {
        "status": "ok",
        "n_a": int(arr_a.size),
        "n_b": int(arr_b.size),
        "mann_whitney_u": round(float(u_stat), 4),
        "mann_whitney_p": round(float(mw_p), 6),
        "ks_stat": round(float(ks_stat), 4),
        "ks_p": round(float(ks_p), 6),
        "cliffs_delta": round(cliffs_delta(arr_b, arr_a), 4),
        "rank_biserial": round(1.0 - (2.0 * float(u_stat)) / (arr_a.size * arr_b.size), 4),
    }


def hhi_concentration(mass: Any) -> float:
    """Herfindahl-Hirschman Index of a probability-like vector (normalized to 1/k..1.0)."""
    vec = np.asarray(mass, dtype=np.float64).ravel()
    vec = vec[np.isfinite(vec)]
    vec = np.clip(vec, 0.0, None)
    total = float(vec.sum())
    if total <= 0.0:
        return 1.0 / max(1, vec.size)
    p = vec / total
    return float(np.sum(p * p))


def channel_divergence_stats(p_act: Any, p_prior: Any) -> dict[str, Any]:
    """KL (nats) + Jensen-Shannon + HHI concentration for an activation distribution vs prior."""
    act = np.clip(np.asarray(p_act, dtype=np.float64).ravel(), 1e-12, None)
    prior = np.clip(np.asarray(p_prior, dtype=np.float64).ravel(), 1e-12, None)
    act = act / act.sum()
    prior = prior / prior.sum()
    hhi = hhi_concentration(act)
    return {
        "kl_divergence_nats": round(float(entropy(act, prior)), 6),
        "jensen_shannon_distance": round(float(jensenshannon(act, prior, base=2.0)), 6),
        "hhi_index": round(hhi, 4),
        "hhi_unit": "normalized_0_1",
        "n_active_channels": int(np.sum(act >= 0.05)),
        "max_channel_share": round(float(act.max()), 4),
        "channel_collapse_risk": bool(hhi > 0.5),
    }


def _discretize_labels(values: np.ndarray) -> np.ndarray:
    """Returns integer labels: unique values for low-cardinality input, quartile bins otherwise."""
    uniq, inv = np.unique(values, return_inverse=True)
    if uniq.size <= 16:
        return inv
    edges = np.unique(np.quantile(values, [0.25, 0.5, 0.75]))
    return np.digitize(values, edges) if edges.size else np.zeros(values.size, dtype=int)


def mi_quartile_binned(x: Any, y: Any) -> float:
    """Discrete mutual information (bits): x quartile-binned, y low-cardinality or quartile-binned."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    finite = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[finite], yv[finite]
    if xv.size < 8:
        return 0.0
    x_edges = np.unique(np.quantile(xv, [0.0, 0.25, 0.5, 0.75, 1.0]))
    if x_edges.size < 3:
        return 0.0
    x_bin = np.clip(np.digitize(xv, x_edges[1:-1]), 0, x_edges.size - 2)
    y_bin = _discretize_labels(yv)
    n_y = int(y_bin.max()) + 1
    if n_y < 2:
        return 0.0
    joint = np.bincount(x_bin * n_y + y_bin, minlength=(x_edges.size - 1) * n_y)
    joint = joint.reshape(x_edges.size - 1, n_y).astype(np.float64)
    joint = joint[joint.sum(axis=1) > 0]
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / (px * py)[nz])))
def simpsons_paradox_check(x: Any, y: Any, group: Any) -> dict[str, Any]:
    """Detects Simpson reversal: aggregate Pearson vs within-group residualized Pearson + BH-FDR."""
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    gv = np.asarray(group).ravel()
    finite = np.isfinite(xv) & np.isfinite(yv)
    xv, yv, gv = xv[finite], yv[finite], gv[finite]
    if xv.size < 10:
        return {"status": "insufficient_data", "n_total": int(xv.size)}
    raw_r = float(pearsonr(xv, yv)[0]) if (np.ptp(xv) > 0 and np.ptp(yv) > 0) else 0.0
    uniq = np.unique(gv)
    x_res = np.empty_like(xv)
    y_res = np.empty_like(yv)
    for g in uniq:
        m = gv == g
        x_res[m] = xv[m] - xv[m].mean()
        y_res[m] = yv[m] - yv[m].mean()
    partial_r = float(pearsonr(x_res, y_res)[0]) if (np.ptp(x_res) > 0 and np.ptp(y_res) > 0) else 0.0
    suppression = round((1.0 - abs(partial_r) / max(1e-9, abs(raw_r))) * 100.0, 2) if abs(raw_r) > 1e-6 else 0.0

    per_group: list[dict[str, Any]] = []
    pvals: list[float] = []
    for g in uniq:
        m = gv == g
        n_g = int(np.sum(m))
        if n_g >= 5 and np.ptp(xv[m]) > 0 and np.ptp(yv[m]) > 0:
            r_g, p_g = pearsonr(xv[m], yv[m])
        else:
            r_g, p_g = 0.0, 1.0
        per_group.append({"group": str(g), "n": n_g, "r": round(float(r_g), 4), "p": round(float(p_g), 6)})
        pvals.append(float(p_g))
    adjusted = bh_fdr(pvals)
    for row, q in zip(per_group, adjusted["q_values"], strict=True):
        row["q_bh"] = round(float(q), 6)
    dominant = max(per_group, key=lambda d: d["n"]) if per_group else None
    return {
        "status": "ok",
        "n_total": int(xv.size),
        "n_groups": int(uniq.size),
        "raw_pearson_r": round(raw_r, 4),
        "partial_r_controlling_group": round(partial_r, 4),
        "confounding_suppression_pct": suppression,
        "reversal_detected": bool(abs(raw_r) > 0.1 and partial_r * raw_r < 0),
        "dominant_group": dominant,
        "per_group": per_group,
    }


def _knn_entropy(X: np.ndarray, k: int = 5) -> float:
    """Kozachenko-Leonenko differential entropy in nats using Chebyshev max-norm (c_d = 1)."""
    n, d = X.shape
    if n <= k + 2:
        return 0.0
    dists, _ = cKDTree(X).query(X, k=k + 1, p=np.inf)
    r = np.maximum(1e-12, dists[:, -1])
    return float(digamma(n) - digamma(k) + d * np.mean(np.log(2.0 * r)))


def ksg_conditional_mi(x: np.ndarray, y: np.ndarray, z: np.ndarray, k: int = 5) -> float:
    """Frenzel-Pompe KSG conditional mutual information I(X; Y | Z) in nats."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xv, yv, zv = np.asarray(x[mask], float), np.asarray(y[mask], float), np.asarray(z[mask], float)
    n = xv.size
    if n <= k + 8 or np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return 0.0
    rng = np.random.default_rng(7)
    xs = _standardize_or_copula(xv, rng, jitter_scale=1e-9)
    ys = _standardize_or_copula(yv, rng, jitter_scale=1e-9)
    zs = _standardize_or_copula(zv, rng, jitter_scale=1e-9)
    joint = np.column_stack((xs, ys, zs))
    dists, _ = cKDTree(joint).query(joint, k=k + 1, p=np.inf)
    eps = np.maximum(1e-12, dists[:, -1] - 1e-15)
    nxz = cKDTree(np.column_stack((xs, zs))).query_ball_point(np.column_stack((xs, zs)), r=eps, p=np.inf, return_length=True) - 1
    nyz = cKDTree(np.column_stack((ys, zs))).query_ball_point(np.column_stack((ys, zs)), r=eps, p=np.inf, return_length=True) - 1
    nz = cKDTree(zs[:, None]).query_ball_point(zs[:, None], r=eps, p=np.inf, return_length=True) - 1
    cmi = digamma(k) + np.mean(digamma(np.maximum(1, nz + 1)) - digamma(np.maximum(1, nxz + 1)) - digamma(np.maximum(1, nyz + 1)))
    return float(max(0.0, cmi))


def transfer_entropy_ksg(df: pl.DataFrame, source_col: str, target_col: str, *, k: int = 5) -> float:
    """Per-PID Transfer Entropy T_{X->Y} = I(Y_{t+1}; X_t | Y_t) in nats (sorted vectorized Polars -> NumPy)."""
    if df.height == 0 or source_col not in df.columns or target_col not in df.columns:
        return 0.0
    sort_cols = [c for c in ("pid", "epoch_s", "seq_id") if c in df.columns]
    work = df.sort(sort_cols, maintain_order=True) if sort_cols else df
    xs = work.get_column(source_col).cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy(allow_copy=True)
    ys = work.get_column(target_col).cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy(allow_copy=True)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if "pid" not in work.columns:
        if work.height < 6:
            return 0.0
        return ksg_conditional_mi(xs[:-1], ys[1:], ys[:-1], k=k)

    pid_arr = work.get_column("pid").cast(pl.String, strict=False).fill_null("0").to_numpy()
    cuts = np.flatnonzero(pid_arr[1:] != pid_arr[:-1]) + 1
    bounds = np.concatenate(([0], cuts, [pid_arr.size]))
    xt_all, yt_all, yt1_all = [], [], []
    for s_i, e_i in zip(bounds[:-1], bounds[1:], strict=True):
        if (e_i - s_i) < 6:
            continue
        xt_all.append(xs[s_i : e_i - 1])
        yt_all.append(ys[s_i : e_i - 1])
        yt1_all.append(ys[s_i + 1 : e_i])
    if not xt_all:
        return 0.0
    return ksg_conditional_mi(np.concatenate(xt_all), np.concatenate(yt1_all), np.concatenate(yt_all), k=k)


def compute_o_information(X: np.ndarray, *, k: int = 5) -> float:
    """Computes O-Information Omega(X) = (m-2) H(X) + sum_i [H(X_i) - H(X_{-i})] via K-L entropy in nats.

    Negative Omega proves genuine synergy (XOR / complementarity); positive Omega proves redundancy.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= k + 10 or arr.shape[1] < 3:
        return 0.0
    finite_mask = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite_mask]
    n, m = arr.shape
    if n <= k + 10 or np.any(np.std(arr, axis=0) <= 1e-12):
        return 0.0
    rng = np.random.default_rng(123)
    xz = np.column_stack([_standardize_or_copula(arr[:, j], rng, jitter_scale=1e-7) for j in range(m)])
    h_joint = _knn_entropy(xz, k=k)
    sum_marginals = sum(_knn_entropy(xz[:, [i]], k=k) for i in range(m))
    sum_leave_one_out = sum(_knn_entropy(np.delete(xz, i, axis=1), k=k) for i in range(m))
    return float((m - 2) * h_joint + sum_marginals - sum_leave_one_out)


# __V365_ANCHOR__

__all__ = [
    "adf_kpss_verdict",
    "bh_fdr",
    "binseg_changepoints",
    "block_bootstrap_diff",
    "block_bootstrap_theil_sen",
    "cliffs_delta",
    "compute_vif",
    "distance_correlation",
    "dynamic_time_window_series",
    "effective_sample_size",
    "gmm_bic_details",
    "gmm_bic_multimodality",
    "ksg_mutual_information",
    "transfer_entropy_ksg",
    "ksg_conditional_mi",
    "compute_o_information",
    "ledoit_wolf_partial_corr",
    "lomb_scargle_periodogram",
    "mcd_mahalanobis",
    "moving_block_bootstrap_ci",
    "paired_bootstrap_mean",
    "psi",
    "psi_detailed",
    "safe_float",
    "simpsons_paradox_check",
    "stratified_regime_sample",
    "wasserstein1",
    "two_group_nonparametric",
    "hhi_concentration",
    "channel_divergence_stats",
    "mi_quartile_binned",
]
