#!/usr/bin/env python3
"""V367 EDA engine in pure Polars/NumPy - the pandas engine is retired.

Composes atlas_ds.stats_core (KSG MI, conditional MI, transfer entropy k=5,
O-information, Ledoit-Wolf partial correlations, VIF, MCD, BinSeg, ADF/KPSS,
Lomb-Scargle, Wasserstein-1, PSI, Cliff delta, BH-FDR) into the five EDA
layers, then adds the capabilities that were lost with atlas_eda/sota.py:
full KSG-MI matrix, lead-lag direction table, 2-state Markov regimes,
relaxation tau + spectral gap, empirical causal DAG, and the interactive
base64 dashboard (tabbed L1-L5, openZoom).

Every statistic is computed on numpy arrays extracted once from the frame.
No pandas import anywhere in scripts/ - enforced by
tests/test_v367_polars_eda_engine.py::test_no_pandas_anywhere_in_scripts.
"""

from __future__ import annotations

import base64
import json
import math
import pathlib
from datetime import datetime, timezone
from typing import Any

import numpy as np
import polars as pl
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from .stats_core import (
    _plateau_safe_covariance,
    adf_kpss_verdict,
    bh_fdr,
    binseg_changepoints,
    cliffs_delta,
    compute_vif,
    distance_correlation,
    effective_sample_size,
    gmm_bic_details,
    ksg_mutual_information,
    ledoit_wolf_partial_corr,
    lomb_scargle_periodogram,
    psi,
    transfer_entropy_ksg,
    wasserstein1,
)

EPS = 1e-12
_META = {
    "seq_id", "cid", "eid", "cid_hex", "mono_ns", "pid", "ts_ms", "epoch_s", "ts",
    "lifecycle_phase", "event_kind", "event", "outcome", "session_id", "regime_id",
    "ok_flag", "latency_ms", "dt_s", "segment_id",
}
_PREFIXES = ("state.", "state_ticks.", "fields.")
_CUMULATIVE_OR_BOUNDED_EXCLUDED = frozenset({
    "ttt_step",
    "ttt_lifetime_energy",
    "tau0_chord",
    "tau1_chord",
    "tau2_chord",
})


def _display(name: str) -> str:
    out = name
    for pre in _PREFIXES:
        if out.startswith(pre):
            out = out[len(pre):]
    return out


def _finite_series(df: pl.DataFrame, col: str) -> np.ndarray:
    s = df.get_column(col)
    if s.dtype == pl.Float32 or s.dtype == pl.Float64:
        arr = s.cast(pl.Float64).to_numpy(allow_copy=True)
    elif s.dtype.is_numeric():
        arr = s.cast(pl.Float64).to_numpy(allow_copy=True)
    else:
        arr = np.full(df.height, np.nan)
    return np.asarray(arr, dtype=float)


def metric_columns(df: pl.DataFrame) -> list[str]:
    """Float/numeric columns that are telemetry metrics, not identifiers."""
    out: list[str] = []
    for name, dtype in zip(df.columns, df.dtypes, strict=False):
        if name in _META:
            continue
        if dtype.is_numeric():
            out.append(name)
    return out


def ts_seconds(df: pl.DataFrame) -> np.ndarray:
    """Epoch seconds (float) preferring real `epoch_s`/`ts` over synthetic/real `ts_ms`."""
    for cand in ("epoch_s", "ts", "state.epoch_s", "state_ticks.epoch_s", "ts_ms"):
        if cand in df.columns:
            arr = _finite_series(df, cand)
            finite = arr[np.isfinite(arr)]
            if finite.size and np.nanmax(np.abs(finite)) >= 1e12:
                arr = arr / 1000.0
            return arr
    return np.arange(df.height, dtype=float)


def pid_scoped_deltas(df: pl.DataFrame, cols: list[str], ts_col: str | None = None) -> pl.DataFrame:
    """dt_s plus per-column first differences strictly inside each pid group (always in real seconds)."""
    key = ts_col or next((c for c in ("epoch_s", "ts", "state.epoch_s", "state_ticks.epoch_s", "ts_ms") if c in df.columns), None)
    order = (["pid", key] if key else ["pid"]) if "pid" in df.columns else ([key] if key else [])
    out = df.sort(order, maintain_order=True) if order else df
    exprs: list[pl.Expr] = []
    if "pid" in out.columns:
        if key:
            ts_expr = pl.col(key).cast(pl.Float64, strict=False)
            max_abs = float(out.select(ts_expr.abs().max()).item() or 0.0)
            if key == "ts_ms" or max_abs >= 1e12:
                ts_expr = ts_expr / 1000.0
            exprs.append(ts_expr.diff().over("pid").fill_null(0.0).alias("dt_s"))
        else:
            exprs.append(pl.lit(0.0).alias("dt_s"))
        for c in cols:
            exprs.append(pl.col(c).cast(pl.Float64, strict=False).diff().over("pid").alias(f"d_{_display(c)}"))
    return out.with_columns(exprs) if exprs else out


def robust_profile(x: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {}
    med = float(np.median(arr))
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "p50": round(med, 6),
        "mad": round(float(np.median(np.abs(arr - med))), 6),
        "p05": round(float(np.percentile(arr, 5)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "p99": round(float(np.percentile(arr, 99)), 6),
        "skewness": round(float(stats.skew(arr)), 4) if arr.size > 2 and float(np.std(arr)) > EPS else 0.0,
        "kurtosis": round(float(stats.kurtosis(arr, fisher=True)), 4) if arr.size > 3 and float(np.std(arr)) > EPS else 0.0,
        "gmm": gmm_bic_details(arr),
    }


def lag1_acf(x: np.ndarray) -> float:
    """Lag-1 autocorrelation with a hard zero-variance guard on BOTH shifted halves.

    A plateau series with a single step at the head or the tail (e.g. ``[1.0] +
    [0.0]*100``) has global variance but a constant ``arr[1:]`` (or ``arr[:-1]``)
    half, so ``np.corrcoef`` divides by a zero standard deviation and raises
    ``RuntimeWarning: invalid value encountered in divide``. Returning 0.0 is the
    honest degenerate answer (no lag-1 structure measurable), not a suppression.
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 10 or float(np.std(arr)) <= EPS:
        return 0.0
    head, tail = arr[:-1], arr[1:]
    if float(np.std(head)) <= EPS or float(np.std(tail)) <= EPS:
        return 0.0
    value = float(np.corrcoef(head, tail)[0, 1])
    return round(value, 4) if np.isfinite(value) else 0.0


def mi_matrix(vals: np.ndarray, k: int = 5, max_n: int = 400) -> list[list[float]]:
    """Symmetric KSG-MI matrix; deterministic subsample; diagonal = 0 (self-info)."""
    n, m = vals.shape
    sub = vals[np.linspace(0, n - 1, max_n).astype(int)] if n > max_n else vals
    mat = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            v = max(0.0, float(ksg_mutual_information(sub[:, i], sub[:, j], k=k)))
            mat[i, j] = mat[j, i] = round(v, 4)
    return mat.tolist()


def lead_lag_table(vals: np.ndarray, names: list[str], dt_scale: int = 3, max_pairs: int = 28) -> list[dict[str, Any]]:
    """Best |r| lag per pair (deterministic selection); positive best_lag means `source` leads `target`."""
    rows: list[dict[str, Any]] = []
    m = len(names)
    all_pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    if len(all_pairs) > max_pairs:
        vars_col = [float(np.nanvar(vals[:, idx])) if vals.shape[0] > 0 else 0.0 for idx in range(m)]
        all_pairs.sort(key=lambda ij: vars_col[ij[0]] * vars_col[ij[1]], reverse=True)
        pairs = all_pairs[:max_pairs]
    else:
        pairs = all_pairs
    for i, j in pairs:
        a, b = vals[:, i], vals[:, j]
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        if a.size < 40 or float(np.std(a)) <= EPS or float(np.std(b)) <= EPS:
            continue
        best_lag, best_r = 0, 0.0
        for lag in range(-dt_scale, dt_scale + 1):
            ai, bi = (a[:-lag] if lag > 0 else a, b[lag:] if lag > 0 else b) if lag else (a, b)
            if lag < 0:
                ai, bi = a[-lag:], b[:lag]
            if ai.size < 20 or float(np.std(ai)) <= EPS or float(np.std(bi)) <= EPS:
                continue
            r = float(np.corrcoef(ai, bi)[0, 1])
            if abs(r) > abs(best_r):
                best_lag, best_r = lag, r
        rows.append(
            {
                "source": names[i],
                "target": names[j],
                "best_lag": int(best_lag),
                "best_r": round(best_r, 4),
                "direction": "source_leads" if best_lag > 0 else ("target_leads" if best_lag < 0 else "synchronous"),
            }
        )
    rows.sort(key=lambda r: -abs(r["best_r"]))
    return rows


def te_pairs(df: pl.DataFrame, cols: list[str], max_pairs: int = 12) -> list[dict[str, Any]]:
    """Transfer entropy both ways for the strongest Pearson pairs (KSG CMI, k=5)."""
    if len(cols) < 2 or df.height < 60:
        return []
    vals = np.column_stack([_finite_series(df, c) for c in cols])
    corr = np.zeros((len(cols), len(cols)))
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = vals[:, i], vals[:, j]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() > 20:
                am, bm = a[m], b[m]
                # Zero-variance guard on BOTH masked halves: a constant side
                # makes corrcoef divide by zero (RuntimeWarning) — no pair corr.
                if float(np.std(am)) > EPS and float(np.std(bm)) > EPS:
                    corr[i, j] = corr[j, i] = abs(float(np.corrcoef(am, bm)[0, 1]))
    pairs = sorted(
        ((corr[i, j], i, j) for i in range(len(cols)) for j in range(i + 1, len(cols))),
        reverse=True,
    )[:max_pairs]
    out: list[dict[str, Any]] = []
    work = df
    for _c, i, j in pairs:
        fwd = transfer_entropy_ksg(work, cols[i], cols[j], k=5)
        rev = transfer_entropy_ksg(work, cols[j], cols[i], k=5)
        out.append(
            {
                "source": cols[i],
                "target": cols[j],
                "te_forward": round(float(fwd), 5),
                "te_reverse": round(float(rev), 5),
                "net_flow": round(float(fwd) - float(rev), 5),
                "dominant": cols[i] if fwd >= rev else cols[j],
            }
        )
    return out


def markov_regimes(x: np.ndarray, names: list[str] | None = None) -> dict[str, Any]:
    """2-state regime model by median split: transition matrix, dwell runs, occupancy."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20 or float(np.std(arr)) <= EPS:
        return {"n_states": 0, "transition": [], "dwell_ticks_p50": 0.0, "occupancy": [], "threshold": None}
    thr = float(np.median(arr))
    state = (arr > thr).astype(int)
    counts = np.zeros((2, 2))
    for a, b in zip(state[:-1], state[1:], strict=False):
        counts[a, b] += 1.0
    trans = np.divide(counts, counts.sum(axis=1, keepdims=True), out=np.zeros_like(counts), where=counts.sum(axis=1, keepdims=True) > 0)
    runs: list[int] = []
    cur, prev = 1, int(state[0])
    for s in state[1:]:
        s = int(s)
        if s == prev:
            cur += 1
        else:
            runs.append(cur)
            cur, prev = 1, s
    runs.append(cur)
    return {
        "n_states": 2,
        "threshold": round(thr, 6),
        "transition": [[round(float(v), 4) for v in row] for row in trans],
        "dwell_ticks_p50": float(np.median(runs)) if runs else 0.0,
        "occupancy": [round(float(np.mean(state == 0)), 4), round(float(np.mean(state == 1)), 4)],
        "n_transitions": len(runs) - 1,
    }


def spectral_tau(partial: dict[str, Any]) -> dict[str, Any]:
    """Spectral gap of the |partial corr| Laplacian and relaxation time in ticks."""
    names = list(partial.get("active_columns") or partial.get("columns") or [])
    mat = partial.get("partial_corr") or []
    if len(names) < 2 or len(mat) != len(names):
        return {"lambda2": None, "tau_ticks": None, "n_modes": 0}
    adj = np.abs(np.asarray(mat, dtype=float))
    np.fill_diagonal(adj, 0.0)
    deg = adj.sum(axis=1)
    if float(deg.sum()) <= EPS:
        return {"lambda2": None, "tau_ticks": None, "n_modes": 0}
    lap = np.diag(deg) - adj
    norm = np.diag(1.0 / np.sqrt(np.maximum(deg, EPS)))
    lap_n = norm @ lap @ norm
    eig = np.sort(np.linalg.eigvalsh(lap_n))
    lam2 = float(eig[1]) if eig.size > 1 else 0.0
    tau = round(1.0 / max(lam2, 1e-6), 2) if lam2 > 0 else None
    return {"lambda2": round(lam2, 6), "tau_ticks": tau, "n_modes": int((eig > 1e-9).sum())}


def _fit_mahalanobis_d2(z_mat: np.ndarray) -> np.ndarray:
    """Plateau-safe Mahalanobis D^2 (G2).

    Adjacent duplicate rows are collapsed and the covariance goes through
    stats_core._plateau_safe_covariance: MinCovDet only when its covariance is
    finite with cond < 1e4 and |det| > 1e-12, else LedoitWolf. No warning
    suppression; LedoitWolf is the fallback, not the default.
    """
    n_obs, p_dim = z_mat.shape
    if n_obs < 5:
        return np.sum(z_mat**2, axis=1)
    if n_obs >= max(30, 2 * p_dim + 2):
        step = max(1, n_obs // 800)
        fit = z_mat[::step][:800]
        cov, loc = _plateau_safe_covariance(fit, population_ref=np.var(z_mat, axis=0))
    else:
        lw = LedoitWolf().fit(z_mat)
        cov = np.asarray(lw.covariance_, dtype=float)
        loc = np.asarray(lw.location_, dtype=float)
    if np.linalg.eigvalsh(cov).min() < 1e-4:
        cov = cov + 1e-3 * np.eye(cov.shape[0])
    diff = z_mat - loc
    return np.maximum(0.0, np.einsum("ni,ij,nj->n", diff, np.linalg.pinv(cov, rtol=1e-5), diff))


def anomaly_geometry(
    vals: np.ndarray,
    regime_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Regime-stratified MCD/LedoitWolf Mahalanobis D^2 + chi2 outlier rate + IsolationForest + PCA(2)."""
    mask = np.all(np.isfinite(vals), axis=1)
    arr = vals[mask]
    idx = np.flatnonzero(mask)
    if arr.shape[0] < 30 or arr.shape[1] < 2:
        return {
            "d2": np.zeros(0),
            "iso": np.zeros(0),
            "rows": idx,
            "pca": None,
            "evr": [],
            "n_valid_rows": int(arr.shape[0]),
            "n_outliers_chi2": 0,
            "outlier_ratio": 0.0,
            "trigger_col_idx": np.zeros(0, dtype=int),
            "stratified_by_regime": False,
        }
    std = arr.std(axis=0)
    active = std > EPS
    if not active.any():
        return {
            "d2": np.zeros(0),
            "iso": np.zeros(0),
            "rows": idx,
            "pca": None,
            "evr": [],
            "n_valid_rows": int(arr.shape[0]),
            "n_outliers_chi2": 0,
            "outlier_ratio": 0.0,
            "trigger_col_idx": np.zeros(0, dtype=int),
            "stratified_by_regime": False,
        }

    active_orig_idx = np.flatnonzero(active)
    arr_act = arr[:, active]
    n_valid, p_dim = arr_act.shape

    reg_clean: np.ndarray | None = None
    if regime_ids is not None and len(regime_ids) == vals.shape[0]:
        reg_sub = np.asarray(regime_ids)[mask]
        # Treat NaN/non-finite regimes as -1 bucket
        reg_clean = np.where(np.isfinite(reg_sub), reg_sub, -1).astype(np.int64)

    stratified = bool(reg_clean is not None and np.unique(reg_clean).size >= 2)
    z_all = np.zeros_like(arr_act, dtype=float)
    d2 = np.zeros(n_valid, dtype=float)

    if stratified and reg_clean is not None:
        for reg_val in np.unique(reg_clean):
            rmask = reg_clean == reg_val
            sub = arr_act[rmask]
            med = np.median(sub, axis=0)
            q75 = np.percentile(sub, 75, axis=0)
            q25 = np.percentile(sub, 25, axis=0)
            iqr_scale = (q75 - q25) / 1.34898
            sub_std = np.std(sub, axis=0)
            scale = np.where(iqr_scale > EPS, iqr_scale, np.where(sub_std > EPS, sub_std, np.where(std[active] > EPS, std[active], 1.0)))
            z_r = (sub - med) / scale
            z_all[rmask] = z_r
            d2[rmask] = _fit_mahalanobis_d2(z_r)
    else:
        mean = arr_act.mean(axis=0)
        z_all = (arr_act - mean) / std[active]
        d2 = _fit_mahalanobis_d2(z_all)

    trigger_rel = np.argmax(np.abs(z_all), axis=1)
    trigger_col_idx = active_orig_idx[trigger_rel]

    chi2_thr = float(stats.chi2.ppf(0.975, df=p_dim))
    n_outliers_chi2 = int(np.sum(d2 > chi2_thr))
    outlier_ratio = round(n_outliers_chi2 / float(max(1, n_valid)), 6)
    fit = z_all[:: max(1, n_valid // 800)][:800]
    iso = -IsolationForest(contamination=0.05, random_state=0).fit(fit).score_samples(z_all)
    pca_coords, evr = None, []
    if p_dim >= 2:
        pca = PCA(n_components=2, random_state=0).fit(z_all)
        pca_coords = pca.transform(z_all)
        evr = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    return {
        "d2": d2,
        "iso": iso,
        "rows": idx,
        "pca": pca_coords,
        "evr": evr,
        "n_valid_rows": int(n_valid),
        "n_outliers_chi2": n_outliers_chi2,
        "outlier_ratio": outlier_ratio,
        "chi2_threshold": round(chi2_thr, 4),
        "trigger_col_idx": trigger_col_idx,
        "stratified_by_regime": stratified,
    }


def _utc_iso(ts_sec: float) -> str:
    return datetime.fromtimestamp(float(ts_sec), tz=timezone.utc).isoformat()


def cluster_anomaly_incidents(
    rt: pl.DataFrame,
    geom: dict[str, Any],
    mv_names: list[str],
    real_ts: np.ndarray,
    *,
    ops_rpc: pl.DataFrame | None = None,
    ops_sleep: pl.DataFrame | None = None,
    module_events: pl.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Cluster chi2 anomaly ticks into Top-10 temporal incidents and correlate with RPC, sleep, and warnings."""
    d2 = np.asarray(geom.get("d2") if geom.get("d2") is not None else [], dtype=float)
    rows = np.asarray(geom.get("rows") if geom.get("rows") is not None else [], dtype=int)
    trig_idx = np.asarray(geom.get("trigger_col_idx") if geom.get("trigger_col_idx") is not None else [], dtype=int)
    thr = float(geom.get("chi2_threshold") or 0.0)
    if d2.size == 0 or rows.size == 0 or thr <= 0.0:
        return []

    out_mask = d2 > thr
    if not np.any(out_mask):
        return []

    out_pos = np.flatnonzero(out_mask)
    pids_arr = (
        rt.get_column("pid").cast(pl.Int64, strict=False).fill_null(0).to_numpy()
        if "pid" in rt.columns
        else np.zeros(rt.height, dtype=np.int64)
    )
    reg_arr = (
        rt.get_column("regime_id").cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
        if "regime_id" in rt.columns
        else np.full(rt.height, -1, dtype=np.int64)
    )

    records: list[tuple[int, float, int, float, int, str]] = []
    for k in out_pos:
        r_idx = int(rows[k])
        t_val = float(real_ts[r_idx]) if r_idx < len(real_ts) and np.isfinite(real_ts[r_idx]) else float(r_idx)
        col_i = int(trig_idx[k]) if k < trig_idx.size else 0
        trig_name = mv_names[col_i] if 0 <= col_i < len(mv_names) else "unknown"
        records.append((int(pids_arr[r_idx]), t_val, r_idx, float(d2[k]), int(reg_arr[r_idx]), trig_name))

    records.sort(key=lambda item: (item[0], item[1], item[2]))

    clusters: list[list[tuple[int, float, int, float, int, str]]] = []
    cur: list[tuple[int, float, int, float, int, str]] = []
    for rec in records:
        if not cur:
            cur = [rec]
            continue
        prev = cur[-1]
        same_pid = rec[0] == prev[0]
        close_time = (rec[1] - prev[1]) <= 30.0
        close_step = abs(rec[2] - prev[2]) <= 5
        if same_pid and (close_time or close_step):
            cur.append(rec)
        else:
            clusters.append(cur)
            cur = [rec]
    if cur:
        clusters.append(cur)

    # Pre-extract timestamps for O(log N) correlation lookups
    rpc_ts = np.zeros(0, dtype=np.float64)
    rpc_methods: list[str] = []
    if ops_rpc is not None and ops_rpc.height > 0 and "epoch_s" in ops_rpc.columns:
        rpc_clean = ops_rpc.with_columns([
            pl.col("epoch_s").cast(pl.Float64, strict=False).alias("_ts"),
            (pl.col("method").cast(pl.String, strict=False).fill_null("unknown") if "method" in ops_rpc.columns else pl.lit("unknown")).alias("_m"),
        ]).filter(pl.col("_ts").is_finite()).sort("_ts")
        if rpc_clean.height > 0:
            rpc_ts = rpc_clean.get_column("_ts").to_numpy()
            rpc_methods = rpc_clean.get_column("_m").to_list()

    slp_ts = np.zeros(0, dtype=np.float64)
    if ops_sleep is not None and ops_sleep.height > 0 and "epoch_s" in ops_sleep.columns:
        slp_s = ops_sleep.get_column("epoch_s").cast(pl.Float64, strict=False)
        slp_ts = np.sort(slp_s.filter(slp_s.is_finite()).to_numpy())

    me_ts = np.zeros(0, dtype=np.float64)
    if module_events is not None and module_events.height > 0 and "epoch_s" in module_events.columns:
        me_f = module_events.with_columns([
            pl.col("epoch_s").cast(pl.Float64, strict=False).alias("_ts"),
            (pl.col("level").cast(pl.String, strict=False).fill_null("").str.to_lowercase() if "level" in module_events.columns else pl.lit("")).alias("_lvl"),
        ]).filter(pl.col("_ts").is_finite() & pl.col("_lvl").is_in(["warning", "warn", "error", "critical"])).sort("_ts")
        if me_f.height > 0:
            me_ts = me_f.get_column("_ts").to_numpy()

    incidents: list[dict[str, Any]] = []
    for cl in clusters:
        ts_vals = [x[1] for x in cl]
        t_start = float(min(ts_vals))
        t_end = float(max(ts_vals))
        peak_rec = max(cl, key=lambda x: x[3])
        reg_counts: dict[int, int] = {}
        for x in cl:
            reg_counts[x[4]] = reg_counts.get(x[4], 0) + 1
        dom_regime = max(reg_counts.items(), key=lambda kv: kv[1])[0]

        w_lo, w_hi = t_start - 10.0, t_end + 10.0
        corr_rpc: list[str] = []
        if rpc_ts.size > 0:
            lo_i = int(np.searchsorted(rpc_ts, w_lo, side="left"))
            hi_i = int(np.searchsorted(rpc_ts, w_hi, side="right"))
            corr_rpc = sorted(set(str(rpc_methods[idx_m]) for idx_m in range(lo_i, hi_i)))
        corr_slp = 0
        if slp_ts.size > 0:
            corr_slp = int(np.searchsorted(slp_ts, w_hi, side="right") - np.searchsorted(slp_ts, w_lo, side="left"))
        corr_warns = 0
        if me_ts.size > 0:
            corr_warns = int(np.searchsorted(me_ts, w_hi, side="right") - np.searchsorted(me_ts, w_lo, side="left"))

        incidents.append({
            "t_start": round(t_start, 3),
            "t_end": round(t_end, 3),
            "t_start_utc": _utc_iso(t_start) if t_start > 1e8 else str(round(t_start, 3)),
            "t_end_utc": _utc_iso(t_end) if t_end > 1e8 else str(round(t_end, 3)),
            "duration_s": round(max(0.0, t_end - t_start), 3),
            "n_ticks": int(len(cl)),
            "pid": int(cl[0][0]),
            "regime_id": int(dom_regime) if dom_regime >= 0 else None,
            "peak_d2": round(float(peak_rec[3]), 4),
            "trigger_metric": str(peak_rec[5]),
            "correlated_rpc_methods": corr_rpc,
            "correlated_sleep_cycles": int(corr_slp),
            "correlated_warns": int(corr_warns),
        })

    incidents.sort(key=lambda d: (-float(d["peak_d2"]), -int(d["n_ticks"])))
    top10 = incidents[:10]
    for idx_inc, inc in enumerate(top10, start=1):
        inc["incident_id"] = idx_inc
    return top10


def empirical_dag(
    vals: np.ndarray,
    names: list[str],
    lead_lag: list[dict[str, Any]],
    max_nodes: int = 8,
    te_flows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Residual dCor skeleton (top-8 highest-variance/dCor nodes) oriented by time precedence / TE."""
    m = len(names)
    if m < 2:
        return {"edges": [], "method": "insufficient_columns"}
    if m > max_nodes:
        col_vars = [float(np.nanvar(vals[:, idx])) for idx in range(m)]
        top_idx = sorted(range(m), key=lambda k: col_vars[k], reverse=True)[:max_nodes]
        top_idx.sort()
        sub = vals[:, top_idx]
        nms = [names[k] for k in top_idx]
    else:
        sub = vals
        nms = list(names)
    step = max(1, sub.shape[0] // 500)
    samp = sub[::step]
    weights: list[tuple[float, int, int]] = []
    for i in range(len(nms)):
        for j in range(i + 1, len(nms)):
            a, b = samp[:, i], samp[:, j]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 40:
                continue
            weights.append((abs(distance_correlation(a[ok], b[ok])), i, j))
    if not weights:
        return {"edges": [], "method": "dcor_skeleton"}
    thr = float(np.quantile([w[0] for w in weights], 0.75))
    lag_lookup: dict[tuple[str, str], int] = {}
    for row in lead_lag:
        lag_lookup[(row["source"], row["target"])] = int(row["best_lag"])
        lag_lookup[(row["target"], row["source"])] = -int(row["best_lag"])
    te_lookup: dict[tuple[str, str], float] = {}
    for row in te_flows or []:
        s_n, t_n = _display(str(row.get("source") or "")), _display(str(row.get("target") or ""))
        net_f = float(row.get("net_flow") or 0.0)
        te_lookup[(s_n, t_n)] = net_f
        te_lookup[(t_n, s_n)] = -net_f
    edges: list[dict[str, Any]] = []
    for w, i, j in sorted(weights, reverse=True):
        if w < max(thr, 0.15) or len(edges) >= 10:
            continue
        lag = lag_lookup.get((nms[i], nms[j]), 0)
        te_net = te_lookup.get((nms[i], nms[j]), 0.0)
        if lag > 0:
            src, dst, rule = nms[i], nms[j], "time_precedence"
        elif lag < 0:
            src, dst, rule = nms[j], nms[i], "time_precedence"
        elif abs(te_net) > 1e-4:
            src, dst, rule = (nms[i], nms[j], "transfer_entropy") if te_net > 0 else (nms[j], nms[i], "transfer_entropy")
        else:
            var_i = float(np.var(samp[:, i][np.isfinite(samp[:, i])]))
            var_j = float(np.var(samp[:, j][np.isfinite(samp[:, j])]))
            src, dst, rule = (nms[i], nms[j], "variance_prior") if var_i >= var_j else (nms[j], nms[i], "variance_prior")
        edges.append({"source": src, "target": dst, "strength": round(float(w), 4), "rule": rule})
    return {"edges": edges, "method": "dcor_skeleton+time_precedence", "threshold": round(thr, 4)}


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def halves_drift(rt: pl.DataFrame, cols: list[str], ts: np.ndarray) -> dict[str, Any]:
    """Intra-PID temporal H1/H2 drift (primary) + cross-PID drift (separate, G4).

    Returns ALWAYS the keys rows/drift/fdr/intra_pid_temporal_drift/cross_pid_drift.
    "drift" (and "rows") is the intra-PID comparison: every PID is split in half on
    its OWN chronological timeline and the halves are pooled, so a process that is
    stationary inside each PID reads STABLE even when PIDs sit at different means.
    Cross-PID structure (the old first-half-vs-second-half-of-PIDs split) is no
    longer conflated with temporal drift; it is reported under "cross_pid_drift" as
    consecutive PID pairs ordered by median timestamp. Wasserstein, PSI, Cliff,
    Welch, Levene + BH-FDR per row; statuses STABLE/MODERATE/SHIFT in "status" and
    mirrored in "verdict".
    """
    empty_extra_intra: dict[str, Any] = {"rows": [], "pids": 0}
    empty_extra_cross: dict[str, Any] = {"rows": [], "pairs": 0}
    if rt.height < 40 or not cols:
        return {
            "rows": 0,
            "drift": [],
            "fdr": {},
            "intra_pid_temporal_drift": dict(empty_extra_intra),
            "cross_pid_drift": dict(empty_extra_cross),
        }
    ts_arr = np.asarray(ts, dtype=float) if ts is not None else np.full(rt.height, np.nan)
    if ts_arr.shape[0] != rt.height:
        ts_arr = np.full(rt.height, np.nan)
    pids = rt.get_column("pid").to_list() if "pid" in rt.columns else [0] * rt.height
    groups: dict[Any, list[int]] = {}
    for i, p in enumerate(pids):
        groups.setdefault(p, []).append(i)
    seq = _finite_series(rt, "seq_id") if "seq_id" in rt.columns else np.full(rt.height, np.nan)

    half_key = np.zeros(rt.height, dtype=int)
    for members in groups.values():
        idx = np.asarray(members, dtype=int)
        t = ts_arr[idx]
        t_fin = np.isfinite(t)
        if np.any(t_fin) and float(np.max(t[t_fin]) - np.min(t[t_fin])) > EPS:
            rank_order = np.argsort(np.where(t_fin, t, np.inf), kind="mergesort")
        elif "seq_id" in rt.columns:
            s = seq[idx]
            s_fin = np.isfinite(s)
            if np.any(s_fin) and float(np.max(s[s_fin]) - np.min(s[s_fin])) > EPS:
                rank_order = np.argsort(np.where(s_fin, s, np.inf), kind="mergesort")
            else:
                rank_order = np.arange(idx.size)
        else:
            rank_order = np.arange(idx.size)
        half = np.ones(idx.size, dtype=int)
        half[rank_order[: idx.size // 2]] = 0
        half_key[idx] = half

    def _drift_row(name: str, a: np.ndarray, b: np.ndarray) -> tuple[dict[str, Any], float] | None:
        """One H1-vs-H2 (or PID-vs-PID) comparison row + its Welch p-value."""
        if a.size < 15 or b.size < 15 or (float(np.std(a)) <= EPS and float(np.std(b)) <= EPS):
            return None
        w1 = float(wasserstein1(a, b))
        ps = float(psi(a, b))
        cl = float(cliffs_delta(a, b))
        lev = float(stats.levene(a, b).pvalue)
        welch = stats.ttest_ind(a, b, equal_var=False)
        pv = float(welch[1])
        scale = float(np.std(np.concatenate([a, b]))) + EPS
        status = "STABLE"
        if abs(cl) > 0.473 or ps > 0.25:
            status = "SHIFT"
        elif abs(cl) > 0.2 or ps > 0.1:
            status = "MODERATE"
        p50_a = float(np.median(a))
        p50_b = float(np.median(b))
        neff_a = float(effective_sample_size(a)["n_eff"])
        neff_b = float(effective_sample_size(b)["n_eff"])
        autocorr_warn = bool(neff_a < 0.1 * float(a.size) or neff_b < 0.1 * float(b.size))
        row = {
            "metric": _display(name),
            "mean_a": round(float(np.mean(a)), 6),
            "mean_b": round(float(np.mean(b)), 6),
            "p50_h1": round(p50_a, 6),
            "p50_h2": round(p50_b, 6),
            "delta_p50": round(p50_b - p50_a, 6),
            "wasserstein_norm": round(w1 / scale, 4),
            "psi": round(ps, 4),
            "cliff_delta": round(cl, 4),
            "cliffs_delta": round(cl, 4),
            "n_eff_h1": round(neff_a, 2),
            "n_eff_h2": round(neff_b, 2),
            "autocorr_warning": autocorr_warn,
            "welch_p": round(pv, 6),
            "levene_p": round(lev, 6),
            "status": status,
            "verdict": status,
        }
        return row, pv

    values = {c: _finite_series(rt, c) for c in cols}

    rows: list[dict[str, Any]] = []
    pvals: list[float] = []
    for c in cols:
        v = values[c]
        fin = np.isfinite(v)
        res = _drift_row(c, v[(half_key == 0) & fin], v[(half_key == 1) & fin])
        if res is not None:
            row, pv = res
            rows.append(row)
            pvals.append(pv)

    fdr_raw = bh_fdr(pvals) if pvals else {"significant": 0}
    fdr = {k: v for k, v in fdr_raw.items() if isinstance(v, (int, float, str))}

    def _median_ts(p: Any) -> float:
        t = ts_arr[np.asarray(groups[p], dtype=int)]
        t = t[np.isfinite(t)]
        return float(np.median(t)) if t.size else float("inf")

    ordered = sorted(groups, key=_median_ts)
    cross_rows: list[dict[str, Any]] = []
    cross_pvals: list[float] = []
    for pa, pb in zip(ordered[:-1], ordered[1:], strict=True):
        ia = np.asarray(groups[pa], dtype=int)
        ib = np.asarray(groups[pb], dtype=int)
        for c in cols:
            v = values[c]
            va, vb = v[ia], v[ib]
            res = _drift_row(c, va[np.isfinite(va)], vb[np.isfinite(vb)])
            if res is not None:
                row, pv = res
                cross_rows.append({**row, "pid_a": pa, "pid_b": pb})
                cross_pvals.append(pv)

    cross_fdr_raw = bh_fdr(cross_pvals) if cross_pvals else {"significant": 0}
    return {
        "rows": len(rows),
        "drift": rows,
        "fdr": fdr,
        "intra_pid_temporal_drift": {"rows": rows, "pids": len(groups), "fdr": fdr},
        "cross_pid_drift": {
            "rows": cross_rows,
            "pairs": max(0, len(ordered) - 1),
            "fdr": {k: v for k, v in cross_fdr_raw.items() if isinstance(v, (int, float, str))},
        },
    }


def _synthesize_confounders(l1: dict[str, Any], l3: dict[str, Any], l4: dict[str, Any], l5: dict[str, Any]) -> dict[str, Any]:
    """Cross-layer narrative: which observed effects may be artifacts of the substrate."""
    notes: list[dict[str, str]] = []
    for name, prof in l1.items():
        acf1 = prof.get("lag1_acf") or 0.0
        if abs(acf1) > 0.85:
            notes.append({"metric": name, "risk": "autocorrelation", "detail": f"lag-1 ACF {acf1:.2f} - effective N much smaller than n, p-values optimistic"})
        gmm = prof.get("gmm") or {}
        if gmm.get("bimodal"):
            notes.append({"metric": name, "risk": "bimodality", "detail": "GMM-2 beats GMM-1 (delta BIC > 6) - means/CI are mixture artifacts"})
    for name, v in (l3.get("vif") or {}).items():
        if v > 10:
            notes.append({"metric": name, "risk": "collinearity", "detail": f"VIF {v:.1f} - partial correlations with this node unstable"})
    if (l4.get("markov") or {}).get("n_states") == 2 and (l4.get("markov") or {}).get("n_transitions", 0) < 3:
        notes.append({"metric": "regimes", "risk": "regime_stickiness", "detail": "few Markov transitions - regime stats rest on short dwell series"})
    for row in (l5.get("drift") or []):
        if row["status"] == "SHIFT":
            notes.append({"metric": row["metric"], "risk": "distribution_drift", "detail": f"halves SHIFT (Cliff {row['cliff_delta']:.2f}, PSI {row['psi']:.2f}) - pooled stats invalid, use per-half"})
    n_shift = sum(1 for r in (l5.get("drift") or []) if r["status"] == "SHIFT")
    verdict = "EDA findings are confounded mainly by: " + (", ".join(sorted({n['risk'] for n in notes})) or "nothing structural") if notes else "no dominant confounders detected"
    return {"notes": notes[:24], "n_shift": n_shift, "verdict": verdict}


def _render_plots(rt: pl.DataFrame, l1: dict, l2: dict, l3: dict, l4: dict, l5: dict, out: pathlib.Path, plots_subdir: str = "plots") -> list[str]:
    """Four scientific figures (PNG, dark theme matching visuals.py) rendered from the same arrays."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dark_bg, panel_bg, grid_col, text_col = "#0d1117", "#161b22", "#30363d", "#e6edf3"

    def _dark_ax(ax: Any, title: str) -> None:
        ax.set_facecolor(panel_bg)
        ax.set_title(title, fontsize=9.5, color=text_col, fontweight="bold")
        ax.tick_params(colors=text_col, labelsize=7.5)
        ax.xaxis.label.set_color(text_col)
        ax.yaxis.label.set_color(text_col)
        ax.grid(True, color=grid_col, alpha=0.45, linewidth=0.5)
        for sp in ax.spines.values():
            sp.set_color(grid_col)

    plots_dir = out / plots_subdir if plots_subdir else out
    plots_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    names = list(l1.keys())
    cols = list(l3.get("columns") or [])
    plot_names = [c for c in cols if c in l1][:4] or names[:4]
    part_dict = l3.get("partial") or {}
    part_cols = list(part_dict.get("active_columns") or cols)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=dark_bg)
    for ax, name in zip(axes.ravel(), plot_names, strict=False):
        _dark_ax(ax, f"{name} (GMM-BIC {'bimodal' if (l1[name].get('gmm') or {}).get('bimodal') else 'unimodal'})")
        v = _finite_series(rt, name)
        v = v[np.isfinite(v)]
        if v.size:
            ax.hist(v, bins=48, density=True, alpha=0.65, color="#58a6ff", edgecolor=dark_bg)
            g = (l1[name].get("gmm") or {})
            ax.axvline(g.get("mu1", np.nan), color="#f85149", ls="--", label=f"mu1={g.get('mu1')}")
            ax.axvline(g.get("mu2", np.nan), color="#3fb950", ls="--", label=f"mu2={g.get('mu2')}")
            ax.legend(fontsize=6.5, facecolor=panel_bg, edgecolor=grid_col, labelcolor=text_col)
    fig.suptitle("Layer 1 - distributions + GMM-BIC modes", color=text_col)
    fig.tight_layout()
    p = plots_dir / "1_distributions_kde_gmm.png"
    fig.savefig(p, dpi=150, facecolor=dark_bg)
    plt.close(fig)
    files.append(p.name)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=dark_bg)
    for ax, name in zip(axes.ravel(), plot_names, strict=False):
        _dark_ax(ax, f"{name} + BinSeg cps")
        v = _finite_series(rt, name)
        cps = (l2.get(name) or {}).get("changepoints") or []
        ax.plot(np.arange(v.size), np.nan_to_num(v, nan=0.0), lw=0.8, color="#58a6ff")
        for cp in cps[:6]:
            ax.axvline(cp, color="#f85149", ls=":", lw=1.1)
    fig.suptitle("Layer 2 - trajectories, changepoints, ADF/KPSS", color=text_col)
    fig.tight_layout()
    p = plots_dir / "2_trajectories_changepoints.png"
    fig.savefig(p, dpi=150, facecolor=dark_bg)
    plt.close(fig)
    files.append(p.name)

    if cols:
        mats = [
            (np.asarray(l3["pearson"], dtype=float), "Pearson", cols),
            (np.asarray(part_dict.get("partial_corr") or [], dtype=float), "Partial (LW)", part_cols),
            (np.asarray(l3["mi_matrix"], dtype=float), "KSG-MI nats", cols),
        ]
        mats = [(m, t, lbls) for m, t, lbls in mats if m.ndim == 2 and m.size > 0 and len(lbls) == m.shape[0]]
    else:
        mats = []
    if mats:
        fig, axes = plt.subplots(1, len(mats), figsize=(5.0 * len(mats), 4.6), squeeze=False, facecolor=dark_bg)
        for ax, (mat, title, lbls) in zip(axes[0], mats, strict=False):
            _dark_ax(ax, f"Layer 3 - {title}")
            ax.grid(False)
            im = ax.imshow(mat, cmap="coolwarm", vmin=-1 if title != "KSG-MI nats" else 0, vmax=1 if title != "KSG-MI nats" else max(1e-6, float(np.nanmax(mat))))
            ax.set_xticks(range(len(lbls)), [_display(c)[:12] for c in lbls], rotation=60, fontsize=6.5, color=text_col)
            ax.set_yticks(range(len(lbls)), [_display(c)[:12] for c in lbls], fontsize=6.5, color=text_col)
            cb = fig.colorbar(im, ax=ax, fraction=0.046)
            cb.ax.tick_params(colors=text_col, labelsize=7)
        fig.tight_layout()
        p = plots_dir / "3_dependence_dcor_pcorr_mi.png"
        fig.savefig(p, dpi=150, facecolor=dark_bg)
        plt.close(fig)
        files.append(p.name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=dark_bg)
    drift_rows = l5.get("drift") or []
    _dark_ax(axes[0], "Layer 5 - PSI drift (0.25 = shift)")
    if drift_rows:
        ax = axes[0]
        ys = [r["psi"] for r in drift_rows]
        ax.barh([r["metric"][:16] for r in drift_rows], ys, color=["#f85149" if r["status"] == "SHIFT" else ("#d29922" if r["status"] == "MODERATE" else "#58a6ff") for r in drift_rows])
        ax.axvline(0.25, color="#f0f6fc", ls=":", lw=1)
    geom = l4.get("_geom") or {}
    pca_coords = geom.get("pca")
    ax = axes[1]
    _dark_ax(ax, "Layer 4 - anomaly PCA(2), color = MCD Mahalanobis D^2")
    if pca_coords is not None and len(pca_coords):
        d2_raw = geom.get("d2")
        d2 = np.asarray(d2_raw) if d2_raw is not None else np.zeros(0)
        sc = ax.scatter(pca_coords[:, 0], pca_coords[:, 1], c=d2 if d2.size == len(pca_coords) else "#79c0ff", cmap="plasma", s=10, alpha=0.8)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046)
        cb.ax.tick_params(colors=text_col, labelsize=7)
    fig.tight_layout()
    p = plots_dir / "4_drift_and_anomalies.png"
    fig.savefig(p, dpi=150, facecolor=dark_bg)
    plt.close(fig)
    files.append(p.name)
    return files


def _dashboard(report: dict[str, Any], plot_paths: list[pathlib.Path]) -> str:
    """Offline HTML: L1-L5 tabs, base64 PNG, click-to-zoom."""
    images = []
    for p in plot_paths:
        raw = base64.b64encode(p.read_bytes()).decode("ascii")
        images.append(f'<figure><img class="plot" onclick="openZoom(this.src)" src="data:image/png;base64,{raw}"><figcaption>{p.name}</figcaption></figure>')
    panes = []
    for key, title in (("layer1", "L1 · rozkłady"), ("layer2", "L2 · dynamika"), ("layer3", "L3 · zależności"), ("layer4", "L4 · reżimy i anomalie"), ("layer5", "L5 · dryf")):
        block = json.dumps(_jsonable(report.get(key, {})), ensure_ascii=False, indent=2)
        panes.append(f'<section id="tab-L{key[-1]}" class="tabpane"><h2>{title}</h2><pre>{block}</pre></section>')
    return """<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>ATLAS · Observatory</title>
<style>body{font:14px system-ui;background:#111827;color:#e5e7eb;margin:0;padding:20px}h1{color:#93c5fd}nav{display:flex;gap:8px;position:sticky;top:0;background:#111827;padding:10px 0}.tab{background:#374151;color:white;border:0;padding:10px 18px;cursor:pointer;border-radius:6px}.tab.active{background:#2563eb}.tabpane{display:none}.tabpane.active{display:block}pre{white-space:pre-wrap;background:#1f2937;padding:14px;border-radius:8px;max-height:520px;overflow:auto}figure{margin:12px 0}img.plot{width:min(100%,1100px);cursor:zoom-in;border:1px solid #374151}figcaption{color:#9ca3af}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}#zoom{display:none;position:fixed;inset:0;background:#000e;z-index:9;align-items:center;justify-content:center}#zoom img{max-width:96vw;max-height:94vh;cursor:zoom-out}</style>
<h1>ATLAS Data Science Observatory · Polars</h1><p>Snapshot SHA256: """ + str(report.get("snapshot_sha256", "unknown")) + """ · wiersze runtime: """ + str(report.get("runtime_rows", 0)) + """</p>
<nav>""" + "".join(f'<button class="tab" onclick="showTab(\'L{i}\')">L{i}</button>' for i in range(1, 6)) + """</nav>
<div class="gallery">""" + "".join(images) + """</div>""" + "".join(panes) + """
<div id="zoom" onclick="this.style.display='none'"><img id="zoomimg"></div>
<script>function showTab(i){document.querySelectorAll('.tabpane').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));document.getElementById('tab-'+i).classList.add('active');document.querySelectorAll('.tab')[Number(i.slice(1))-1].classList.add('active')}function openZoom(src){document.getElementById('zoomimg').src=src;document.getElementById('zoom').style.display='flex'}showTab('L1');</script></html>"""


def _markdown(report: dict[str, Any]) -> str:
    """Evidence-oriented textual report and explicit confounder synthesis."""
    lines = ["# ATLAS Data Science Observatory (Polars)", "", f"- Snapshot SHA256: `{report.get('snapshot_sha256')}`", f"- Runtime rows: {report.get('runtime_rows')}", "", "## Confounder Synthesis", "", report["confounders"]["verdict"], ""]
    for n in report["confounders"]["notes"]:
        lines.append(f"- **{n['metric']} · {n['risk']}** — {n['detail']}")
    if not report["confounders"]["notes"]:
        lines.append("- Brak przekroczeń progów konfunderów w zebranych warstwach.")
    lines.extend(["", "## Layer 1 · profiles and GMM-BIC", "", "| metric | n | mean | std | p50 | p95 | lag-1 ACF | bimodal |", "|---|---:|---:|---:|---:|---:|---:|:---:|"])
    for c, p in report["layer1"].items():
        lines.append(f"| `{c}` | {p['n']} | {p['mean']} | {p['std']} | {p['p50']} | {p['p95']} | {p['lag1_acf']} | {p['gmm'].get('bimodal', False)} |")
    for i in range(2, 6):
        lines.extend(["", f"## Layer {i}", "", "```json", json.dumps(_jsonable(report[f'layer{i}']), ensure_ascii=False, indent=2), "```"])
    lines.extend(["", "## Figures", "", *[f"- `{p}`" for p in report.get("plots", [])]])
    return "\n".join(lines) + "\n"


def _pid_delta_hygiene(rt: pl.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Restart-safe delta audit: dt/differences are scoped inside each pid lineage."""
    if "pid" not in rt.columns or rt.height < 2 or not cols:
        return {"available": False, "reason": "no pid column, too few rows, or no metric columns"}
    keyed = pid_scoped_deltas(rt, cols[:8])
    dcols = [c for c in keyed.columns if c.startswith("d_")]
    per_pid = [
        {"pid": str(r["pid"]), "n": int(r["n"]), "dt_p50": r["dt_p50"], "dt_p95": r["dt_p95"]}
        for r in keyed.group_by("pid").agg(
            [pl.len().alias("n"), pl.col("dt_s").median().alias("dt_p50"), pl.col("dt_s").quantile(0.95).alias("dt_p95")]
        ).sort("pid").iter_rows(named=True)
    ]
    n_pids = int(rt.get_column("pid").n_unique())
    nulls = int(keyed.get_column(dcols[0]).null_count()) if dcols else 0
    return {
        "available": True,
        "per_pid": per_pid,
        "pid_boundaries": n_pids,
        "boundary_null_deltas": nulls,
        "leak_free": bool(dcols) and nulls >= n_pids,
        "note": "per-metric differences are diff().over('pid'): the first row of each restart stays null",
    }


def _build_summary(
    names: list[str],
    cols_all: list[str],
    l3: dict[str, Any],
    l4: dict[str, Any],
    l5: dict[str, Any],
    dag: dict[str, Any],
    conf: dict[str, Any] | list[str],
    n_rows: int,
    pid_filter: dict[str, Any],
) -> dict[str, Any]:
    """Decision-grade digest of L1-L5 consumed by the scorecard, dashboard and ds_report.md."""
    mi_mat = np.array(l3.get("mi_matrix") or [], dtype=float)
    mi_cols = list(names)
    top_mi: list[dict[str, Any]] = []
    if mi_mat.ndim == 2 and mi_mat.shape[0] == len(mi_cols) and mi_mat.size:
        pairs = [
            (float(mi_mat[i, j]), mi_cols[i], mi_cols[j])
            for i in range(len(mi_cols))
            for j in range(i + 1, len(mi_cols))
            if np.isfinite(mi_mat[i, j])
        ]
        pairs.sort(reverse=True)
        top_mi = [{"source": s, "target": t, "mi_ksg": round(v, 4)} for v, s, t in pairs[:5]]
    dcor = np.array(l3.get("dcor") or [], dtype=float)
    part = np.array((l3.get("partial") or {}).get("partial_corr") or [], dtype=float)
    def offmask(a):
        return a[~np.eye(a.shape[0], dtype=bool)] if a.ndim == 2 and a.shape[0] == a.shape[1] else a
    do, po = offmask(dcor), np.abs(offmask(part))
    drift_rows = (l5 or {}).get("drift") or []
    verdicts = [str(d.get("status") or "").upper() for d in drift_rows]
    psis = [float(d["psi"]) for d in drift_rows if isinstance(d.get("psi"), (int, float)) and math.isfinite(float(d["psi"]))]
    anomalies = (l4 or {}).get("anomalies") or []
    markov = (l4 or {}).get("markov") or {}
    spectral = (l4 or {}).get("spectral") or {}
    te = sorted(
        (l3.get("transfer_entropy") or []),
        key=lambda r: abs(float(r.get("net_flow") or 0.0)),
        reverse=True,
    )[:5]
    lead = sorted((l3.get("lead_lag") or []), key=lambda r: abs(float(r.get("best_r") or 0.0)), reverse=True)[:5]
    edges = (dag or {}).get("edges") or []
    geom = (l4 or {}).get("_geom") or {}
    n_valid_anom = int(geom.get("n_valid_rows") or 0)
    n_chi2 = geom.get("n_outliers_chi2")
    anom_ratio = (
        round(float(n_chi2) / float(n_valid_anom), 6)
        if n_chi2 is not None and n_valid_anom > 0
        else (round(len(anomalies) / float(n_rows), 6) if n_rows else None)
    )
    incidents = (l4 or {}).get("incidents") or []
    return {
        "runtime_rows": int(n_rows),
        "metric_cols_total": len(cols_all),
        "metric_cols_used": len(names),
        "pid_kept": len(pid_filter.get("kept") or []),
        "pid_dropped": len(pid_filter.get("dropped") or []),
        "mi_top_pairs": top_mi,
        "dcor_max": round(float(np.nanmax(do)), 4) if do.size and np.isfinite(np.nanmax(do)) else None,
        "partial_max_abs": round(float(np.nanmax(po)), 4) if po.size and np.isfinite(np.nanmax(po)) else None,
        "te_top_flows": te,
        "lead_lag_top": lead,
        "drift": {
            "shift": verdicts.count("SHIFT"),
            "moderate": verdicts.count("MODERATE"),
            "shifted_metrics": [d.get("metric") for d, v in zip(drift_rows, verdicts, strict=False) if v == "SHIFT"],
            "max_psi": round(max(psis), 4) if psis else None,
        },
        "markov": {
            "source_column": markov.get("source_column"),
            "n_states": markov.get("n_states"),
            "n_transitions": markov.get("n_transitions"),
            "dwell_ticks_p50": markov.get("dwell_ticks_p50"),
            "occupancy": markov.get("occupancy"),
        },
        "spectral": {"lambda2": spectral.get("lambda2"), "tau_ticks": spectral.get("tau_ticks")},
        "anomalies": {
            "count": int(n_chi2) if n_chi2 is not None else len(anomalies),
            "ratio": anom_ratio,
            "worst_d2": anomalies[0]["mahalanobis_d2"] if anomalies else None,
            "incident_count": len(incidents),
            "top_incident": incidents[0] if incidents else None,
        },
        "dag_edges": len(edges),
        "dag_top": [f"{e.get('source')}->{e.get('target')} ({e.get('strength')})" for e in edges[:5]],
        "confounders": (list(conf.get("notes") or [])[:5] if isinstance(conf, dict) else list(conf or [])[:5]),
        "confounder_verdict": (conf.get("verdict") if isinstance(conf, dict) else None),
    }


def run_eda(
    frame: pl.DataFrame,
    out_dir: str | pathlib.Path,
    *,
    snapshot_sha256: str = "unknown",
    min_pid_events: int = 50,
    max_metric_cols: int = 20,
    make_plots: bool = True,
    standalone_dashboard: bool = True,
    plots_subdir: str = "plots",
    ops_rpc: pl.DataFrame | None = None,
    ops_sleep: pl.DataFrame | None = None,
    module_events: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Run five-layer EDA on a Polars runtime frame and emit auditable artifacts."""
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"run_eda requires Polars DataFrame, got {type(frame).__name__}")
    rt = frame
    if "lifecycle_phase" in frame.columns:
        lp = pl.col("lifecycle_phase").cast(pl.String, strict=False).str.strip_chars().str.to_uppercase()
        rt = frame.filter(lp.is_in(["1", "RUNTIME", "RUN", "ACTIVE"]))
    if rt.is_empty():
        rt = frame
    # Never fabricate synthetic ts_ms when real epoch_s/ts already exists.
    if "ts_ms" not in rt.columns and "epoch_s" not in rt.columns and "ts" not in rt.columns:
        rt = rt.with_columns(pl.Series("ts_ms", np.arange(rt.height, dtype=np.int64)))
    # Data logic: short-lived PIDs contaminate pairwise matrices and drift halves.
    pid_filter: dict[str, Any] = {"min_events": int(min_pid_events), "kept": [], "dropped": [], "applied": False}
    if "pid" in rt.columns and min_pid_events > 0:
        counts = rt.group_by("pid").len(name="n").sort("pid")
        rows = list(counts.iter_rows(named=True))
        keep = [r["pid"] for r in rows if int(r["n"]) >= min_pid_events]
        drop = [{"pid": str(r["pid"]), "rows": int(r["n"])} for r in rows if int(r["n"]) < min_pid_events]
        if keep:
            pid_filter = {
                "min_events": int(min_pid_events),
                "kept": [str(k) for k in keep],
                "dropped": drop,
                "applied": bool(drop),
            }
            if drop:
                rt = rt.filter(pl.col("pid").is_in(keep))
    cols_all = metric_columns(rt)
    cols = cols_all[:max_metric_cols]
    if not cols:
        raise ValueError("EDA runtime frame has no numeric metric columns")
    names = [_display(c) for c in cols]
    vals = np.column_stack([_finite_series(rt, c) for c in cols])
    valid = np.all(np.isfinite(vals), axis=1)
    valid_vals = vals[valid]
    if valid_vals.shape[0] < 20:
        raise ValueError(f"EDA needs >=20 complete runtime rows; got {valid_vals.shape[0]}")

    real_ts = ts_seconds(rt)
    l1: dict[str, Any] = {}
    for c, name in zip(cols, names, strict=False):
        v = _finite_series(rt, c)
        profile = robust_profile(v)
        profile["lag1_acf"] = lag1_acf(v)
        l1[name] = profile

    l2: dict[str, Any] = {}
    for c, name in zip(cols, names, strict=False):
        v = _finite_series(rt, c)
        finite = v[np.isfinite(v)]
        t_mask = np.isfinite(v) & np.isfinite(real_ts)
        cps = binseg_changepoints(finite, max_cps=6, min_seg=20, pen_scale=1.5)
        adf = adf_kpss_verdict(finite, max_n=1000)
        period = lomb_scargle_periodogram(real_ts[t_mask], v[t_mask]) if int(t_mask.sum()) >= 64 else None
        l2[name] = {"changepoints": cps, "adf_kpss": adf, "lomb_scargle": period}

    # Filter cumulative/bounded counters & zero-variance columns BEFORE multivariate matrices & MCD.
    col_stds = [float(np.nanstd(vals[:, i])) for i in range(len(cols))]
    mv_indices = [
        i for i, (c, nm) in enumerate(zip(cols, names, strict=False))
        if nm not in _CUMULATIVE_OR_BOUNDED_EXCLUDED and col_stds[i] > 1e-12
    ]
    if len(mv_indices) < 2:
        mv_indices = [i for i in range(len(cols)) if col_stds[i] > 1e-12] or list(range(len(cols)))
    mv_cols = [cols[i] for i in mv_indices]
    mv_names = [names[i] for i in mv_indices]
    mv_vals = np.column_stack([_finite_series(rt, c) for c in mv_cols])
    mv_valid_vals = mv_vals[np.all(np.isfinite(mv_vals), axis=1)]
    if mv_valid_vals.shape[0] < 20:
        mv_valid_vals = valid_vals[:, mv_indices]

    sample = mv_valid_vals[::max(1, mv_valid_vals.shape[0] // 700)][:700]
    # Zero-variance guard: the mv_indices fallback above can admit constant
    # columns; corrcoef on those divides by zero (RuntimeWarning). Compute the
    # Pearson block only over columns with measurable variance and keep the
    # (n, n) shape with identity diagonals for the degenerate ones.
    corr = np.eye(len(mv_names))
    live_cols = [i for i in range(len(mv_names)) if float(np.std(sample[:, i])) > EPS]
    if len(live_cols) >= 2:
        corr_live = np.corrcoef(sample[:, live_cols], rowvar=False)
        corr_live = np.atleast_2d(np.nan_to_num(corr_live, nan=0.0))
        for ai_i, ci in enumerate(live_cols):
            for aj_j, cj in enumerate(live_cols):
                corr[ci, cj] = float(corr_live[ai_i, aj_j])
    partial = ledoit_wolf_partial_corr(sample, mv_names)
    mi = mi_matrix(sample, k=5, max_n=400)
    dcor_mat = [[round(distance_correlation(sample[:, i], sample[:, j]), 4) for j in range(len(mv_names))] for i in range(len(mv_names))]

    # Select up to 8 top DAG nodes deterministically by highest mean off-diagonal dCor so lead_lag covers 100% of DAG pairs.
    if len(mv_names) > 8:
        dcor_arr = np.asarray(dcor_mat, dtype=float)
        mean_dc = [(float(np.sum(dcor_arr[i]) - dcor_arr[i, i]) / max(1, len(mv_names) - 1), i) for i in range(len(mv_names))]
        dag_idx = sorted(i for _, i in sorted(mean_dc, reverse=True)[:8])
    else:
        dag_idx = list(range(len(mv_names)))
    dag_cols = [mv_cols[i] for i in dag_idx]
    dag_names = [mv_names[i] for i in dag_idx]
    dag_vals = mv_vals[:, dag_idx]

    lead = lead_lag_table(dag_vals, dag_names, max_pairs=max(28, len(dag_names) * (len(dag_names) - 1) // 2))
    te = te_pairs(rt, dag_cols)
    vif = compute_vif(sample, mv_names)
    l3 = {
        "columns": mv_names,
        "pearson": np.nan_to_num(corr, nan=0.0).tolist(),
        "partial": partial,
        "mi_matrix": mi,
        "dcor": dcor_mat,
        "vif": vif,
        "lead_lag": lead,
        "transfer_entropy": te,
    }

    reg_arr = _finite_series(rt, "regime_id") if "regime_id" in rt.columns else None
    geom = anomaly_geometry(mv_vals, regime_ids=reg_arr)
    anomalies: list[dict[str, Any]] = []
    if len(geom["d2"]):
        rank = np.argsort(geom["d2"])[::-1][:12]
        for ix in rank:
            anomalies.append({"row": int(geom["rows"][ix]), "mahalanobis_d2": round(float(geom["d2"][ix]), 4), "isolation_score": round(float(geom["iso"][ix]), 4), "pca": [round(float(z), 4) for z in geom["pca"][ix]] if geom["pca"] is not None else None})

    incidents = cluster_anomaly_incidents(
        rt,
        geom,
        mv_names,
        real_ts,
        ops_rpc=ops_rpc,
        ops_sleep=ops_sleep,
        module_events=module_events,
    )

    markov_col = next(
        (c for c in ("free_energy_nats", "state.free_energy_nats", "free_energy_F") if c in rt.columns and float(np.nanstd(_finite_series(rt, c))) > EPS),
        None,
    )
    if markov_col is None and "regime_id" in rt.columns:
        reg_vals = _finite_series(rt, "regime_id")
        reg_fin = reg_vals[np.isfinite(reg_vals)]
        if reg_fin.size >= 20 and np.unique(reg_fin).size >= 2 and float(np.std(reg_fin)) > EPS:
            markov_col = "regime_id"
    if markov_col is None:
        markov_col = mv_cols[0]
    markov = markov_regimes(_finite_series(rt, markov_col))
    markov["source_column"] = _display(markov_col)
    spectral = spectral_tau(partial)
    l4: dict[str, Any] = {
        "markov": markov,
        "spectral": spectral,
        "anomalies": anomalies,
        "incidents": incidents,
        "pca_explained_variance": geom["evr"],
        "stratified_by_regime": bool(geom.get("stratified_by_regime")),
        "_geom": geom,
    }

    l5 = halves_drift(rt, mv_cols, real_ts)
    n_pids = rt.get_column("pid").n_unique() if "pid" in rt.columns else 1
    l5["restart"] = {"n_pids": int(n_pids), "pid_counts": {str(k): int(v) for k, v in rt.group_by("pid").len().iter_rows()} if "pid" in rt.columns else {"0": rt.height}}
    dag = empirical_dag(dag_vals, dag_names, lead, te_flows=te)
    conf = _synthesize_confounders(l1, l3, l4, l5)
    pid_deltas = _pid_delta_hygiene(rt, cols)
    summary = _build_summary(mv_names, cols_all, l3, l4, l5, dag, conf, rt.height, pid_filter)
    report: dict[str, Any] = {
        "schema_version": "v368-polars-eda-v1",
        "snapshot_sha256": snapshot_sha256,
        "runtime_rows": int(rt.height),
        "metric_columns": names,
        "metric_cols_total": len(cols_all),
        "metric_cols_used": len(cols),
        "pid_filter": pid_filter,
        "pid_deltas": pid_deltas,
        "layer1": l1,
        "layer2": l2,
        "layer3": l3,
        "layer4": l4,
        "layer5": l5,
        "causal_dag": dag,
        "confounders": conf,
        "summary": summary,
        "plots": [],
    }
    plot_paths = []
    if make_plots:
        report["plots"] = _render_plots(rt, l1, l2, l3, l4, l5, out, plots_subdir)
        plot_paths = [out / plots_subdir / p for p in report["plots"]]
    report["plots_dir"] = f"{out.name}/{plots_subdir}" if plots_subdir else out.name
    # One-body doctrine: in a DS run (standalone_dashboard=False) the engine emits
    # NOTHING but figures — no sibling dashboard/report/contract files. Those
    # artifacts exist only for standalone library use.
    dash: pathlib.Path | None = None
    if standalone_dashboard:
        dash = out / "sota_eda_dashboard.html"
        dash.write_text(_dashboard(report, plot_paths), encoding="utf-8")
    md: pathlib.Path | None = None
    contract_path: pathlib.Path | None = None
    if standalone_dashboard:
        md = out / "sota_eda_report.md"
        md.write_text(_markdown(report), encoding="utf-8")
        contract = {k: v for k, v in report.items() if k != "layer4"}
        contract["layer4"] = {k: v for k, v in l4.items() if k != "_geom"}
        contract_path = out / "eda_contract.json"
        contract_path.write_text(json.dumps(_jsonable(contract), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    report["dashboard_path"] = str(dash) if dash is not None else None
    report["report_md_path"] = str(md) if md is not None else None
    report["contract_path"] = str(contract_path) if contract_path is not None else None
    return report


def _read_frame(path: pathlib.Path) -> pl.DataFrame:
    """Read one lakehouse file (parquet/IPC), pyarrow stream fallback for WAL."""
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    try:
        return pl.read_ipc(path)
    except Exception as exc:  # noqa: BLE001 - IPC footer may be missing on WAL files
        import pyarrow as pa

        try:
            with path.open("rb") as fh:
                table = pa.ipc.open_stream(fh.read()).read_all()
        except Exception as exc2:  # noqa: BLE001 - second reader also failed
            raise RuntimeError(f"unreadable lakehouse file {path.name}: {exc2}") from exc
        return pl.from_arrow(table)


def load_runtime_frame(snapshot_dir: str | pathlib.Path) -> pl.DataFrame:
    """Concat every lakehouse file in a DS snapshot, preferring the state_ticks table."""
    root = pathlib.Path(snapshot_dir)
    if not root.exists():
        raise FileNotFoundError(f"snapshot dir missing: {root}")
    files = sorted(p for p in root.rglob("*") if p.suffix in (".arrows", ".arrow", ".ipc", ".parquet"))
    if not files:
        raise FileNotFoundError(f"no lakehouse files under {root}")
    preferred = [p for p in files if "state_ticks" in p.relative_to(root).as_posix()] or files
    frames = [f for f in (_read_frame(p) for p in preferred) if f.height > 0]
    if not frames:
        raise ValueError(f"all lakehouse files under {root} are empty")
    return pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]


def run_eda_stage(
    snapshot_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    snapshot_sha256: str | None = None,
    src_label: str = "telemetry",
    make_png: bool = True,
    min_pid_events: int = 50,
    frame: pl.DataFrame | None = None,
    standalone_dashboard: bool = True,
    plots_subdir: str = "plots",
    ops_rpc: pl.DataFrame | None = None,
    ops_sleep: pl.DataFrame | None = None,
    module_events: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """CLI stage: run the five-layer engine on the ONE snapshot frame.

    `frame` is the already-filtered state_ticks table carried by the DS bundle;
    passing it keeps EDA on the same rows as census/dependence instead of
    re-reading the snapshot through a second, divergent code path.
    `load_runtime_frame` remains the fallback for standalone/test use.
    """
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base: dict[str, Any] = {
        "status": "empty",
        "dashboard_path": None,
        "report_md_path": None,
        "contract_path": None,
        "snapshot_sha256": snapshot_sha256,
        "engine": "atlas_ds.eda_engine (Polars)",
        "frame_source": "bundle" if frame is not None else "snapshot_rglob",
    }
    if frame is not None:
        if frame.is_empty():
            return {**base, "reason": "ValueError: bundle frame is empty", "rows_loaded": 0}
    else:
        try:
            frame = load_runtime_frame(snapshot_dir)
        except (FileNotFoundError, ValueError) as exc:
            return {**base, "reason": f"{type(exc).__name__}: {exc}"}
    assert frame is not None  # narrowed by the branches above
    try:
        report = run_eda(
            frame,
            out,
            snapshot_sha256=snapshot_sha256 or "unknown",
            min_pid_events=min_pid_events,
            make_plots=make_png,
            standalone_dashboard=standalone_dashboard,
            plots_subdir=plots_subdir,
            ops_rpc=ops_rpc,
            ops_sleep=ops_sleep,
            module_events=module_events,
        )
    except ValueError as exc:
        return {**base, "reason": f"{type(exc).__name__}: {exc}", "rows_loaded": frame.height}
    return {
        **base,
        "status": "ok",
        "reason": None,
        "src_label": src_label,
        "rows_loaded": frame.height,
        "runtime_rows": report["runtime_rows"],
        "metric_cols_total": report.get("metric_cols_total"),
        "metric_cols_used": report.get("metric_cols_used"),
        "pid_filter": report.get("pid_filter"),
        "pid_deltas": report.get("pid_deltas"),
        "summary": report.get("summary"),
        "confounders": report.get("confounders"),
        "dashboard_path": report["dashboard_path"],
        "report_md_path": report["report_md_path"],
        "contract_path": report["contract_path"],
        "plots": report["plots"],
        "plots_dir": report.get("plots_dir"),
        "layers": ["layer1", "layer2", "layer3", "layer4", "layer5"],
        # One-body doctrine: the FULL EDA contract (all five layers, DAG,
        # confounders) lives inside ds_contract.json — no separate eda file.
        "full": _jsonable(
            {
                k: v for k, v in report.items() if k != "layer4"
            }
            | {"layer4": {k: v for k, v in (report.get("layer4") or {}).items() if k != "_geom"}}
        ),
    }

