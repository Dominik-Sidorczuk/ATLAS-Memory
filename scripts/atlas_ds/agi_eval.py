"""AGI L0-L5 Evaluator for ATLAS telemetry (JEPA, Calibration, System-2/Z3/OED, Dependence & Drift)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as scipy_stats
from sklearn.feature_selection import mutual_info_classif

from atlas_ds.stats_core import (
    adf_kpss_verdict,
    bh_fdr,
    binseg_changepoints,
    block_bootstrap_theil_sen,
    compute_vif,
    distance_correlation,
    dynamic_time_window_series,
    effective_sample_size,
    ledoit_wolf_partial_corr,
    lomb_scargle_periodogram,
    mcd_mahalanobis,
    psi,
    stratified_regime_sample,
    wasserstein1,
)

REGIME_NAMES: dict[int, str] = {
    0: "COLD_IDLE",
    1: "CRYSTALLIZED",
    2: "EXPLORING",
    3: "CRITICAL_PLASTICITY",
}

SOURCE_NAMES: dict[int, str] = {
    0: "unknown",
    1: "user_explicit",
    2: "agent_inference",
    3: "shadow_inference",
    4: "mnemosyne_ingest",
    5: "sleep_baking",
    6: "system",
}

OUTCOME_NAMES: dict[int, str] = {
    0: "unknown",
    1: "ok",
    2: "admitted",
    3: "skipped",
    4: "persisted",
    5: "blocked",
    6: "consolidated",
    7: "invalid",
    8: "error",
    9: "failed",
    10: "swallowed",
}


def _sf(val: Any, digits: int | None = None) -> float | None:
    """Convert numeric value to finite JSON-safe float or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _clean_json(obj: Any) -> Any:
    """Recursively sanitize nested structures for strict JSON serialization."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _sf(obj)
    if isinstance(obj, np.ndarray):
        return [_clean_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return str(obj)


def _finite_1d(df: pl.DataFrame, col: str) -> np.ndarray:
    """Extract finite float64 numpy array from a Polars column."""
    if df.height == 0 or col not in df.columns:
        return np.empty(0, dtype=np.float64)
    arr = df.get_column(col).cast(pl.Float64, strict=False).to_numpy()
    return arr[np.isfinite(arr)]


def _summary_stats(arr: np.ndarray) -> dict[str, Any]:
    """Compute basic finite summary statistics for a 1D array."""
    if arr.size == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "p50": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    return {
        "n": int(arr.size),
        "mean": _sf(np.mean(arr), 6),
        "std": _sf(np.std(arr), 6),
        "p50": _sf(np.percentile(arr, 50), 6),
        "p95": _sf(np.percentile(arr, 95), 6),
        "min": _sf(np.min(arr), 6),
        "max": _sf(np.max(arr), 6),
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """Compute Spearman rho and p-value safely for constant/small arrays."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if xv.size < 3 or np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return None, None
    res = scipy_stats.spearmanr(xv, yv)
    return _sf(res.statistic, 6), _sf(res.pvalue, 6)


def _compute_persistence_diffs(df: pl.DataFrame, dist_col: str = "jepa_cosine_dist") -> np.ndarray:
    """Compute lag-1 transition differences ordered by (pid, seq_id) or epoch_s."""
    sort_cols = [c for c in ("pid", "seq_id", "epoch_s") if c in df.columns]
    ordered = df.sort(sort_cols) if sort_cols else df
    if "pid" in ordered.columns:
        diffs: list[np.ndarray] = []
        for part in ordered.partition_by("pid", maintain_order=True):
            vals = part.get_column(dist_col).cast(pl.Float64, strict=False).to_numpy()
            vals = vals[np.isfinite(vals)]
            if vals.size >= 2:
                diffs.append(np.abs(np.diff(vals)))
        return np.concatenate(diffs) if diffs else np.empty(0, dtype=np.float64)
    vals = ordered.get_column(dist_col).cast(pl.Float64, strict=False).to_numpy()
    vals = vals[np.isfinite(vals)]
    return np.abs(np.diff(vals)) if vals.size >= 2 else np.empty(0, dtype=np.float64)


def evaluate_jepa_world_model(
    state_ticks: pl.DataFrame,
    ops_write: pl.DataFrame,
) -> dict[str, Any]:
    """Evaluate L1-JEPA world-model predictive alignment (cos = 1 - dist), lag-1 stability MAE & quality floor."""
    if state_ticks.height == 0 or "jepa_cosine_dist" not in state_ticks.columns:
        return {
            "status": "NO_DATA",
            "n": 0,
            "n_raw": int(state_ticks.height),
            "mean_cos": None,
            "std_cos": None,
            "median_cos": None,
            "p10_cos": None,
            "p90_cos": None,
            "mean_dist": None,
            "mean_divergence": None,
            "dist_lag1_mae": None,
            "persistence_mae_dist": None,
            "quality_floor": 0.60,
            "beats_quality_floor": None,
            "margin_over_floor": None,
            "by_regime": {},
            "by_source": {},
        }

    dist_expr = pl.col("jepa_cosine_dist").cast(pl.Float64, strict=False)
    finite_df = state_ticks.filter(dist_expr.is_finite())
    n_raw = finite_df.height
    if n_raw == 0:
        return {
            "status": "NO_DATA",
            "n": 0,
            "n_raw": 0,
            "mean_cos": None,
            "std_cos": None,
            "median_cos": None,
            "p10_cos": None,
            "p90_cos": None,
            "mean_dist": None,
            "mean_divergence": None,
            "dist_lag1_mae": None,
            "persistence_mae_dist": None,
            "quality_floor": 0.60,
            "beats_quality_floor": None,
            "margin_over_floor": None,
            "by_regime": {},
            "by_source": {},
        }

    # Skip boot/padding zero rows when real JEPA transitions exist
    if "jepa_divergence" in finite_df.columns:
        div_expr = pl.col("jepa_divergence").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        active_df = finite_df.filter((dist_expr > 0.0) | (div_expr > 0.0))
    else:
        active_df = finite_df.filter(dist_expr > 0.0)
    eval_df = active_df if active_df.height > 0 else finite_df

    dist = eval_df.get_column("jepa_cosine_dist").cast(pl.Float64, strict=False).to_numpy()
    # STRICT SIGN GUARD: jepa_cosine_dist = 1 - cosine_similarity
    cos = np.clip(1.0 - dist, -1.0, 1.0)
    n = int(cos.size)
    mean_cos = float(np.mean(cos))

    div_arr = _finite_1d(eval_df, "jepa_divergence")
    mean_div = _sf(np.mean(div_arr), 6) if div_arr.size > 0 else None

    pers_diffs = _compute_persistence_diffs(eval_df, "jepa_cosine_dist")
    dist_lag1_mae = float(np.mean(pers_diffs)) if pers_diffs.size > 0 else None

    if mean_cos < 0.0 or (n >= 10 and mean_cos < 0.45):
        status = "FAIL"
    elif mean_cos < 0.65:
        status = "WARN"
    else:
        status = "PASS"

    by_regime: dict[str, dict[str, Any]] = {}
    if "regime_id" in eval_df.columns:
        for rid_val, grp in eval_df.group_by("regime_id", maintain_order=True):
            rid = int(rid_val[0]) if rid_val[0] is not None else -1
            g_dist = grp.get_column("jepa_cosine_dist").cast(pl.Float64, strict=False).to_numpy()
            g_dist = g_dist[np.isfinite(g_dist)]
            if g_dist.size == 0:
                continue
            g_cos = np.clip(1.0 - g_dist, -1.0, 1.0)
            name = REGIME_NAMES.get(rid, f"regime_{rid}")
            by_regime[name] = {
                "regime_id": rid,
                "n": int(g_cos.size),
                "mean_cos": _sf(np.mean(g_cos), 6),
                "std_cos": _sf(np.std(g_cos), 6),
                "mean_dist": _sf(np.mean(g_dist), 6),
            }

    by_source: dict[str, dict[str, Any]] = {}
    if (
        ops_write.height > 0
        and {"pid", "seq_id"}.issubset(eval_df.columns)
        and {"pid", "seq_id", "source"}.issubset(ops_write.columns)
    ):
        writes_keyed = (
            ops_write.select(["pid", "seq_id", "source"])
            .unique(subset=["pid", "seq_id"], keep="last")
        )
        joined = eval_df.join(writes_keyed, on=["pid", "seq_id"], how="left")
        for src_val, grp in joined.group_by("source", maintain_order=True):
            raw_src = src_val[0]
            if raw_src is None:
                src_name = "unmatched"
                src_id = -1
            else:
                src_id = int(raw_src)
                src_name = SOURCE_NAMES.get(src_id, f"source_{src_id}")
            g_dist = grp.get_column("jepa_cosine_dist").cast(pl.Float64, strict=False).to_numpy()
            g_dist = g_dist[np.isfinite(g_dist)]
            if g_dist.size == 0:
                continue
            g_cos = np.clip(1.0 - g_dist, -1.0, 1.0)
            by_source[src_name] = {
                "source_id": src_id,
                "n": int(g_cos.size),
                "mean_cos": _sf(np.mean(g_cos), 6),
                "mean_dist": _sf(np.mean(g_dist), 6),
            }

    return _clean_json(
        {
            "status": status,
            "n": n,
            "n_raw": int(n_raw),
            "filtered_zero_boot_rows": int(n_raw - n),
            "mean_cos": round(mean_cos, 6),
            "std_cos": round(float(np.std(cos)), 6),
            "median_cos": round(float(np.median(cos)), 6),
            "p10_cos": round(float(np.percentile(cos, 10)), 6),
            "p90_cos": round(float(np.percentile(cos, 90)), 6),
            "mean_dist": round(float(np.mean(dist)), 6),
            "mean_divergence": mean_div,
            "dist_lag1_mae": _sf(dist_lag1_mae, 6),
            "persistence_mae_dist": _sf(dist_lag1_mae, 6),
            "quality_floor": 0.60,
            "beats_quality_floor": bool(mean_cos >= 0.60),
            "margin_over_floor": round(mean_cos - 0.60, 6),
            "by_regime": by_regime,
            "by_source": by_source,
        }
    )


def _compute_uncertainty_simplex(state_ticks: pl.DataFrame) -> dict[str, Any]:
    """Compute mean uncertainty magnitudes and normalized simplex shares (aleatoric/epistemic/contradiction)."""
    cols = ("u_alea_nats", "u_epist_nats", "u_contra_nats")
    if state_ticks.height == 0 or not all(c in state_ticks.columns for c in cols):
        return {
            "n": 0,
            "mean_u_alea_nats": None,
            "mean_u_epist_nats": None,
            "mean_u_contra_nats": None,
            "total_uncertainty_nats": None,
            "simplex_shares": None,
        }

    mat = (
        state_ticks.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
        .to_numpy()
    )
    finite_mask = np.all(np.isfinite(mat), axis=1)
    mat = mat[finite_mask]
    if mat.shape[0] == 0:
        return {
            "n": 0,
            "mean_u_alea_nats": None,
            "mean_u_epist_nats": None,
            "mean_u_contra_nats": None,
            "total_uncertainty_nats": None,
            "simplex_shares": None,
        }

    mat = np.maximum(mat, 0.0)
    nonzero_mask = np.sum(mat, axis=1) > 0.0
    if np.any(nonzero_mask):
        mat = mat[nonzero_mask]

    means = np.mean(mat, axis=0)
    total = float(np.sum(means))
    if total > 1e-12:
        s_alea = float(means[0] / total)
        s_epist = float(means[1] / total)
        s_contra = max(0.0, 1.0 - s_alea - s_epist)
    else:
        s_alea = s_epist = s_contra = 1.0 / 3.0

    return {
        "n": int(mat.shape[0]),
        "mean_u_alea_nats": _sf(means[0], 6),
        "mean_u_epist_nats": _sf(means[1], 6),
        "mean_u_contra_nats": _sf(means[2], 6),
        "total_uncertainty_nats": _sf(total, 6),
        "simplex_shares": {
            "aleatoric": _sf(s_alea, 6),
            "epistemic": _sf(s_epist, 6),
            "contradiction": _sf(s_contra, 6),
        },
    }


def evaluate_calibration_and_gate(
    ops_recall: pl.DataFrame,
    state_ticks: pl.DataFrame,
    *,
    ops_rpc: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate gate admission calibration (ECE, Brier, Log-Loss), conformal coverage, MI & uncertainty simplex."""
    simplex = _compute_uncertainty_simplex(state_ticks)

    req_cols = {"outcome", "gate_top_score", "gate_threshold"}
    if ops_recall.height == 0 or not req_cols.issubset(ops_recall.columns):
        return _clean_json(
            {
                "status": "NO_DATA",
                "n_total_recall": int(ops_recall.height),
                "n_eval": 0,
                "admission_rate": None,
                "ece": None,
                "brier_score": None,
                "log_loss": None,
                "conformal_coverage": None,
                "conformal_target": 0.90,
                "conformal_gap": None,
                "gate_mi_nats": None,
                "gate_mi_estimator": "mutual_info_classif_discrete",
                "reliability_bins": [],
                "gate_consistency": {"n_eval": 0, "ece": None, "brier_score": None, "log_loss": None, "conformal_coverage": None},
                "external_truth": {"available": False, "reason": "no_ops_recall_rows", "n": 0, "ece": None, "brier_score": None},
                "uncertainty_simplex": simplex,
                "simplex_shares": simplex.get("simplex_shares"),
            }
        )

    scored_df = ops_recall.filter(
        pl.col("outcome").is_in([2, 3])
        & pl.col("gate_top_score").cast(pl.Float64, strict=False).is_finite()
        & (pl.col("gate_top_score").cast(pl.Float64, strict=False) >= 0.0)
    )
    n_eval = scored_df.height
    if n_eval == 0:
        return _clean_json(
            {
                "status": "NO_DATA",
                "n_total_recall": int(ops_recall.height),
                "n_eval": 0,
                "admission_rate": None,
                "ece": None,
                "brier_score": None,
                "log_loss": None,
                "conformal_coverage": None,
                "conformal_target": 0.90,
                "conformal_gap": None,
                "gate_mi_nats": None,
                "gate_mi_estimator": "mutual_info_classif_discrete",
                "reliability_bins": [],
                "gate_consistency": {"n_eval": 0, "ece": None, "brier_score": None, "log_loss": None, "conformal_coverage": None},
                "external_truth": {"available": False, "reason": "no_scored_rows", "n": 0, "ece": None, "brier_score": None},
                "uncertainty_simplex": simplex,
                "simplex_shares": simplex.get("simplex_shares"),
            }
        )

    outcome = scored_df.get_column("outcome").to_numpy()
    raw_score = scored_df.get_column("gate_top_score").cast(pl.Float64, strict=False).to_numpy()
    thr_arr = scored_df.get_column("gate_threshold").cast(pl.Float64, strict=False).to_numpy()

    y = (outcome == 2).astype(np.float64)
    p_hat = np.clip(raw_score, 0.0, 1.0)
    admission_rate = float(np.mean(y))

    edges = np.linspace(0.0, 1.0, 11)
    bins_out: list[dict[str, Any]] = []
    ece = 0.0
    for idx in range(10):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx < 9:
            mask = (p_hat >= lo) & (p_hat < hi)
        else:
            mask = (p_hat >= lo) & (p_hat <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_conf = float(np.mean(p_hat[mask]))
            emp_acc = float(np.mean(y[mask]))
            gap = abs(emp_acc - mean_conf)
            ece += (cnt / n_eval) * gap
            bins_out.append(
                {
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "count": cnt,
                    "mean_conf": round(mean_conf, 6),
                    "empirical_acc": round(emp_acc, 6),
                    "abs_gap": round(gap, 6),
                }
            )
        else:
            bins_out.append(
                {
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "count": 0,
                    "mean_conf": None,
                    "empirical_acc": None,
                    "abs_gap": None,
                }
            )

    brier_score = float(np.mean((p_hat - y) ** 2))
    p_clip = np.clip(p_hat, 1e-6, 1.0 - 1e-6)
    log_loss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    thr_mask = np.isfinite(thr_arr)
    if np.any(thr_mask):
        y_t = y[thr_mask]
        s_t = p_hat[thr_mask]
        t_t = thr_arr[thr_mask]
        covered = ((y_t == 1.0) & (s_t >= t_t)) | ((y_t == 0.0) & (s_t < t_t))
        conformal_cov = float(np.mean(covered))
        conformal_gap = conformal_cov - 0.90
    else:
        conformal_cov = None
        conformal_gap = None

    if n_eval >= 10 and np.std(p_hat) > 1e-12 and np.std(y) > 1e-12:
        n_nb = min(5, max(1, min(int(np.sum(y == 0.0)), int(np.sum(y == 1.0)))))
        mi_arr = mutual_info_classif(
            p_hat.reshape(-1, 1),
            y.astype(np.int64),
            n_neighbors=max(1, min(n_nb, n_eval - 1)),
            random_state=0,
        )
        gate_mi = _sf(float(mi_arr[0]), 6)
    elif n_eval >= 10:
        gate_mi = 0.0
    else:
        gate_mi = None

    external_truth: dict[str, Any] = {
        "available": False,
        "reason": "no_external_label_column",
        "n": 0,
        "ece": None,
        "brier_score": None,
    }
    ext_vals: np.ndarray | None = None
    ext_source = "external_label"
    rpc_error_skipped = 0
    if "external_label" in scored_df.columns:
        ext_vals = scored_df.get_column("external_label").cast(pl.Float64, strict=False).to_numpy()
    elif ops_rpc is not None and ops_rpc.height > 0 and {"cid", "method"}.issubset(ops_rpc.columns) and "cid" in scored_df.columns:
        fb = ops_rpc.filter(
            pl.col("method").cast(pl.String, strict=False).str.to_lowercase().is_in(["task_feedback", "record_action_outcome"])
            & pl.col("cid").is_not_null()
        )
        if fb.height > 0:
            fb_map: dict[str, float] = {}
            for row in fb.to_dicts():
                cid_k = str(row.get("cid") or "")
                if not cid_k:
                    continue
                out_v = row.get("outcome")
                st_v = str(row.get("status") or "").strip().lower()
                # RPC transport/handler errors (status='error' or outcome=8) are RPC failures, NOT negative memory feedback
                if st_v == "error" or (out_v is not None and isinstance(out_v, (int, float)) and int(out_v) == 8):
                    rpc_error_skipped += 1
                    continue
                if out_v is not None and isinstance(out_v, (int, float)):
                    fb_map[cid_k] = 1.0 if int(out_v) in (1, 2, 4, 6) else 0.0
                elif st_v in ("ok", "success", "succeeded", "admitted", "persisted"):
                    fb_map[cid_k] = 1.0
                elif st_v in ("failed", "denied", "blocked", "invalid"):
                    fb_map[cid_k] = 0.0
            if fb_map:
                ext_vals = np.array(
                    [fb_map.get(str(c), float("nan")) for c in scored_df.get_column("cid").cast(pl.String, strict=False).to_list()],
                    dtype=np.float64,
                )
                ext_source = "ops_rpc_feedback"

    if ext_vals is not None:
        ext_mask = np.isfinite(ext_vals)
        if np.any(ext_mask):
            ext_y = (ext_vals[ext_mask] > 0.5).astype(np.float64)
            ext_p = p_hat[ext_mask]
            ext_brier = float(np.mean((ext_p - ext_y) ** 2))
            ext_ece = 0.0
            for idx in range(10):
                lo, hi = float(edges[idx]), float(edges[idx + 1])
                bmask = (ext_p >= lo) & (ext_p <= hi if idx == 9 else ext_p < hi)
                cnt = int(np.sum(bmask))
                if cnt > 0:
                    ext_ece += (cnt / float(ext_y.size)) * abs(float(np.mean(ext_y[bmask])) - float(np.mean(ext_p[bmask])))
            external_truth = {
                "available": True,
                "source": ext_source,
                "n": int(ext_y.size),
                "rpc_error_skipped": int(rpc_error_skipped),
                "ece": round(ext_ece, 6),
                "brier_score": round(ext_brier, 6),
            }
    elif rpc_error_skipped > 0:
        external_truth["rpc_error_skipped"] = int(rpc_error_skipped)

    if ece > 0.25 or brier_score > 0.30 or (conformal_cov is not None and conformal_cov < 0.70):
        status = "FAIL"
    elif ece > 0.12 or brier_score > 0.20 or (conformal_cov is not None and conformal_cov < 0.85):
        status = "WARN"
    else:
        status = "PASS"

    gate_consistency = {
        "n_eval": int(n_eval),
        "n_admitted": int(np.sum(y == 1.0)),
        "n_skipped": int(np.sum(y == 0.0)),
        "admission_rate": round(admission_rate, 6),
        "ece": round(ece, 6),
        "brier_score": round(brier_score, 6),
        "log_loss": round(log_loss, 6),
        "conformal_coverage": _sf(conformal_cov, 6),
        "conformal_target": 0.90,
        "conformal_gap": _sf(conformal_gap, 6),
        "gate_mi_nats": gate_mi,
        "gate_mi_estimator": "mutual_info_classif_discrete",
        "reliability_bins": bins_out,
    }

    return _clean_json(
        {
            "status": status,
            "n_total_recall": int(ops_recall.height),
            "n_eval": int(n_eval),
            "n_admitted": int(np.sum(y == 1.0)),
            "n_skipped": int(np.sum(y == 0.0)),
            "admission_rate": round(admission_rate, 6),
            "ece": round(ece, 6),
            "brier_score": round(brier_score, 6),
            "log_loss": round(log_loss, 6),
            "conformal_coverage": _sf(conformal_cov, 6),
            "conformal_target": 0.90,
            "conformal_gap": _sf(conformal_gap, 6),
            "gate_mi_nats": gate_mi,
            "gate_mi_estimator": "mutual_info_classif_discrete",
            "mean_gate_threshold": _sf(np.mean(thr_arr[thr_mask]), 6) if np.any(thr_mask) else None,
            "reliability_bins": bins_out,
            "gate_consistency": gate_consistency,
            "external_truth": external_truth,
            "uncertainty_simplex": simplex,
            "simplex_shares": simplex.get("simplex_shares"),
        }
    )


def _gaussian_total_correlation(corr: np.ndarray) -> float:
    """Compute Gaussian Total Correlation TC = -0.5 * log det(R) with tiny ridge."""
    p = corr.shape[0]
    if p < 2:
        return 0.0
    eps = 1e-5
    reg = (1.0 - eps) * corr + eps * np.eye(p, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(reg)
    if sign <= 0 or not math.isfinite(logdet):
        return 0.0
    return max(0.0, float(-0.5 * logdet))


def _compute_channel_o_information(ops_recall: pl.DataFrame) -> dict[str, Any]:
    """Compute Gaussian O-Information Omega over retrieval channels (ch_kv, ch_vec, ch_graph, ch_hot)."""
    ch_cols = ["ch_kv", "ch_vec", "ch_graph", "ch_hot"]
    if ops_recall.height < 8 or not all(c in ops_recall.columns for c in ch_cols):
        return {
            "o_information_nats": None,
            "total_correlation_nats": None,
            "active_channels": [],
            "regime": "insufficient_data",
        }

    mat = (
        ops_recall.select([pl.col(c).cast(pl.Float64, strict=False) for c in ch_cols])
        .to_numpy()
    )
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    if mat.shape[0] < 8:
        return {
            "o_information_nats": None,
            "total_correlation_nats": None,
            "active_channels": [],
            "regime": "insufficient_data",
        }

    stds = np.std(mat, axis=0)
    active_idx = [i for i, s in enumerate(stds) if s > 1e-12]
    active_cols = [ch_cols[i] for i in active_idx]
    if len(active_idx) < 3:
        return {
            "o_information_nats": None,
            "total_correlation_nats": None,
            "active_channels": active_cols,
            "regime": "insufficient_active_channels",
        }

    sub = mat[:, active_idx]
    corr = np.corrcoef(sub, rowvar=False)
    if not np.all(np.isfinite(corr)):
        return {
            "o_information_nats": None,
            "total_correlation_nats": None,
            "active_channels": active_cols,
            "regime": "degenerate_correlation",
        }

    k = len(active_idx)
    tc_all = _gaussian_total_correlation(corr)
    tc_leave_one = 0.0
    for i in range(k):
        keep = [j for j in range(k) if j != i]
        tc_leave_one += _gaussian_total_correlation(corr[np.ix_(keep, keep)])

    omega = (k - 2) * tc_all - tc_leave_one
    if omega > 1e-3:
        regime = "redundancy_dominated"
    elif omega < -1e-3:
        regime = "synergy_dominated"
    else:
        regime = "balanced"

    return {
        "o_information_nats": _sf(omega, 6),
        "total_correlation_nats": _sf(tc_all, 6),
        "active_channels": active_cols,
        "regime": regime,
    }


def evaluate_system2_z3_oed(
    ops_recall: pl.DataFrame,
    ops_write: pl.DataFrame,
    ops_system2: pl.DataFrame,
    state_ticks: pl.DataFrame,
) -> dict[str, Any]:
    """Evaluate L2 VoC curve, channel O-Information, Z3/OED write arbitration, System-2 counterfactuals & cache inversion."""
    # 1. L2 VoC curve: join ops_recall + state_ticks on (pid, seq_id)
    voc_section: dict[str, Any] = {
        "n_joined": 0,
        "spearman_rho": None,
        "spearman_p": None,
        "dcor": None,
        "bins": [],
    }
    if (
        ops_recall.height > 0
        and state_ticks.height > 0
        and {"pid", "seq_id", "mcts_simulations"}.issubset(ops_recall.columns)
        and {"pid", "seq_id", "u_epist_nats", "u_contra_nats"}.issubset(state_ticks.columns)
    ):
        ticks_keyed = (
            state_ticks.select(["pid", "seq_id", "u_epist_nats", "u_contra_nats"])
            .unique(subset=["pid", "seq_id"], keep="last")
        )
        joined = ops_recall.select(["pid", "seq_id", "mcts_simulations"]).join(
            ticks_keyed, on=["pid", "seq_id"], how="inner"
        )
        if joined.height > 0:
            u_ep = joined.get_column("u_epist_nats").cast(pl.Float64, strict=False).to_numpy()
            u_co = joined.get_column("u_contra_nats").cast(pl.Float64, strict=False).to_numpy()
            mcts = joined.get_column("mcts_simulations").cast(pl.Float64, strict=False).to_numpy()
            u_tot = u_ep + u_co
            mask = np.isfinite(u_tot) & np.isfinite(mcts)
            u_tot = u_tot[mask]
            mcts = mcts[mask]
            rho, pval = _safe_spearman(u_tot, mcts)
            dcor_val = _sf(distance_correlation(u_tot, mcts), 6) if u_tot.size >= 6 else None
            bins_voc: list[dict[str, Any]] = []
            if u_tot.size >= 4:
                q_edges = np.quantile(u_tot, [0.0, 0.25, 0.5, 0.75, 1.0])
                for b_idx in range(4):
                    lo, hi = float(q_edges[b_idx]), float(q_edges[b_idx + 1])
                    if b_idx < 3:
                        bmask = (u_tot >= lo) & (u_tot < hi)
                    else:
                        bmask = (u_tot >= lo) & (u_tot <= hi)
                    if np.any(bmask):
                        bins_voc.append(
                            {
                                "bin": b_idx,
                                "u_min": round(lo, 6),
                                "u_max": round(hi, 6),
                                "n": int(np.sum(bmask)),
                                "mean_u": round(float(np.mean(u_tot[bmask])), 6),
                                "mean_mcts_simulations": round(float(np.mean(mcts[bmask])), 6),
                            }
                        )
            voc_section = {
                "n_joined": int(u_tot.size),
                "spearman_rho": rho,
                "spearman_p": pval,
                "dcor": dcor_val,
                "bins": bins_voc,
            }

    # 2. O-Information over recall channels
    o_info = _compute_channel_o_information(ops_recall)

    # 3. OED & Z3 from ops_write
    oed_red = _finite_1d(ops_write, "oed_entropy_reduction")
    oed_front = _finite_1d(ops_write, "oed_frontier_closed")
    smt_unsat = _finite_1d(ops_write, "smt_unsat_triggered")
    arb_ms = _finite_1d(ops_write, "span_arbitrate_ms")
    n_write = int(ops_write.height)

    oed_closure_ratio = (
        float(np.mean(oed_front > 0.0)) if oed_front.size > 0 else None
    )
    smt_unsat_count = int(np.sum(smt_unsat > 0.0)) if smt_unsat.size > 0 else 0
    smt_unsat_rate = (
        float(np.mean(smt_unsat > 0.0)) if smt_unsat.size > 0 else None
    )

    oed_z3_section = {
        "n_write": n_write,
        "oed_entropy_reduction_mean": _sf(np.mean(oed_red), 6) if oed_red.size > 0 else None,
        "oed_entropy_reduction_sum": _sf(np.sum(oed_red), 6) if oed_red.size > 0 else None,
        "oed_frontier_closed_sum": int(np.sum(oed_front)) if oed_front.size > 0 else 0,
        "oed_closure_ratio": _sf(oed_closure_ratio, 6),
        "smt_unsat_triggered_count": smt_unsat_count,
        "smt_unsat_rate": _sf(smt_unsat_rate, 6),
        "span_arbitrate_ms": _summary_stats(arb_ms),
    }

    # 4. System-2 counterfactuals (ops_system2)
    sys2_section: dict[str, Any] = {
        "n_system2": int(ops_system2.height),
        "do_calculus_ate": _summary_stats(_finite_1d(ops_system2, "do_calculus_ate")),
        "do_calculus_confounding_shift": _summary_stats(
            _finite_1d(ops_system2, "do_calculus_confounding_shift")
        ),
        "counterfactual_s3_shift": _summary_stats(
            _finite_1d(ops_system2, "counterfactual_s3_shift")
        ),
        "what_if_latency_ms": _summary_stats(_finite_1d(ops_system2, "what_if_latency_ms")),
        "expected_free_energy_G": _summary_stats(_finite_1d(ops_system2, "expected_free_energy_G")),
        "hazard_cost": _summary_stats(_finite_1d(ops_system2, "hazard_cost")),
        "mcts_simulations": _summary_stats(_finite_1d(ops_system2, "mcts_simulations")),
    }

    # 5. Cache-Hit vs Cache-Miss detector on ops_recall
    cache_section: dict[str, Any] = {
        "cache_hit_n": 0,
        "cache_miss_n": 0,
        "cache_hit_p50_ms": None,
        "cache_miss_p50_ms": None,
        "span_gather_hit_p50_ms": None,
        "span_gather_miss_p50_ms": None,
        "span_onnx_q_hit_p50_ms": None,
        "span_onnx_q_miss_p50_ms": None,
        "cache_hit_inversion": False,
    }
    if ops_recall.height > 0 and {"onnx_q_cache_hit", "latency_ms"}.issubset(ops_recall.columns):
        hits = ops_recall.filter(pl.col("onnx_q_cache_hit") == True)  # noqa: E712
        misses = ops_recall.filter(pl.col("onnx_q_cache_hit") == False)  # noqa: E712
        hit_lat = _finite_1d(hits, "latency_ms")
        miss_lat = _finite_1d(misses, "latency_ms")
        hit_gather = _finite_1d(hits, "span_gather_ms")
        miss_gather = _finite_1d(misses, "span_gather_ms")
        hit_onnx = _finite_1d(hits, "span_onnx_q_ms")
        miss_onnx = _finite_1d(misses, "span_onnx_q_ms")

        hit_p50 = float(np.percentile(hit_lat, 50)) if hit_lat.size > 0 else None
        miss_p50 = float(np.percentile(miss_lat, 50)) if miss_lat.size > 0 else None
        inversion = bool(
            hit_lat.size >= 3
            and miss_lat.size >= 3
            and hit_p50 is not None
            and miss_p50 is not None
            and hit_p50 > miss_p50 * 1.15
        )
        cache_section = {
            "cache_hit_n": int(hit_lat.size),
            "cache_miss_n": int(miss_lat.size),
            "cache_hit_p50_ms": _sf(hit_p50, 6),
            "cache_miss_p50_ms": _sf(miss_p50, 6),
            "span_gather_hit_p50_ms": _sf(np.percentile(hit_gather, 50), 6) if hit_gather.size > 0 else None,
            "span_gather_miss_p50_ms": _sf(np.percentile(miss_gather, 50), 6) if miss_gather.size > 0 else None,
            "span_onnx_q_hit_p50_ms": _sf(np.percentile(hit_onnx, 50), 6) if hit_onnx.size > 0 else None,
            "span_onnx_q_miss_p50_ms": _sf(np.percentile(miss_onnx, 50), 6) if miss_onnx.size > 0 else None,
            "cache_hit_inversion": inversion,
        }

    smt_rate_val = oed_z3_section["smt_unsat_rate"]
    if cache_section["cache_hit_inversion"] or (smt_rate_val is not None and smt_rate_val >= 0.10):
        status = "FAIL"
    elif smt_rate_val is not None and smt_rate_val >= 0.03:
        status = "WARN"
    elif ops_recall.height == 0 and n_write == 0 and ops_system2.height == 0:
        status = "NO_DATA"
    else:
        status = "PASS"

    return _clean_json(
        {
            "status": status,
            "voc_curve": voc_section,
            "o_information": o_info,
            "oed_z3": oed_z3_section,
            "system2": sys2_section,
            "cache_detector": cache_section,
            # Convenience top-level KPIs for downstream contract diffing
            "cache_hit_p50_ms": cache_section["cache_hit_p50_ms"],
            "cache_miss_p50_ms": cache_section["cache_miss_p50_ms"],
            "cache_hit_inversion": cache_section["cache_hit_inversion"],
            "oed_closure_ratio": oed_z3_section["oed_closure_ratio"],
            "oed_entropy_reduction_mean": oed_z3_section["oed_entropy_reduction_mean"],
            "smt_unsat_triggered_count": smt_unsat_count,
            "smt_unsat_rate": smt_rate_val,
        }
    )


def _marchenko_pastur_analysis(X_active: np.ndarray, active_cols: list[str]) -> dict[str, Any]:
    """Compute PCA eigenvalues on standardized matrix and compare against Marchenko-Pastur bulk edge."""
    n, p = X_active.shape
    if n < 5 or p < 2:
        return {
            "n": int(n),
            "p": int(p),
            "cols": active_cols,
            "lambda_plus": None,
            "lambda_minus": None,
            "eigenvalues": [],
            "n_signal_modes": 0,
        }
    means = np.mean(X_active, axis=0)
    stds = np.std(X_active, axis=0)
    valid = stds > 1e-12
    if int(np.sum(valid)) < 2:
        return {
            "n": int(n),
            "p": int(np.sum(valid)),
            "cols": [c for c, ok in zip(active_cols, valid, strict=True) if ok],
            "lambda_plus": None,
            "lambda_minus": None,
            "eigenvalues": [],
            "n_signal_modes": 0,
        }
    X_std = (X_active[:, valid] - means[valid]) / stds[valid]
    p_eff = X_std.shape[1]
    corr = np.corrcoef(X_std, rowvar=False)
    eigvals = np.sort(np.linalg.eigvalsh(corr))[::-1]
    q = p_eff / float(n)
    lambda_plus = float((1.0 + math.sqrt(q)) ** 2)
    lambda_minus = float(max(0.0, 1.0 - math.sqrt(q)) ** 2)
    n_signal = int(np.sum(eigvals > lambda_plus))
    return {
        "n": int(n),
        "p": int(p_eff),
        "cols": [c for c, ok in zip(active_cols, valid, strict=True) if ok],
        "lambda_plus": round(lambda_plus, 6),
        "lambda_minus": round(lambda_minus, 6),
        "eigenvalues": [_sf(v, 6) for v in eigvals],
        "n_signal_modes": n_signal,
    }


def _compute_split_and_pid_drift(state_ticks: pl.DataFrame, col: str) -> dict[str, Any]:
    """Compute split-half and cross-PID Wasserstein-1 and PSI drift on a tick column."""
    if state_ticks.height == 0 or col not in state_ticks.columns:
        return {"split_half": None, "cross_pid": None}

    sort_cols = [c for c in ("epoch_s", "seq_id") if c in state_ticks.columns]
    ordered = state_ticks.sort(sort_cols) if sort_cols else state_ticks
    vals = ordered.get_column(col).cast(pl.Float64, strict=False).to_numpy()
    vals = vals[np.isfinite(vals)]

    split_half: dict[str, Any] | None = None
    if vals.size >= 12:
        mid = vals.size // 2
        a, b = vals[:mid], vals[mid:]
        split_half = {
            "n_first": int(a.size),
            "n_second": int(b.size),
            "wasserstein1": _sf(wasserstein1(a, b), 6),
            "psi": _sf(psi(a, b, bins=10), 6),
        }

    cross_pid: dict[str, Any] | None = None
    if "pid" in ordered.columns:
        pid_arrays: list[tuple[int, np.ndarray]] = []
        for pid_val, grp in ordered.group_by("pid", maintain_order=True):
            arr = grp.get_column(col).cast(pl.Float64, strict=False).to_numpy()
            arr = arr[np.isfinite(arr)]
            if arr.size >= 10 and pid_val[0] is not None:
                pid_arrays.append((int(pid_val[0]), arr))
        pid_arrays.sort(key=lambda item: item[1].size, reverse=True)
        if len(pid_arrays) >= 2:
            p0, a0 = pid_arrays[0]
            p1, a1 = pid_arrays[1]
            cross_pid = {
                "pid_a": p0,
                "pid_b": p1,
                "n_a": int(a0.size),
                "n_b": int(a1.size),
                "wasserstein1": _sf(wasserstein1(a0, a1), 6),
                "psi": _sf(psi(a0, a1, bins=10), 6),
            }

    return {"split_half": split_half, "cross_pid": cross_pid}


# V365: port of the unique HEXAD analysis from the retired scripts/cognitive_data_science_discovery.py.
# Mnemosyne record census stays in atlas_ds/cross_telemetry.py (different concern, different source).
_HEXAD_COLUMNS = (
    "stiefel_evr_gain",
    "stiefel_ortho_err",
    "hierarchy_coherence_l0_l1",
    "hierarchy_coherence_l1_l2",
)


def _hexad_column(tables: dict[str, pl.DataFrame], *cols: str) -> pl.Series | None:
    for col in cols:
        for df in tables.values():
            if col in df.columns:
                series = df[col].drop_nulls()
                if series.len() > 0:
                    return series
    return None


def hexad_pillars_telemetry(bundle: Any) -> dict[str, Any]:
    """HEXAD pillar telemetry: Stiefel projection, hierarchy coherence, NOTEARS sleep, MCTS G."""
    tables = bundle.tables()
    out: dict[str, Any] = {}
    stiefel_gain = _hexad_column(tables, "stiefel_evr_gain")
    if stiefel_gain is not None:
        out["stiefel_mean_devr"] = round(float(stiefel_gain.cast(pl.Float64).mean()), 6)
    ortho = _hexad_column(tables, "stiefel_ortho_err")
    if ortho is not None:
        out["stiefel_max_ortho_err"] = float(ortho.cast(pl.Float64).max())
    coh_l0 = _hexad_column(tables, "coh_l0_l1", "hierarchy_coherence_l0_l1")
    if coh_l0 is not None:
        out["coh_l0_l1_mean"] = round(float(coh_l0.cast(pl.Float64).mean()), 4)
    coh_l1 = _hexad_column(tables, "coh_l1_l2", "hierarchy_coherence_l1_l2")
    if coh_l1 is not None:
        out["coh_l1_l2_mean"] = round(float(coh_l1.cast(pl.Float64).mean()), 4)

    sleep = tables.get("ops_sleep")
    if sleep is not None and sleep.height > 0:
        out["sleep_count"] = int(sleep.height)
        for cols_cand, key, agg in (
            (("notears_edges", "notears_edges_discovered"), "notears_edges_total", "sum"),
            (("notears_frobenius_norm",), "notears_frobenius_mean", "mean"),
            (("notears_h", "notears_acyclicity_h"), "notears_max_h", "max"),
        ):
            col = next((c for c in cols_cand if c in sleep.columns), None)
            if col is None:
                continue
            series = sleep[col].cast(pl.Float64, strict=False).drop_nulls()
            if not series.len():
                continue
            if agg == "sum":
                out[key] = int(series.sum())
            elif agg == "mean":
                out[key] = round(float(series.mean()), 4)
            else:
                out[key] = float(series.max())

    sys2 = tables.get("ops_system2")
    if sys2 is not None and sys2.height > 0 and "expected_free_energy_G" in sys2.columns:
        g = sys2["expected_free_energy_G"].cast(pl.Float64, strict=False).drop_nulls()
        out["what_if_count"] = int(sys2.height)
        if g.len():
            out["mcts_g_mean"] = round(float(g.mean()), 4)
    return out


def evaluate_dependence_and_drift(state_ticks: pl.DataFrame) -> dict[str, Any]:
    """Evaluate stratified multivariate dependence (dCor, Partial Corr, VIF, MCD, Marchenko-Pastur) & drift."""
    target_cols = [
        "free_energy_nats",
        "jepa_cosine_dist",
        "effective_rank",
        "coh_l0_l1",
        "u_epist_nats",
        "ttt_step_energy",
    ]
    avail_cols = [c for c in target_cols if c in state_ticks.columns]
    if state_ticks.height == 0 or not avail_cols:
        return {
            "status": "NO_DATA",
            "sample_n_used": 0,
            "sample_n_total": int(state_ticks.height),
            "columns": avail_cols,
            "top_dcor_pairs": [],
            "partial_corr": None,
            "vif": None,
            "mcd": None,
            "marchenko_pastur": None,
            "time_series": None,
            "drift": {},
            "fdr": None,
        }

    sample_df, n_used, n_total = stratified_regime_sample(
        state_ticks, regime_col="regime_id", max_n=1200, seed=0
    )
    mat = (
        sample_df.select([pl.col(c).cast(pl.Float64, strict=False) for c in avail_cols])
        .to_numpy()
    )
    mat = mat[np.all(np.isfinite(mat), axis=1)]

    constant_cols: list[str] = []
    active_cols: list[str] = []
    active_idx: list[int] = []
    if mat.shape[0] > 0:
        stds = np.std(mat, axis=0)
        for idx, col in enumerate(avail_cols):
            if stds[idx] > 1e-12:
                active_cols.append(col)
                active_idx.append(idx)
            else:
                constant_cols.append(col)
    X_active = mat[:, active_idx] if active_idx else np.empty((0, 0), dtype=np.float64)

    dcor_pairs: list[dict[str, Any]] = []
    if X_active.shape[0] >= 6 and X_active.shape[1] >= 2:
        p = len(active_cols)
        for i in range(p):
            for j in range(i + 1, p):
                dc = _sf(distance_correlation(X_active[:, i], X_active[:, j]), 6)
                if dc is not None:
                    dcor_pairs.append(
                        {"var_a": active_cols[i], "var_b": active_cols[j], "dcor": dc}
                    )
        dcor_pairs.sort(key=lambda item: item["dcor"], reverse=True)

    partial_corr = (
        ledoit_wolf_partial_corr(X_active, active_cols)
        if X_active.shape[0] >= 10 and X_active.shape[1] >= 2
        else None
    )
    vif = (
        compute_vif(X_active, active_cols)
        if X_active.shape[0] >= 10 and X_active.shape[1] >= 2
        else None
    )
    mcd = (
        mcd_mahalanobis(X_active)
        if X_active.shape[0] >= max(20, 2 * X_active.shape[1]) and X_active.shape[1] >= 2
        else None
    )
    mp_res = _marchenko_pastur_analysis(X_active, active_cols)

    # Time-regularized dynamics on free_energy_nats
    ts_res: dict[str, Any] | None = None
    pvals_to_adjust: list[float] = []
    pval_labels: list[str] = []

    if "free_energy_nats" in state_ticks.columns and "epoch_s" in state_ticks.columns:
        t_win, x_win = dynamic_time_window_series(
            state_ticks, "free_energy_nats", ts_col="epoch_s", every="60s", agg="mean"
        )
        if x_win.size >= 4:
            stat_v = adf_kpss_verdict(x_win)
            per_v = lomb_scargle_periodogram(t_win, x_win)
            cps = binseg_changepoints(x_win, max_cps=4, min_seg=10)
            ess_v = effective_sample_size(x_win)
            ts_boot = block_bootstrap_theil_sen(x_win, t_win)
            ts_res = {
                "n_windows": int(x_win.size),
                "stationarity": stat_v,
                "periodogram": per_v,
                "changepoints": [int(c) for c in cps],
                "ess": ess_v,
                "theil_sen": ts_boot,
            }
            for key_p in ("adf_p", "kpss_p"):
                if isinstance(stat_v, dict) and _sf(stat_v.get(key_p)) is not None:
                    pvals_to_adjust.append(float(stat_v[key_p]))
                    pval_labels.append(f"free_energy.{key_p}")
            if isinstance(per_v, dict) and _sf(per_v.get("fap")) is not None:
                pvals_to_adjust.append(float(per_v["fap"]))
                pval_labels.append("free_energy.lomb_scargle_fap")

    drift_res: dict[str, Any] = {}
    for col in ("free_energy_nats", "jepa_cosine_dist"):
        if col in state_ticks.columns:
            drift_res[col] = _compute_split_and_pid_drift(state_ticks, col)

    fdr_res = (
        {"labels": pval_labels, **bh_fdr(pvals_to_adjust, alpha=0.05)}
        if pvals_to_adjust
        else None
    )

    return _clean_json(
        {
            "status": "PASS" if X_active.shape[0] >= 10 else "WARN",
            "sample_n_used": int(n_used),
            "sample_n_total": int(n_total),
            "matrix_rows_used": int(X_active.shape[0]),
            "columns": active_cols,
            "constant_columns": constant_cols,
            "top_dcor_pairs": dcor_pairs[:10],
            "partial_corr": partial_corr,
            "vif": vif,
            "mcd": mcd,
            "marchenko_pastur": mp_res,
            "time_series": ts_res,
            "drift": drift_res,
            "fdr": fdr_res,
        }
    )
