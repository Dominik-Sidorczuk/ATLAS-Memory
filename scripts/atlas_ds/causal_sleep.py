"""Causal Sleep ITS Evaluator and Strictly Read-Only SQLite/LadybugDB Substrate Audit."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .db_ro import connect_sqlite_ro, is_active_kv_record, snapshot_ladybug_ro
from .ring_diagnostics import redact_pii_str, stratify_ops_sleep
from .stats_core import block_bootstrap_diff, cliffs_delta, paired_bootstrap_mean, wasserstein1

H3_WARN_THRESHOLD = 0.10
H3_FAIL_THRESHOLD = 0.20

# Parity with scripts/atlas_health_invariants.py (H3 property-based raw chat detection)
RAW_CHAT_MIN_CHARS = 1024
RAW_CHAT_MARKERS: tuple[str, ...] = (
    "[USER]",
    "[user]",
    "[ASSISTANT]",
    "[assistant]",
    "[conversation]",
    "[Hermes]",
    "<|user|>",
    "Human:",
    "Assistant:",
)
TURN_SEPARATOR = " | "
RAW_CHAT_MIN_SEPARATORS = 2

TECH_NODE_PREFIXES: tuple[str, ...] = (
    "atlas:",
    "verify_",
    "self_consistency_",
    "tmp:",
    "probe:",
    "session_tmp:",
    "test_",
)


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
    """Extract finite float64 values from a Polars column."""
    if df.height == 0 or col not in df.columns:
        return np.empty(0, dtype=np.float64)
    arr = df.get_column(col).cast(pl.Float64, strict=False).to_numpy()
    return arr[np.isfinite(arr)]


def _paired_coherence_eval(
    ops_sleep: pl.DataFrame,
    before_col: str,
    after_col: str,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate paired pre/post sleep coherence shifts using block bootstrap and Cliff's delta."""
    if ops_sleep.height == 0 or before_col not in ops_sleep.columns or after_col not in ops_sleep.columns:
        return {
            "n": 0,
            "before_mean": None,
            "after_mean": None,
            "delta_mean": None,
            "delta_median": None,
            "cliffs_delta": None,
            "bootstrap_diff": None,
        }

    pre = ops_sleep.get_column(before_col).cast(pl.Float64, strict=False).to_numpy()
    post = ops_sleep.get_column(after_col).cast(pl.Float64, strict=False).to_numpy()
    mask = np.isfinite(pre) & np.isfinite(post)
    pre = pre[mask]
    post = post[mask]
    if pre.size == 0:
        return {
            "n": 0,
            "before_mean": None,
            "after_mean": None,
            "delta_mean": None,
            "delta_median": None,
            "cliffs_delta": None,
            "bootstrap_diff": None,
        }

    deltas = post - pre
    boot = paired_bootstrap_mean(deltas, seed=seed) if pre.size >= 2 else None
    cd = _sf(cliffs_delta(post, pre), 6) if pre.size >= 1 else None
    return {
        "n": int(pre.size),
        "before_mean": _sf(np.mean(pre), 6),
        "after_mean": _sf(np.mean(post), 6),
        "delta_mean": _sf(np.mean(deltas), 6),
        "delta_median": _sf(np.median(deltas), 6),
        "cliffs_delta": cd,
        "bootstrap_diff": boot,
    }


def _tick_window_its(
    state_ticks: pl.DataFrame,
    ops_sleep: pl.DataFrame,
    window_s: float = 300.0,
) -> dict[str, Any]:
    """Compare state_ticks in [t_sleep - window_s, t_sleep) vs (t_sleep, t_sleep + window_s]."""
    if (
        state_ticks.height == 0
        or ops_sleep.height == 0
        or "epoch_s" not in state_ticks.columns
        or "epoch_s" not in ops_sleep.columns
    ):
        return {
            "window_s": window_s,
            "n_sleep_timestamps": 0,
            "n_events_with_ticks": 0,
            "pre_tick_count": 0,
            "post_tick_count": 0,
            "metrics": {},
        }

    sleep_ts = _finite_1d(ops_sleep, "epoch_s")
    tick_ts = state_ticks.get_column("epoch_s").cast(pl.Float64, strict=False).to_numpy()
    valid_tick = np.isfinite(tick_ts)
    if sleep_ts.size == 0 or not np.any(valid_tick):
        return {
            "window_s": window_s,
            "n_sleep_timestamps": int(sleep_ts.size),
            "n_events_with_ticks": 0,
            "pre_tick_count": 0,
            "post_tick_count": 0,
            "metrics": {},
        }

    ticks_valid = state_ticks.filter(pl.col("epoch_s").cast(pl.Float64, strict=False).is_finite())
    t_arr = ticks_valid.get_column("epoch_s").cast(pl.Float64, strict=False).to_numpy()

    sleep_ts = np.sort(sleep_ts)
    pre_indices: list[np.ndarray] = []
    post_indices: list[np.ndarray] = []
    events_with_ticks = 0

    for k_idx, t_s in enumerate(sleep_ts):
        pre_cap = min(float(window_s), 0.45 * float(t_s - sleep_ts[k_idx - 1])) if k_idx > 0 else float(window_s)
        post_cap = (
            min(float(window_s), 0.45 * float(sleep_ts[k_idx + 1] - t_s))
            if (k_idx + 1) < sleep_ts.size
            else float(window_s)
        )
        pre_idx = np.flatnonzero((t_arr >= (t_s - pre_cap)) & (t_arr < t_s))
        post_idx = np.flatnonzero((t_arr > t_s) & (t_arr <= (t_s + post_cap)))
        if pre_idx.size > 0 and post_idx.size > 0:
            events_with_ticks += 1
        if pre_idx.size > 0:
            pre_indices.append(pre_idx)
        if post_idx.size > 0:
            post_indices.append(post_idx)

    if not pre_indices or not post_indices:
        return {
            "window_s": window_s,
            "n_sleep_timestamps": int(sleep_ts.size),
            "n_events_with_ticks": int(events_with_ticks),
            "pre_tick_count": int(sum(len(x) for x in pre_indices)),
            "post_tick_count": int(sum(len(x) for x in post_indices)),
            "overlap_tick_count": 0,
            "metrics": {},
        }

    pre_all_idx = np.unique(np.concatenate(pre_indices))
    post_all_idx = np.unique(np.concatenate(post_indices))
    overlap_cnt = int(np.intersect1d(pre_all_idx, post_all_idx).size)

    metrics_out: dict[str, Any] = {}
    for col in ("free_energy_nats", "coh_l0_l1", "jepa_cosine_dist", "u_epist_nats"):
        if col not in ticks_valid.columns:
            continue
        col_vals = ticks_valid.get_column(col).cast(pl.Float64, strict=False).to_numpy()
        pre_v = col_vals[pre_all_idx]
        post_v = col_vals[post_all_idx]
        pre_v = pre_v[np.isfinite(pre_v)]
        post_v = post_v[np.isfinite(post_v)]
        if pre_v.size == 0 or post_v.size == 0:
            continue
        metrics_out[col] = {
            "pre_n": int(pre_v.size),
            "post_n": int(post_v.size),
            "pre_mean": _sf(np.mean(pre_v), 6),
            "post_mean": _sf(np.mean(post_v), 6),
            "delta_mean": _sf(float(np.mean(post_v) - np.mean(pre_v)), 6),
            "cliffs_delta": _sf(cliffs_delta(post_v, pre_v), 6),
            "wasserstein1": _sf(wasserstein1(pre_v, post_v), 6),
            "bootstrap_diff": block_bootstrap_diff(pre_v, post_v, seed=0)
            if pre_v.size >= 4 and post_v.size >= 4
            else None,
        }

    return {
        "window_s": window_s,
        "n_sleep_timestamps": int(sleep_ts.size),
        "n_events_with_ticks": int(events_with_ticks),
        "pre_tick_count": int(pre_all_idx.size),
        "post_tick_count": int(post_all_idx.size),
        "overlap_tick_count": overlap_cnt,
        "metrics": metrics_out,
    }


def _summarize_lie_jepa(ops_sleep: pl.DataFrame) -> dict[str, Any]:
    """Summarize REM-2 so(32) Lie-JEPA transition fits directly via zero-copy Polars columns."""
    empty_summary = {
        "pairs_total": 0,
        "pairs_last": None,
        "mean_cos_mean": None,
        "mean_cos_last": None,
        "delta_cos_mean": None,
        "delta_cos_last": None,
    }
    if ops_sleep.height == 0 or "lie_jepa_pairs" not in ops_sleep.columns:
        return empty_summary
    valid_df = ops_sleep.filter(pl.col("lie_jepa_pairs").cast(pl.Int64, strict=False) > 0)
    if valid_df.height == 0:
        return {**empty_summary, "pairs_last": 0}
    pairs_s = valid_df.get_column("lie_jepa_pairs").cast(pl.Int64, strict=False).drop_nulls()
    agg_cols: list[pl.Expr] = [
        pl.col("lie_jepa_pairs").cast(pl.Int64, strict=False).sum().alias("pairs_total"),
    ]
    if "lie_jepa_mean_cos" in valid_df.columns:
        mc = pl.col("lie_jepa_mean_cos").cast(pl.Float64, strict=False).fill_nan(None)
        agg_cols.extend([mc.mean().alias("mean_cos_mean"), mc.last().alias("mean_cos_last")])
    if "lie_jepa_delta_cos" in valid_df.columns:
        dc = pl.col("lie_jepa_delta_cos").cast(pl.Float64, strict=False).fill_nan(None)
        agg_cols.extend([dc.mean().alias("delta_cos_mean"), dc.last().alias("delta_cos_last")])
    row = valid_df.select(agg_cols).row(0, named=True)
    return {
        "pairs_total": int(row.get("pairs_total") or 0),
        "pairs_last": int(pairs_s.tail(1).item()) if pairs_s.len() > 0 else None,
        "mean_cos_mean": _sf(row.get("mean_cos_mean"), 6),
        "mean_cos_last": _sf(row.get("mean_cos_last"), 6),
        "delta_cos_mean": _sf(row.get("delta_cos_mean"), 6),
        "delta_cos_last": _sf(row.get("delta_cos_last"), 6),
    }


def evaluate_sleep_its(
    state_ticks: pl.DataFrame,
    ops_sleep: pl.DataFrame,
) -> dict[str, Any]:
    """Evaluate Sleep L3 Interrupted Time Series, MALA acceptance, POT topology drift, GMM/MCD & MDL compression."""
    if ops_sleep.height == 0:
        return {
            "status": "NO_DATA",
            "n_sleep_events": 0,
            "coh_l0_l1": _paired_coherence_eval(ops_sleep, "coh_l0_l1_before", "coh_l0_l1_after"),
            "coh_l1_l2": _paired_coherence_eval(ops_sleep, "coh_l1_l2_before", "coh_l1_l2_after"),
            "bary_coh_l0_l1": _paired_coherence_eval(ops_sleep, "bary_coh_l0_l1_before", "bary_coh_l0_l1_after"),
            "bary_coh_l1_l2": _paired_coherence_eval(ops_sleep, "bary_coh_l1_l2_before", "bary_coh_l1_l2_after"),
            "bary_coh_l0_l1_after_mean": None,
            "bary_coh_l1_l2_after_mean": None,
            "lie_jepa": _summarize_lie_jepa(ops_sleep),
            "delta_coh_l0_l1": None,
            "delta_coh_l1_l2": None,
            "tick_window_its": _tick_window_its(state_ticks, ops_sleep),
            "mala": {
                "acceptance_mean": None,
                "acceptance_p50": None,
                "acceptance_min": None,
                "acceptance_max": None,
                "mala_in_band": None,
                "converged_rate": None,
                "iterations_mean": None,
                "temp_scale_mean": None,
            },
            "pot_gw_topology_drift": {"mean": None, "p95": None, "max": None},
            "notears": {"edges_mean": None, "confounders_mean": None, "h_mean": None},
            "gmm_k_selected": {"mean": None, "min": None, "max": None},
            "mcd_outlier_frac": {"mean": None, "max": None},
            "mdl": {
                "mdl_bits_saved_total": 0.0,
                "mdl_bits_saved_mean": None,
                "mdl_episodes_compressed_total": 0,
                "mdl_schemas_baked_total": 0,
            },
            "sops": {"sops_total_active_last": None, "sops_newly_baked_total": 0},
            "latency": {"latency_ms_p50": None, "latency_ms_p95": None, "span_rem2_ms_p50": None},
            "stratification": stratify_ops_sleep(ops_sleep),
            "mdl_bits_saved_total": 0.0,
            "mala_in_band": None,
        }

    coh_01 = _paired_coherence_eval(ops_sleep, "coh_l0_l1_before", "coh_l0_l1_after", seed=0)
    coh_12 = _paired_coherence_eval(ops_sleep, "coh_l1_l2_before", "coh_l1_l2_after", seed=1)
    bary_01 = _paired_coherence_eval(ops_sleep, "bary_coh_l0_l1_before", "bary_coh_l0_l1_after", seed=2)
    bary_12 = _paired_coherence_eval(ops_sleep, "bary_coh_l1_l2_before", "bary_coh_l1_l2_after", seed=3)
    lie_jepa_summary = _summarize_lie_jepa(ops_sleep)
    tick_its = _tick_window_its(state_ticks, ops_sleep, window_s=300.0)

    mala_acc = _finite_1d(ops_sleep, "mala_acceptance_rate")
    mala_conv = _finite_1d(ops_sleep, "mala_converged")
    mala_iter = _finite_1d(ops_sleep, "mala_iterations")
    mala_temp = _finite_1d(ops_sleep, "mala_temp_scale")

    mala_mean = float(np.mean(mala_acc)) if mala_acc.size > 0 else None
    mala_in_band = bool(0.35 <= mala_mean <= 0.75) if mala_mean is not None else None

    gw_drift = _finite_1d(ops_sleep, "gw_topology_drift")
    nt_edges = _finite_1d(ops_sleep, "notears_edges")
    nt_conf = _finite_1d(ops_sleep, "notears_confounders")
    nt_h = _finite_1d(ops_sleep, "notears_h")
    gmm_k = _finite_1d(ops_sleep, "gmm_k_selected")
    mcd_out = _finite_1d(ops_sleep, "mcd_outlier_frac")

    mdl_bits = _finite_1d(ops_sleep, "mdl_bits_saved")
    mdl_eps = _finite_1d(ops_sleep, "mdl_episodes_compressed")
    mdl_sch = _finite_1d(ops_sleep, "mdl_schemas_baked")

    sops_active = _finite_1d(ops_sleep, "sops_total_active")
    sops_baked = _finite_1d(ops_sleep, "sops_newly_baked")

    lat_ms = _finite_1d(ops_sleep, "latency_ms")
    rem2_ms = _finite_1d(ops_sleep, "span_rem2_ms")

    delta_01 = coh_01.get("delta_mean")
    delta_12 = coh_12.get("delta_mean")
    mdl_bits_total = float(np.sum(mdl_bits)) if mdl_bits.size > 0 else 0.0

    if (delta_01 is not None and delta_01 < -0.10) or (
        mala_mean is not None and (mala_mean < 0.15 or mala_mean > 0.90)
    ):
        status = "FAIL"
    elif (mala_in_band is False) or (delta_01 is not None and delta_01 < 0.0):
        status = "WARN"
    else:
        status = "PASS"

    return _clean_json(
        {
            "status": status,
            "n_sleep_events": int(ops_sleep.height),
            "coh_l0_l1": coh_01,
            "coh_l1_l2": coh_12,
            "bary_coh_l0_l1": bary_01,
            "bary_coh_l1_l2": bary_12,
            "bary_coh_l0_l1_after_mean": bary_01.get("after_mean"),
            "bary_coh_l1_l2_after_mean": bary_12.get("after_mean"),
            "lie_jepa": lie_jepa_summary,
            "delta_coh_l0_l1": delta_01,
            "delta_coh_l1_l2": delta_12,
            "tick_window_its": tick_its,
            "mala": {
                "acceptance_mean": _sf(mala_mean, 6),
                "acceptance_p50": _sf(np.percentile(mala_acc, 50), 6) if mala_acc.size > 0 else None,
                "acceptance_min": _sf(np.min(mala_acc), 6) if mala_acc.size > 0 else None,
                "acceptance_max": _sf(np.max(mala_acc), 6) if mala_acc.size > 0 else None,
                "mala_in_band": mala_in_band,
                "converged_rate": _sf(np.mean(mala_conv > 0.0), 6) if mala_conv.size > 0 else None,
                "iterations_mean": _sf(np.mean(mala_iter), 4) if mala_iter.size > 0 else None,
                "temp_scale_mean": _sf(np.mean(mala_temp), 6) if mala_temp.size > 0 else None,
            },
            "pot_gw_topology_drift": {
                "mean": _sf(np.mean(gw_drift), 6) if gw_drift.size > 0 else None,
                "p95": _sf(np.percentile(gw_drift, 95), 6) if gw_drift.size > 0 else None,
                "max": _sf(np.max(gw_drift), 6) if gw_drift.size > 0 else None,
            },
            "notears": {
                "edges_mean": _sf(np.mean(nt_edges), 4) if nt_edges.size > 0 else None,
                "confounders_mean": _sf(np.mean(nt_conf), 4) if nt_conf.size > 0 else None,
                "h_mean": _sf(np.mean(nt_h), 8) if nt_h.size > 0 else None,
            },
            "gmm_k_selected": {
                "mean": _sf(np.mean(gmm_k), 4) if gmm_k.size > 0 else None,
                "min": int(np.min(gmm_k)) if gmm_k.size > 0 else None,
                "max": int(np.max(gmm_k)) if gmm_k.size > 0 else None,
            },
            "mcd_outlier_frac": {
                "mean": _sf(np.mean(mcd_out), 6) if mcd_out.size > 0 else None,
                "max": _sf(np.max(mcd_out), 6) if mcd_out.size > 0 else None,
            },
            "mdl": {
                "mdl_bits_saved_total": round(mdl_bits_total, 4),
                "mdl_bits_saved_mean": _sf(np.mean(mdl_bits), 4) if mdl_bits.size > 0 else None,
                "mdl_episodes_compressed_total": int(np.sum(mdl_eps)) if mdl_eps.size > 0 else 0,
                "mdl_schemas_baked_total": int(np.sum(mdl_sch)) if mdl_sch.size > 0 else 0,
            },
            "sops": {
                "sops_total_active_last": int(sops_active[-1]) if sops_active.size > 0 else None,
                "sops_newly_baked_total": int(np.sum(sops_baked)) if sops_baked.size > 0 else 0,
            },
            "latency": {
                "latency_ms_p50": _sf(np.percentile(lat_ms, 50), 4) if lat_ms.size > 0 else None,
                "latency_ms_p95": _sf(np.percentile(lat_ms, 95), 4) if lat_ms.size > 0 else None,
                "span_rem2_ms_p50": _sf(np.percentile(rem2_ms, 50), 4) if rem2_ms.size > 0 else None,
            },
            "stratification": stratify_ops_sleep(ops_sleep),
            # Convenience top-level fields for contract diffing
            "mdl_bits_saved_total": round(mdl_bits_total, 4),
            "mala_in_band": mala_in_band,
        }
    )


def _decode_kv_value(raw: Any) -> str:
    """Decode `state_variables.value` (handles double-encoded JSON strings cleanly)."""
    value = raw
    for _ in range(2):
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError):
                return value
            if isinstance(parsed, str):
                value = parsed
                continue
            if isinstance(parsed, (dict, list)):
                return json.dumps(parsed, ensure_ascii=False)
            return str(parsed) if parsed is not None else ""
        break
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _is_raw_chat_text(text: str) -> bool:
    """Property-based H3 raw chat classifier matching atlas_health_invariants.py."""
    if not isinstance(text, str) or len(text) < RAW_CHAT_MIN_CHARS:
        return False
    if any(marker in text for marker in RAW_CHAT_MARKERS):
        return True
    return text.count(TURN_SEPARATOR) >= RAW_CHAT_MIN_SEPARATORS


def _audit_sqlite_ro(atlas_db: Path | None) -> dict[str, Any]:
    """Strictly read-only audit of SQLite `state_variables` and H3 raw-chat byte share."""
    if atlas_db is None:
        return {"available": False, "reason": "no_path"}
    db_path = Path(atlas_db)
    if not db_path.exists():
        return {"available": False, "path": str(db_path), "reason": "missing_file"}

    try:
        with connect_sqlite_ro(db_path, timeout=2.0) as con:
            cols = {str(r[1]) for r in con.execute("PRAGMA table_info(state_variables)").fetchall()}
            if not cols:
                return {
                    "available": False,
                    "path": str(db_path),
                    "reason": "missing_state_variables_table",
                }

            has_status = "epistemic_status" in cols
            has_meta = "metadata" in cols
            sel_cols = ["key", "value"]
            if has_status:
                sel_cols.append("epistemic_status")
            if has_meta:
                sel_cols.append("metadata")

            cur = con.execute(f"SELECT {', '.join(sel_cols)} FROM state_variables")
            n_kv = 0
            n_active = 0
            total_bytes = 0
            raw_bytes = 0
            raw_records = 0
            by_prefix: dict[str, dict[str, int]] = {}
            by_source: dict[str, dict[str, int]] = {}
            raw_candidates: list[dict[str, Any]] = []

            for row in cur:
                n_kv += 1
                key_s = str(row[0] or "")
                val = row[1]
                idx = 2
                ep_status = str(row[idx] or "active") if has_status else "active"
                if has_status:
                    idx += 1
                meta_obj: dict[str, Any] = {}
                if has_meta and row[idx]:
                    try:
                        parsed = json.loads(row[idx]) if isinstance(row[idx], str) else row[idx]
                        if isinstance(parsed, dict):
                            meta_obj = parsed
                    except (TypeError, ValueError):
                        meta_obj = {}

                if is_active_kv_record(key_s, ep_status, meta_obj):
                    n_active += 1

                text = _decode_kv_value(val)
                nbytes = len(text.encode("utf-8", errors="replace"))
                total_bytes += nbytes
                if _is_raw_chat_text(text):
                    raw_bytes += nbytes
                    raw_records += 1
                    pref = (key_s.split(":", 1)[0] + ":") if ":" in key_s else "other"
                    src = str(meta_obj.get("source_type") or meta_obj.get("origin") or meta_obj.get("source") or "unknown").strip() or "unknown"

                    p_acc = by_prefix.setdefault(pref, {"raw_records": 0, "raw_bytes": 0})
                    p_acc["raw_records"] += 1
                    p_acc["raw_bytes"] += nbytes

                    s_acc = by_source.setdefault(src, {"raw_records": 0, "raw_bytes": 0})
                    s_acc["raw_records"] += 1
                    s_acc["raw_bytes"] += nbytes

                    raw_candidates.append({
                        "key_redacted": redact_pii_str(key_s, max_len=96),
                        "prefix": pref,
                        "source": redact_pii_str(src, max_len=48),
                        "bytes": int(nbytes),
                    })

        raw_denom = float(max(raw_bytes, 1))
        h3_by_prefix = {
            k: {
                "raw_records": int(v["raw_records"]),
                "raw_bytes": int(v["raw_bytes"]),
                "share_of_raw_bytes": round(float(v["raw_bytes"]) / raw_denom, 6),
            }
            for k, v in sorted(by_prefix.items(), key=lambda kv: (-kv[1]["raw_bytes"], kv[0]))
        }
        h3_by_source = {
            k: {
                "raw_records": int(v["raw_records"]),
                "raw_bytes": int(v["raw_bytes"]),
                "share_of_raw_bytes": round(float(v["raw_bytes"]) / raw_denom, 6),
            }
            for k, v in sorted(by_source.items(), key=lambda kv: (-kv[1]["raw_bytes"], kv[0]))
        }
        top5_raw = sorted(raw_candidates, key=lambda r: (-r["bytes"], r["key_redacted"]))[:5]

        share = float(raw_bytes) / float(max(total_bytes, 1))
        return {
            "available": True,
            "path": str(db_path),
            "n_kv": int(n_kv),
            "n_active": int(n_active),
            "raw_records": int(raw_records),
            "raw_bytes": int(raw_bytes),
            "total_bytes": int(total_bytes),
            "h3_raw_chat_share": round(share, 6),
            "h3_ok": bool(share <= H3_FAIL_THRESHOLD),
            "h3_by_prefix": h3_by_prefix,
            "h3_by_source": h3_by_source,
            "top5_raw_chat_examples": top5_raw,
        }
    except sqlite3.Error as exc:
        return {
            "available": False,
            "path": str(db_path),
            "reason": "sqlite_ro_error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _scalar_cypher(conn: Any, query: str) -> int | None:
    """Execute a single-scalar Cypher query safely."""
    res = conn.execute(query)
    if res.has_next():
        row = res.get_next()
        if row and row[0] is not None:
            return int(row[0])
    return None


def _is_technical_node_name(name: str) -> bool:
    low = name.strip().lower()
    return any(low.startswith(pref) for pref in TECH_NODE_PREFIXES)


_LITERAL_ESCAPE_SEQUENCES: tuple[str, ...] = ("\\n", "\\r", "\\t")
DIRTY_PREDICATE_MAX_CHARS = 120


def is_dirty_predicate(pred: str) -> bool:
    """Flag a `RELATION.predicate` value as dirty/corrupt.

    Dirty means: unicode replacement char, longer than 120 chars, any control
    character (ord < 32), or a *literal* escaped newline/carriage-return/tab
    (two characters: backslash + letter, e.g. the raw text ``daemon\\n`` that
    leaked in from an un-unescaped JSON payload).

    Empty strings are NOT dirty in this helper: the audit call site keeps its
    legacy ``not pred or ...`` guard, so an empty predicate still increments
    ``dirty_predicate_count`` (existing semantics preserved).
    """
    if not isinstance(pred, str) or pred == "":
        return False
    if "\ufffd" in pred:
        return True
    if len(pred) > DIRTY_PREDICATE_MAX_CHARS:
        return True
    if any(ord(ch) < 32 for ch in pred):
        return True
    return any(seq in pred for seq in _LITERAL_ESCAPE_SEQUENCES)


def case_duplicate_predicates(pred_counts: Any) -> list[dict[str, Any]]:
    """Group predicates that differ only by casing (e.g. ``causes`` / ``CAUSES``).

    Accepts either a mapping ``{predicate: count}`` (Counter or dict) or an
    iterable of predicate strings. Returns one entry per case-insensitive group
    that contains more than one distinct spelling; identical strings are folded
    by the mapping and never form a group on their own.
    """
    counts: dict[str, int] = {}
    if isinstance(pred_counts, Mapping):
        for key, val in pred_counts.items():
            pred = str(key)
            try:
                counts[pred] = counts.get(pred, 0) + int(val)
            except (TypeError, ValueError):
                counts[pred] = counts.get(pred, 0) + 1
    else:
        for raw in pred_counts or ():
            pred = str(raw)
            counts[pred] = counts.get(pred, 0) + 1

    groups: dict[str, list[str]] = {}
    for pred in counts:
        if not pred:
            continue
        groups.setdefault(pred.casefold(), []).append(pred)

    duplicates = [
        {
            "predicate": normalized,
            "variants": sorted(variants),
            "variant_count": len(variants),
            "count": int(sum(counts[v] for v in variants)),
        }
        for normalized, variants in groups.items()
        if len(variants) > 1
    ]
    duplicates.sort(key=lambda item: (-item["count"], item["predicate"]))
    return duplicates


def _audit_ladybug_ro(ladybug_dir: Path | None) -> dict[str, Any]:
    """Strictly read-only audit of atomic LadybugDB snapshot (`Entity`, `Passage`, `RELATION`, `CONTAINS`, `SYNONYM`, `FALSIFIED`)."""
    if ladybug_dir is None:
        return {"available": False, "reason": "no_path", "case_duplicate_predicates": 0}
    lb_path = Path(ladybug_dir)
    if not lb_path.exists():
        return {
            "available": False,
            "path": str(lb_path),
            "reason": "missing_dir",
            "case_duplicate_predicates": 0,
        }

    node_count: int | None = None
    passage_count: int | None = None
    edge_count: int | None = None
    contains_count: int | None = None
    synonym_count: int | None = None
    falsified_count: int | None = None
    tech_node_count = 0
    cpof_bottleneck_count: int | None = None
    self_loop_count: int | None = None
    two_cycle_count: int | None = None
    top_predicates: list[dict[str, Any]] = []
    dirty_predicate_count = 0
    case_dup_predicates: list[dict[str, Any]] = []
    schema_warnings: list[str] = []

    try:
        with snapshot_ladybug_ro(lb_path) as (_db, conn, _snap):
            for label, query, setter in (
                ("node_count", "MATCH (n:Entity) RETURN count(n)", "node"),
                ("passage_count", "MATCH (p:Passage) RETURN count(p)", "passage"),
                ("edge_count", "MATCH ()-[r:RELATION]->() RETURN count(r)", "edge"),
                ("contains_count", "MATCH ()-[r:CONTAINS]->() RETURN count(r)", "contains"),
                ("synonym_count", "MATCH ()-[r:SYNONYM]->() RETURN count(r)", "synonym"),
                ("falsified_count", "MATCH ()-[r:FALSIFIED]->() RETURN count(r)", "falsified"),
            ):
                try:
                    val = _scalar_cypher(conn, query)
                    if setter == "node":
                        node_count = val
                    elif setter == "passage":
                        passage_count = val
                    elif setter == "edge":
                        edge_count = val
                    elif setter == "contains":
                        contains_count = val
                    elif setter == "synonym":
                        synonym_count = val
                    elif setter == "falsified":
                        falsified_count = val
                except Exception as exc:
                    schema_warnings.append(f"{label}: {type(exc).__name__}: {exc}")

            try:
                res_names = conn.execute("MATCH (n:Entity) RETURN n.name")
                seen_nodes = 0
                while res_names.has_next():
                    row = res_names.get_next()
                    seen_nodes += 1
                    if row and row[0] is not None and _is_technical_node_name(str(row[0])):
                        tech_node_count += 1
                if node_count is None:
                    node_count = seen_nodes
            except Exception as exc:
                schema_warnings.append(f"tech_nodes: {type(exc).__name__}: {exc}")

            try:
                cpof_bottleneck_count = _scalar_cypher(
                    conn,
                    "MATCH ()-[r:RELATION]->() WHERE lower(r.predicate) = 'cpof_bottleneck' RETURN count(r)",
                )
            except Exception as exc:
                schema_warnings.append(f"cpof_bottleneck: {type(exc).__name__}: {exc}")

            try:
                self_loop_count = _scalar_cypher(
                    conn,
                    "MATCH (a:Entity)-[r:RELATION]->(a) RETURN count(r)",
                )
            except Exception as exc:
                schema_warnings.append(f"self_loops: {type(exc).__name__}: {exc}")

            try:
                two_cycle_count = _scalar_cypher(
                    conn,
                    "MATCH (a:Entity)-[:RELATION]->(b:Entity)-[:RELATION]->(a) "
                    "WHERE a.name < b.name RETURN count(*)",
                )
            except Exception as exc:
                schema_warnings.append(f"two_cycles: {type(exc).__name__}: {exc}")

            try:
                pred_counts: Counter[str] = Counter()
                res_pred = conn.execute("MATCH ()-[r:RELATION]->() RETURN r.predicate")
                while res_pred.has_next():
                    prow = res_pred.get_next()
                    pred = str(prow[0]) if prow and prow[0] is not None else ""
                    if not pred or is_dirty_predicate(pred):
                        dirty_predicate_count += 1
                    pred_counts[pred] += 1
                case_dup_predicates = case_duplicate_predicates(pred_counts)
                top_predicates = [
                    {"predicate": p, "count": int(c)}
                    for p, c in pred_counts.most_common(15)
                ]
            except Exception as exc:
                schema_warnings.append(f"predicates: {type(exc).__name__}: {exc}")

        denom = max(int(node_count or 0), 1)
        tech_ratio = round(float(tech_node_count) / float(denom), 6) if node_count is not None else None
        return {
            "available": True,
            "used_snapshot": True,
            "path": str(lb_path),
            "node_count": node_count,
            "passage_count": passage_count,
            "edge_count": edge_count,
            "contains_count": contains_count,
            "synonym_count": synonym_count,
            "falsified_count": falsified_count,
            "tech_node_count": int(tech_node_count),
            "tech_node_ratio": tech_ratio,
            "cpof_bottleneck_count": cpof_bottleneck_count,
            "self_loop_count": self_loop_count,
            "two_cycle_count": two_cycle_count,
            "top_predicates": top_predicates,
            "dirty_predicate_count": int(dirty_predicate_count),
            "case_duplicate_predicates": int(len(case_dup_predicates)),
            "schema_warnings": schema_warnings,
        }
    except Exception as exc:
        return {
            "available": False,
            "used_snapshot": True,
            "path": str(lb_path),
            "reason": "ladybug_ro_error",
            "error": f"{type(exc).__name__}: {exc}",
            "case_duplicate_predicates": 0,
        }


def audit_substrate_ro(
    atlas_db: Path | None,
    ladybug_dir: Path | None,
) -> dict[str, Any]:
    """Run strictly read-only audit of SQLite state_variables (H3) and LadybugDB graph purity."""
    sqlite_res = _audit_sqlite_ro(atlas_db)
    ladybug_res = _audit_ladybug_ro(ladybug_dir)

    h3_share = sqlite_res.get("h3_raw_chat_share")
    tech_ratio = ladybug_res.get("tech_node_ratio")

    if not sqlite_res.get("available") and not ladybug_res.get("available"):
        status = "NO_DATA"
    elif (h3_share is not None and h3_share > H3_FAIL_THRESHOLD) or (tech_ratio is not None and tech_ratio > 0.10):
        status = "FAIL"
    elif (h3_share is not None and h3_share > H3_WARN_THRESHOLD) or (tech_ratio is not None and tech_ratio > 0.03):
        status = "WARN"
    else:
        status = "PASS"

    return _clean_json(
        {
            "status": status,
            "sqlite": sqlite_res,
            "ladybug": ladybug_res,
            # Convenience top-level KPIs for contract diffing
            "h3_raw_chat_share": h3_share,
            "tech_node_ratio": tech_ratio,
        }
    )
