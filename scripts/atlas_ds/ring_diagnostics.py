"""Strict Read-Only Operational Ring Diagnostics: Swallow Ledger, Zstd/Msgpack States, CID Trace, and RPC Taxonomy."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .loader import TELEMETRY_TABLES, TelemetryBundle
from .stats_core import safe_float

LIFECYCLE_NAMES: dict[int, str] = {0: "BOOT", 1: "RUNTIME", 2: "SLEEP"}
REGIME_NAMES: dict[int, str] = {0: "COLD_IDLE", 1: "CRYSTALLIZED", 2: "EXPLORING", 3: "CRITICAL_PLASTICITY"}
QUERY_TYPE_NAMES: dict[int, str] = {0: "unknown", 1: "prose", 2: "symbolic"}
VOC_REGIME_NAMES: dict[int, str] = {0: "unknown", 1: "ROUTINE_FAST", 2: "MODERATE_SEARCH", 3: "DEEP_COUNTERFACTUAL"}
WRITE_SOURCE_NAMES: dict[int, str] = {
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


def _sf(val: Any, digits: int | None = 6) -> float | None:
    fv = safe_float(val)
    if fv is None:
        return None
    return round(fv, digits) if digits is not None else fv

HOT_RPC_METHODS: frozenset[str] = frozenset({
    "prefetch",
    "atlas_recall",
    "recall",
    "get",
    "atlas_get",
    "query_graph",
    "atlas_query_graph",
    "remember",
    "atlas_remember",
    "set",
    "what_if",
    "atlas_what_if",
    "ping",
    "shadow_enqueue",
    "active_sensing",
    "atlas_active_sensing",
    "delete",
    "suspend",
    "unseal",
    "session_start",
})

# Closed control-plane / feedback class: observability, feedback and chain-audit RPCs.
CONTROL_FEEDBACK_RPC_METHODS: frozenset[str] = frozenset({
    "get_stats",
    "stats",
    "atlas_stats",
    "task_feedback",
    "record_action_outcome",
    "get_epistemic_frontier",
    "epistemic_frontier",
    "atlas_epistemic_frontier",
    "commit_observation",
    "trajectory/ingest",
    "verify_audit_log",
    "verify_chain",
    "atlas_verify_chain",
})

BATCH_SYNC_RPC_METHODS: frozenset[str] = frozenset({
    "sync_mnemosyne",
    "sync_turn",
    "session/end",
    "session_end",
    "sleep",
    "sleep_sync",
    "atlas_sleep_sync",
    "trigger_sleep_consolidation",
    "memory/sleep",
})

# Kept for a readable invariant and to keep all classifiers on one taxonomy.
_RPC_METHOD_CLASSES: tuple[tuple[str, frozenset[str]], ...] = (
    ("hot_rpc", HOT_RPC_METHODS),
    ("control_feedback_rpc", CONTROL_FEEDBACK_RPC_METHODS),
    ("batch_sync_rpc", BATCH_SYNC_RPC_METHODS),
)

assert not any(
    left & right
    for i, (_, left) in enumerate(_RPC_METHOD_CLASSES)
    for _, right in _RPC_METHOD_CLASSES[i + 1:]
), "RPC classes must stay disjoint"

# Mirror of non-vectorized control-plane / working-horizon prefixes in src/atlas_memory/spec/constants.py
SYSTEM_NON_VECTOR_PREFIXES: tuple[str, ...] = (
    "atlas:",
    "sense:",
    "watermark:",
    "checkpoint:",
    "txn:",
    "l0_step:",
    "jepa:",
    "control:",
    "module:",
    "saga:",
)

_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")


def _normalize_exc_msg(msg: str) -> str:
    txt = _HEX_RE.sub("<hex>", str(msg or ""))
    txt = _NUM_RE.sub("<n>", txt)
    txt = _WS_RE.sub(" ", txt).strip()
    return txt[:120]


def read_swallow_ledger_ro(ledger_path: Path | None) -> dict[str, Any]:
    """Read `swallow_ledger.jsonl` strictly read-only, tolerating truncated trailing lines during live writes."""
    if ledger_path is None or not ledger_path.is_file():
        return {
            "available": False,
            "path": str(ledger_path) if ledger_path is not None else "",
            "reason": "missing_file",
            "total_swallowed": 0,
            "partial_lines_skipped": 0,
            "unique_signatures": 0,
            "groups": [],
        }

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    total_swallowed = 0
    partial_lines_skipped = 0
    notes: list[str] = []

    try:
        with ledger_path.open("r", encoding="utf-8", errors="replace") as fp:
            for line_no, raw_line in enumerate(fp, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    partial_lines_skipped += 1
                    notes.append(f"line {line_no} truncated/invalid JSON skipped: {exc.msg}")
                    continue
                if not isinstance(rec, dict):
                    partial_lines_skipped += 1
                    notes.append(f"line {line_no} non-object JSON skipped")
                    continue
                mod = str(rec.get("module") or "unknown")
                exc_type = str(rec.get("exc_type") or "Exception")
                norm_msg = _normalize_exc_msg(str(rec.get("exc_msg") or ""))
                ts = _sf(rec.get("ts"), digits=6)
                sig = (mod, exc_type, norm_msg)
                entry = grouped.get(sig)
                if entry is None:
                    grouped[sig] = {
                        "module": mod,
                        "exc_type": exc_type,
                        "normalized_exc_msg": norm_msg,
                        "count": 1,
                        "first_ts": ts,
                        "last_ts": ts,
                    }
                else:
                    entry["count"] += 1
                    if ts is not None:
                        if entry["first_ts"] is None or ts < entry["first_ts"]:
                            entry["first_ts"] = ts
                        if entry["last_ts"] is None or ts > entry["last_ts"]:
                            entry["last_ts"] = ts
                total_swallowed += 1
    except OSError as exc:
        return {
            "available": False,
            "path": str(ledger_path),
            "reason": f"read_error:{type(exc).__name__}:{exc}",
            "total_swallowed": total_swallowed,
            "partial_lines_skipped": partial_lines_skipped,
            "unique_signatures": len(grouped),
            "groups": [],
        }

    groups = sorted(
        grouped.values(),
        key=lambda g: (-int(g["count"]), g["module"], g["exc_type"]),
    )
    return {
        "available": True,
        "path": str(ledger_path),
        "total_swallowed": total_swallowed,
        "partial_lines_skipped": partial_lines_skipped,
        "unique_signatures": len(groups),
        "groups": groups,
        "notes": notes,
    }


def _decode_zst_msgpack(path: Path) -> tuple[str, dict[str, Any] | None, str | None]:
    if not path.is_file():
        return "missing", None, "missing_file"
    import msgspec
    import zstandard as zstd

    try:
        dctx = zstd.ZstdDecompressor()
        raw = dctx.decompress(path.read_bytes())
        obj = msgspec.msgpack.decode(raw)
        if not isinstance(obj, dict):
            return "error", None, f"unexpected_payload_type:{type(obj).__name__}"
        return "ok", obj, None
    except (OSError, zstd.ZstdError, msgspec.DecodeError, ValueError, TypeError) as exc:
        return "error", None, f"{type(exc).__name__}: {exc}"


def _matrix_stats(
    raw_bytes: bytes | bytearray | None,
    shape: list[int] | tuple[int, ...] | None,
    dtype_str: str = "float64",
    *,
    compute_ortho: bool = False,
) -> dict[str, Any]:
    if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
        return {"available": False, "reason": "missing_or_empty_bytes"}
    try:
        dt = np.dtype(dtype_str or "float64")
        arr = np.frombuffer(raw_bytes, dtype=dt)
        if shape and len(shape) == 2 and int(shape[0]) * int(shape[1]) == arr.size:
            mat = arr.reshape((int(shape[0]), int(shape[1]))).astype(np.float64, copy=False)
        else:
            side = int(math.isqrt(arr.size))
            if side * side == arr.size and side > 0:
                mat = arr.reshape((side, side)).astype(np.float64, copy=False)
            elif arr.size % 64 == 0:
                mat = arr.reshape((arr.size // 64, 64)).astype(np.float64, copy=False)
            else:
                mat = arr.reshape((1, arr.size)).astype(np.float64, copy=False)

        frob_norm = float(np.linalg.norm(mat, "fro"))
        s = np.linalg.svd(mat, compute_uv=False)
        s_sq = s**2
        total_sq = float(np.sum(s_sq))
        if total_sq > 0.0:
            p = s_sq / total_sq
            p_pos = p[p > 0.0]
            eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        else:
            eff_rank = 0.0

        out: dict[str, Any] = {
            "available": True,
            "shape": [int(mat.shape[0]), int(mat.shape[1])],
            "dtype": str(dt),
            "frob_norm": round(frob_norm, 6),
            "effective_rank": round(eff_rank, 6),
            "s_min": round(float(np.min(s)), 8) if s.size else 0.0,
            "s_max": round(float(np.max(s)), 8) if s.size else 0.0,
        }
        if compute_ortho and mat.ndim == 2:
            gram = mat.T @ mat
            eye = np.eye(gram.shape[0], dtype=np.float64)
            out["ortho_err"] = float(np.linalg.norm(gram - eye, "fro"))
        return out
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def inspect_model_states_ro(atlas_dir: Path | None) -> dict[str, Any]:
    """Read-only Zstd + Msgpack inspection of persisted ATLAS cognitive model states (zero torch)."""
    if atlas_dir is None or not atlas_dir.is_dir():
        return {"available": False, "reason": "missing_atlas_dir"}

    # 1. cognitive_control_state.zst
    st_cog, cog_obj, cog_err = _decode_zst_msgpack(atlas_dir / "cognitive_control_state.zst")
    if st_cog == "ok" and cog_obj is not None:
        frontier = cog_obj.get("open_frontier")
        cog_res: dict[str, Any] = {
            "status": "ok",
            "schema_version": cog_obj.get("schema_version"),
            "regime_low": _sf(cog_obj.get("regime_low"), digits=6),
            "regime_high": _sf(cog_obj.get("regime_high"), digits=6),
            "sleep_cycles_completed": cog_obj.get("sleep_cycles_completed"),
            "conformal_quantile": _sf(cog_obj.get("conformal_quantile"), digits=6),
            "conformal_steps": cog_obj.get("conformal_steps"),
            "conformal_integral": _sf(cog_obj.get("conformal_integral"), digits=6),
            "open_frontier_len": len(frontier) if isinstance(frontier, list) else 0,
        }
    else:
        cog_res = {"status": st_cog, "reason": cog_err}

    # 2. l0_ttt_state.zst
    st_l0, l0_obj, l0_err = _decode_zst_msgpack(atlas_dir / "l0_ttt_state.zst")
    if st_l0 == "ok" and l0_obj is not None:
        l0_res: dict[str, Any] = {
            "status": "ok",
            "step_count": l0_obj.get("step_count"),
            "session_step_count": l0_obj.get("session_step_count"),
            "lifetime_step_count": l0_obj.get("lifetime_step_count"),
            "step_energy_ewma": _sf(l0_obj.get("step_energy_ewma"), digits=6),
            "total_energy": _sf(l0_obj.get("total_energy"), digits=6),
            "w_t_stats": _matrix_stats(
                l0_obj.get("w_t"),
                l0_obj.get("w_t_shape"),
                str(l0_obj.get("w_t_dtype") or "float64"),
            ),
        }
    else:
        l0_res = {"status": st_l0, "reason": l0_err}

    # 3. l1_jepa_hopfield.zst
    st_l1, l1_obj, l1_err = _decode_zst_msgpack(atlas_dir / "l1_jepa_hopfield.zst")
    if st_l1 == "ok" and l1_obj is not None:
        hist = l1_obj.get("hist")
        l1_res: dict[str, Any] = {
            "status": "ok",
            "div": _sf(l1_obj.get("div"), digits=6),
            "vic": _sf(l1_obj.get("vic"), digits=6),
            "f_hier": _sf(l1_obj.get("f_hier"), digits=6),
            "hist_len": len(hist) if isinstance(hist, list) else 0,
            "w_s_stats": _matrix_stats(
                l1_obj.get("w_s"),
                l1_obj.get("w_s_s"),
                str(l1_obj.get("w_s_d") or "float64"),
            ),
        }
    else:
        l1_res = {"status": st_l1, "reason": l1_err}

    # 4. stiefel_projector.zst
    st_st, st_obj, st_err = _decode_zst_msgpack(atlas_dir / "stiefel_projector.zst")
    if st_st == "ok" and st_obj is not None:
        raw_p = st_obj.get("raw_p_512_64")
        shape_p: list[int] | None = st_obj.get("raw_p_512_64_shape")
        if shape_p is None and isinstance(raw_p, (bytes, bytearray)) and len(raw_p) == 512 * 64 * 8:
            shape_p = [512, 64]
        stiefel_res: dict[str, Any] = {
            "status": "ok",
            "seed": st_obj.get("seed"),
            "last_evr_gain": _sf(st_obj.get("last_evr_gain"), digits=8),
            "last_orthogonality_error": _sf(st_obj.get("last_orthogonality_error"), digits=15),
            "adaptation_count": st_obj.get("adaptation_count"),
            "raw_p_512_64_stats": _matrix_stats(
                raw_p,
                shape_p,
                str(st_obj.get("raw_p_512_64_dtype") or "float64"),
                compute_ortho=True,
            ),
        }
    else:
        stiefel_res = {"status": st_st, "reason": st_err}

    return {
        "available": True,
        "atlas_dir": str(atlas_dir),
        "cognitive_control_state": cog_res,
        "l0_ttt_state": l0_res,
        "l1_jepa_hopfield": l1_res,
        "stiefel_projector": stiefel_res,
    }


def classify_rpc_method(method: str | None) -> str:
    """Classify an RPC method into exactly one known class or unclassified."""
    norm = str(method or "").strip().lower()
    for rpc_class, methods in _RPC_METHOD_CLASSES:
        if norm in methods:
            return rpc_class
    return "unclassified_rpc"


_RPC_CLASS_ORDER: tuple[str, ...] = tuple(cls for cls, _ in _RPC_METHOD_CLASSES) + ("unclassified_rpc",)


def rpc_class_expr(method_col: str = "method", alias: str | None = "_rpc_class") -> pl.Expr:
    """Vectorized (Polars) mirror of classify_rpc_method(): one shared taxonomy.

    Normalizes (strip + lowercase) exactly like the Python classifier, so census
    and ring diagnostics can never drift apart on method spelling.
    """
    col = (
        pl.col(method_col)
        .cast(pl.String, strict=False)
        .fill_null("")
        .str.strip_chars()
        .str.to_lowercase()
    )
    expr: pl.Expr = pl.lit("unclassified_rpc")
    for rpc_class, methods in reversed(_RPC_METHOD_CLASSES):
        expr = pl.when(col.is_in(list(methods))).then(pl.lit(rpc_class)).otherwise(expr)
    if alias:
        expr = expr.alias(alias)
    return expr


FUNCTIONAL_REJECT_RE = re.compile(r"reject_ungrounded|smt_unsat|UNSAT|BLOCKED", re.IGNORECASE)
_WRITE_METHODS: frozenset[str] = frozenset({"remember", "atlas_remember", "set", "set_state", "commit_observation", "task_feedback"})


def _functional_reject_cids(ops_write: pl.DataFrame | None, module_events: pl.DataFrame | None) -> set[str]:
    """Collect `cid`s that carry an intended epistemic rejection, not an RPC failure.

    Sources: `ops_write` rows with `outcome == 5` (blocked) or the UNSAT flag set,
    and `module_events` rows whose detail carries BLOCKED/UNSAT/reject_ungrounded.
    """
    cids: set[str] = set()
    if ops_write is not None and ops_write.height and "cid" in ops_write.columns:
        if "outcome" in ops_write.columns:
            blocked = ops_write.filter(pl.col("outcome").cast(pl.Int64, strict=False) == 5)
            cids |= {str(c) for c in blocked["cid"].to_list() if c}
        if "smt_unsat_triggered" in ops_write.columns:
            unsat = ops_write.filter(pl.col("smt_unsat_triggered").cast(pl.Int64, strict=False) > 0)
            cids |= {str(c) for c in unsat["cid"].to_list() if c}
    if module_events is not None and module_events.height and "cid" in module_events.columns:
        detail_col = "detail" if "detail" in module_events.columns else None
        if detail_col is not None:
            ev = module_events.filter(
                pl.col(detail_col).cast(pl.String, strict=False).fill_null("").str.contains(FUNCTIONAL_REJECT_RE.pattern)
            )
            cids |= {str(c) for c in ev["cid"].to_list() if c}
    return cids


def summarize_ops_rpc(
    ops_rpc: pl.DataFrame,
    ops_write: pl.DataFrame | None = None,
    module_events: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Break down `ops_rpc` by `(method, status, rpc_class)`, surfacing unclassified methods.

    Splits real RPC failures (`rpc_errors`: transport/handler failures) from
    intended epistemic rejections (`functional_rejects`: blocked / smt_unsat /
    reject_ungrounded correlated by `cid` against `ops_write` / `module_events`).
    """
    if ops_rpc is None or ops_rpc.height == 0 or "method" not in ops_rpc.columns:
        return {
            "total_rows": 0,
            "class_counts": {rpc_class: 0 for rpc_class in _RPC_CLASS_ORDER},
            "by_method_status": [],
            "unclassified_rpc": [],
            "rpc_errors": {"total_errors": 0, "by_method": []},
            "functional_rejects": {"total_rejects": 0, "by_method": []},
        }

    df = ops_rpc.with_columns([
        pl.col("method").cast(pl.String, strict=False).fill_null("").str.strip_chars().alias("_method_clean"),
        (
            pl.col("status").cast(pl.String, strict=False).fill_null("").str.strip_chars().str.to_lowercase()
            if "status" in ops_rpc.columns
            else pl.lit("unknown")
        ).alias("_status_clean"),
        (
            pl.col("latency_ms").cast(pl.Float64, strict=False).fill_null(0.0)
            if "latency_ms" in ops_rpc.columns
            else pl.lit(0.0, dtype=pl.Float64)
        ).alias("_lat_ms"),
    ]).with_columns([
        rpc_class_expr("_method_clean"),
        (
            (pl.col("_status_clean") == "error")
            | (
                pl.col("outcome").cast(pl.Int64, strict=False) == 8
                if "outcome" in ops_rpc.columns
                else pl.lit(False)
            )
            | (
                pl.col("outcome").cast(pl.String, strict=False).str.to_lowercase() == "error"
                if "outcome" in ops_rpc.columns
                else pl.lit(False)
            )
        ).alias("_is_error"),
    ])

    class_counts = {rpc_class: 0 for rpc_class in _RPC_CLASS_ORDER}
    for row in df.group_by("_rpc_class").len().to_dicts():
        class_counts[str(row["_rpc_class"])] = int(row["len"])

    grouped = (
        df.group_by(["_method_clean", "_status_clean", "_rpc_class"])
        .agg([
            pl.len().alias("n"),
            pl.col("_lat_ms").quantile(0.50).alias("p50_ms"),
            pl.col("_lat_ms").quantile(0.95).alias("p95_ms"),
            pl.col("_lat_ms").max().alias("max_ms"),
            pl.col("_lat_ms").sum().alias("total_ms"),
        ])
        .sort(["n", "p95_ms"], descending=[True, True])
    )
    by_method_status = [
        {
            "method": str(r["_method_clean"]),
            "status": str(r["_status_clean"]),
            "rpc_class": str(r["_rpc_class"]),
            "n": int(r["n"]),
            "p50_ms": _sf(r["p50_ms"], digits=3),
            "p95_ms": _sf(r["p95_ms"], digits=3),
            "max_ms": _sf(r["max_ms"], digits=3),
            "total_ms": _sf(r["total_ms"], digits=3),
        }
        for r in grouped.to_dicts()
    ]

    unclassified_df = (
        df.filter(pl.col("_rpc_class") == "unclassified_rpc")
        .group_by("_method_clean")
        .agg([
            pl.len().alias("n"),
            pl.col("_lat_ms").quantile(0.95).alias("p95_ms"),
        ])
        .sort("n", descending=True)
    )
    unclassified_rpc = [
        {"method": str(r["_method_clean"]), "n": int(r["n"]), "p95_ms": _sf(r["p95_ms"], digits=3)}
        for r in unclassified_df.to_dicts()
    ]

    reject_cids = _functional_reject_cids(ops_write, module_events)
    df = df.with_columns(
        pl.col("_status_clean").str.contains("reject|blocked").fill_null(False).alias("_status_reject")
    )
    if "cid" in df.columns:
        df = df.with_columns(
            pl.col("cid")
            .cast(pl.String, strict=False)
            .is_in(sorted(reject_cids))
            .fill_null(False)
            .alias("_cid_reject")
        )
    else:
        df = df.with_columns(pl.lit(False).alias("_cid_reject"))
    df = df.with_columns(
        [
            (pl.col("_cid_reject") & pl.col("_method_clean").is_in(sorted(_WRITE_METHODS))).alias("_cid_write_reject"),
        ]
    ).with_columns(
        (pl.col("_status_reject") | pl.col("_cid_write_reject")).alias("_fn_reject")
    )

    fn_df = df.filter(pl.col("_fn_reject"))
    hard_err_df = df.filter(pl.col("_is_error") & ~pl.col("_fn_reject"))
    total_errors = int(hard_err_df.height)
    total_rejects = int(fn_df.height)

    def _by_method(frame_in: pl.DataFrame) -> list[dict[str, Any]]:
        if frame_in.height == 0:
            return []
        grouped_m = (
            frame_in.group_by("_method_clean")
            .agg([
                pl.len().alias("count"),
                pl.col("_lat_ms").quantile(0.95).alias("p95_ms"),
            ])
            .sort("count", descending=True)
        )
        return [
            {"method": str(r["_method_clean"]), "count": int(r["count"]), "p95_ms": _sf(r["p95_ms"], digits=3)}
            for r in grouped_m.to_dicts()
        ]

    err_by_method = _by_method(hard_err_df)
    reject_by_method = _by_method(fn_df)

    return {
        "total_rows": int(df.height),
        "class_counts": class_counts,
        "by_method_status": by_method_status,
        "unclassified_rpc": unclassified_rpc,
        "rpc_errors": {
            "total_errors": total_errors,
            "by_method": err_by_method,
        },
        "functional_rejects": {
            "total_rejects": total_rejects,
            "by_method": reject_by_method,
        },
    }


def _empty_cid_trace_coverage() -> dict[str, Any]:
    return {
        "total_recalls": 0,
        "rpc_matched": 0,
        "rpc_pct": 0.0,
        "state_ticks_matched": 0,
        "state_ticks_pct": 0.0,
        "module_events_matched": 0,
        "module_events_pct": 0.0,
    }


def build_cid_recall_trace(bundle: TelemetryBundle) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build a strict 1:1 cross-ring trace rooted at `ops_recall` joined by `cid` without fanout."""
    rec = bundle.ops_recall
    if rec is None or rec.height == 0:
        return pl.DataFrame(), _empty_cid_trace_coverage()

    n_rec = rec.height
    base = rec.with_row_index("_rec_idx")
    if "cid" in base.columns:
        base = base.with_columns(
            pl.col("cid").cast(pl.String, strict=False).fill_null("").str.strip_chars().alias("_cid_key")
        )
    else:
        base = base.with_columns(pl.lit("").alias("_cid_key"))

    if "pid" not in base.columns:
        base = base.with_columns(pl.lit(0, dtype=pl.Int64).alias("pid"))
    if "seq_id" not in base.columns:
        base = base.with_columns(pl.lit(0, dtype=pl.Int64).alias("seq_id"))

    # 1. 1:1 ops_rpc join by cid
    rpc_df = bundle.ops_rpc
    if rpc_df is not None and rpc_df.height > 0 and "cid" in rpc_df.columns:
        rpc_prep = (
            rpc_df.with_columns(
                pl.col("cid").cast(pl.String, strict=False).fill_null("").str.strip_chars().alias("_cid_key")
            )
            .filter(pl.col("_cid_key") != "")
        )
        if rpc_prep.height > 0:
            rpc_prep = rpc_prep.with_columns([
                (
                    pl.col("method").cast(pl.String, strict=False).fill_null("")
                    if "method" in rpc_prep.columns
                    else pl.lit("")
                ).alias("_rpc_method"),
                (
                    pl.col("status").cast(pl.String, strict=False).fill_null("").str.to_lowercase()
                    if "status" in rpc_prep.columns
                    else pl.lit("")
                ).alias("_rpc_status"),
                (
                    pl.col("latency_ms").cast(pl.Float64, strict=False)
                    if "latency_ms" in rpc_prep.columns
                    else pl.lit(None, dtype=pl.Float64)
                ).alias("_rpc_lat"),
                (
                    (pl.col("status").cast(pl.String, strict=False).str.to_lowercase() == "error")
                    if "status" in rpc_prep.columns
                    else pl.lit(False)
                ).alias("_err_st"),
                (
                    (pl.col("outcome").cast(pl.Int64, strict=False) == 8)
                    if "outcome" in rpc_prep.columns
                    else pl.lit(False)
                ).alias("_err_out"),
            ]).with_columns([
                (pl.col("_err_st").fill_null(False) | pl.col("_err_out").fill_null(False)).alias("_rpc_error"),
                pl.col("_rpc_method").str.to_lowercase().is_in(["prefetch", "atlas_recall", "recall"]).alias("_prefer_rec_rpc"),
            ])
            rpc_1to1 = (
                rpc_prep.sort(["_cid_key", "_prefer_rec_rpc"], descending=[False, True])
                .group_by("_cid_key", maintain_order=True)
                .agg([
                    pl.col("_rpc_method").first().alias("rpc_method"),
                    pl.col("_rpc_status").first().alias("rpc_status"),
                    pl.col("_rpc_lat").max().alias("rpc_latency_ms"),
                    pl.col("_rpc_error").any().alias("rpc_error"),
                    pl.lit(True).alias("rpc_matched"),
                ])
            )
            base = base.join(rpc_1to1, on="_cid_key", how="left")
        else:
            base = base.with_columns([
                pl.lit(None, dtype=pl.String).alias("rpc_method"),
                pl.lit(None, dtype=pl.String).alias("rpc_status"),
                pl.lit(None, dtype=pl.Float64).alias("rpc_latency_ms"),
                pl.lit(False).alias("rpc_error"),
                pl.lit(False).alias("rpc_matched"),
            ])
    else:
        base = base.with_columns([
            pl.lit(None, dtype=pl.String).alias("rpc_method"),
            pl.lit(None, dtype=pl.String).alias("rpc_status"),
            pl.lit(None, dtype=pl.Float64).alias("rpc_latency_ms"),
            pl.lit(False).alias("rpc_error"),
            pl.lit(False).alias("rpc_matched"),
        ])
    base = base.with_columns([
        pl.col("rpc_matched").fill_null(False),
        pl.col("rpc_error").fill_null(False),
    ])

    # 2. 1:1 state_ticks join by (pid, cid_hex), tie-broken deterministically by event_kind==1 then |st.seq_id - rec.seq_id|
    st_df = bundle.state_ticks
    st_cid_col = "cid_hex" if (st_df is not None and "cid_hex" in st_df.columns) else "cid"
    if st_df is not None and st_df.height > 0 and st_cid_col in st_df.columns:
        st_prep = st_df.with_columns([
            (pl.col("pid").cast(pl.Int64, strict=False) if "pid" in st_df.columns else pl.lit(0, dtype=pl.Int64)).alias("_st_pid"),
            pl.col(st_cid_col).cast(pl.String, strict=False).fill_null("").str.strip_chars().alias("_cid_key"),
            (pl.col("seq_id").cast(pl.Int64, strict=False).fill_null(0) if "seq_id" in st_df.columns else pl.lit(0, dtype=pl.Int64)).alias("_st_seq"),
            (
                (pl.col("event_kind").cast(pl.Int64, strict=False) == 1)
                if "event_kind" in st_df.columns
                else pl.lit(False)
            ).alias("_prefer_ek1"),
            (pl.col("regime_id").cast(pl.Int64, strict=False) if "regime_id" in st_df.columns else pl.lit(None, dtype=pl.Int64)).alias("st_regime_id"),
            (
                pl.col("free_energy_nats").cast(pl.Float64, strict=False)
                if "free_energy_nats" in st_df.columns
                else pl.lit(None, dtype=pl.Float64)
            ).alias("st_free_energy_nats"),
            (
                pl.col("jepa_cosine_dist").cast(pl.Float64, strict=False)
                if "jepa_cosine_dist" in st_df.columns
                else pl.lit(None, dtype=pl.Float64)
            ).alias("st_jepa_cosine_dist"),
            (pl.col("u_alea_nats").cast(pl.Float64, strict=False) if "u_alea_nats" in st_df.columns else pl.lit(None, dtype=pl.Float64)).alias("st_u_alea_nats"),
            (pl.col("u_epist_nats").cast(pl.Float64, strict=False) if "u_epist_nats" in st_df.columns else pl.lit(None, dtype=pl.Float64)).alias("st_u_epist_nats"),
            (
                pl.col("u_contra_nats").cast(pl.Float64, strict=False)
                if "u_contra_nats" in st_df.columns
                else pl.lit(None, dtype=pl.Float64)
            ).alias("st_u_contra_nats"),
        ]).filter(pl.col("_cid_key") != "")

        if st_prep.height > 0:
            rec_keys = base.select([
                pl.col("_rec_idx"),
                pl.col("pid").cast(pl.Int64, strict=False).alias("_st_pid"),
                pl.col("_cid_key"),
                pl.col("seq_id").cast(pl.Int64, strict=False).fill_null(0).alias("_rec_seq"),
            ]).filter(pl.col("_cid_key") != "")
            st_cols = [
                "_st_pid",
                "_cid_key",
                "_st_seq",
                "_prefer_ek1",
                "st_regime_id",
                "st_free_energy_nats",
                "st_jepa_cosine_dist",
                "st_u_alea_nats",
                "st_u_epist_nats",
                "st_u_contra_nats",
            ]
            # One canonical row per (pid, cid, seq): event_kind==1 wins, exactly as the
            # final selection order below prefers it. Keeps the asof right side key-unique.
            st_c = (
                st_prep.select(st_cols)
                .sort(
                    ["_st_pid", "_cid_key", "_st_seq", "_prefer_ek1"],
                    descending=[False, False, False, True],
                    nulls_last=True,
                    maintain_order=True,
                )
                .unique(subset=["_st_pid", "_cid_key", "_st_seq"], keep="first", maintain_order=True)
                .sort(["_st_pid", "_cid_key", "_st_seq"], maintain_order=True)
            )
            rec_sorted = rec_keys.sort(["_st_pid", "_cid_key", "_rec_seq"], maintain_order=True)
            # Nearest-by-seq candidates via join_asof (backward + forward) on the full set
            # AND on the event_kind==1 subset. The inner (pid, cid) join used to fan out
            # quadratically when many recalls share a cid (3k x 6k = 18M rows -> ~4 s sort
            # just to keep 3k rows), so the argmin is now taken over <= 4 candidates per
            # recall that still contain the winner under the (ek1, |dseq|, seq) ordering.
            cand_parts: list[pl.DataFrame] = []
            for frame in (st_c, st_c.filter(pl.col("_prefer_ek1").fill_null(False))):
                if frame.height == 0:
                    continue
                for strategy in ("backward", "forward"):
                    cand_parts.append(
                        rec_sorted.join_asof(
                            frame,
                            left_on="_rec_seq",
                            right_on="_st_seq",
                            by=["_st_pid", "_cid_key"],
                            strategy=strategy,
                            check_sortedness=False,
                        )
                    )
            cand = (
                pl.concat(cand_parts, how="vertical").filter(pl.col("_st_seq").is_not_null())
                if cand_parts
                else rec_keys.head(0)
            )
            if cand.height > 0:
                best_st = (
                    cand.with_columns((pl.col("_st_seq") - pl.col("_rec_seq")).abs().alias("_seq_dist"))
                    .sort(["_rec_idx", "_prefer_ek1", "_seq_dist", "_st_seq"], descending=[False, True, False, False], nulls_last=True)
                    .unique(subset=["_rec_idx"], keep="first")
                    .select([
                        "_rec_idx",
                        "st_regime_id",
                        "st_free_energy_nats",
                        "st_jepa_cosine_dist",
                        "st_u_alea_nats",
                        "st_u_epist_nats",
                        "st_u_contra_nats",
                        pl.lit(True).alias("st_matched"),
                    ])
                )
                base = base.join(best_st, on="_rec_idx", how="left")
            else:
                base = base.with_columns([
                    pl.lit(None, dtype=pl.Int64).alias("st_regime_id"),
                    pl.lit(None, dtype=pl.Float64).alias("st_free_energy_nats"),
                    pl.lit(None, dtype=pl.Float64).alias("st_jepa_cosine_dist"),
                    pl.lit(None, dtype=pl.Float64).alias("st_u_alea_nats"),
                    pl.lit(None, dtype=pl.Float64).alias("st_u_epist_nats"),
                    pl.lit(None, dtype=pl.Float64).alias("st_u_contra_nats"),
                    pl.lit(False).alias("st_matched"),
                ])
        else:
            base = base.with_columns([
                pl.lit(None, dtype=pl.Int64).alias("st_regime_id"),
                pl.lit(None, dtype=pl.Float64).alias("st_free_energy_nats"),
                pl.lit(None, dtype=pl.Float64).alias("st_jepa_cosine_dist"),
                pl.lit(None, dtype=pl.Float64).alias("st_u_alea_nats"),
                pl.lit(None, dtype=pl.Float64).alias("st_u_epist_nats"),
                pl.lit(None, dtype=pl.Float64).alias("st_u_contra_nats"),
                pl.lit(False).alias("st_matched"),
            ])
    else:
        base = base.with_columns([
            pl.lit(None, dtype=pl.Int64).alias("st_regime_id"),
            pl.lit(None, dtype=pl.Float64).alias("st_free_energy_nats"),
            pl.lit(None, dtype=pl.Float64).alias("st_jepa_cosine_dist"),
            pl.lit(None, dtype=pl.Float64).alias("st_u_alea_nats"),
            pl.lit(None, dtype=pl.Float64).alias("st_u_epist_nats"),
            pl.lit(None, dtype=pl.Float64).alias("st_u_contra_nats"),
            pl.lit(False).alias("st_matched"),
        ])
    base = base.with_columns(pl.col("st_matched").fill_null(False))

    # 3. 1:1 module_events aggregation by cid
    me_df = bundle.module_events
    if me_df is not None and me_df.height > 0 and "cid" in me_df.columns:
        me_prep = (
            me_df.with_columns([
                pl.col("cid").cast(pl.String, strict=False).fill_null("").str.strip_chars().alias("_cid_key"),
                (
                    pl.col("level").cast(pl.String, strict=False).fill_null("").str.to_lowercase()
                    if "level" in me_df.columns
                    else pl.lit("")
                ).alias("_lvl"),
                (
                    pl.col("tag").cast(pl.String, strict=False).fill_null("")
                    if "tag" in me_df.columns
                    else pl.lit("")
                ).alias("_tag"),
            ])
            .filter(pl.col("_cid_key") != "")
        )
        if me_prep.height > 0:
            me_agg = me_prep.group_by("_cid_key", maintain_order=True).agg([
                pl.len().cast(pl.Int64).alias("me_event_count"),
                (pl.col("_lvl") == "warning").sum().cast(pl.Int64).alias("me_warn_count"),
                pl.col("_lvl").is_in(["error", "critical"]).sum().cast(pl.Int64).alias("me_error_count"),
                pl.col("_tag").drop_nulls().unique().sort().alias("me_tags"),
                (pl.col("_tag") == "CALIB:disabled").any().alias("me_calib_disabled"),
                pl.lit(True).alias("me_matched"),
            ])
            base = base.join(me_agg, on="_cid_key", how="left")
        else:
            base = base.with_columns([
                pl.lit(0, dtype=pl.Int64).alias("me_event_count"),
                pl.lit(0, dtype=pl.Int64).alias("me_warn_count"),
                pl.lit(0, dtype=pl.Int64).alias("me_error_count"),
                pl.lit([], dtype=pl.List(pl.String)).alias("me_tags"),
                pl.lit(False).alias("me_calib_disabled"),
                pl.lit(False).alias("me_matched"),
            ])
    else:
        base = base.with_columns([
            pl.lit(0, dtype=pl.Int64).alias("me_event_count"),
            pl.lit(0, dtype=pl.Int64).alias("me_warn_count"),
            pl.lit(0, dtype=pl.Int64).alias("me_error_count"),
            pl.lit([], dtype=pl.List(pl.String)).alias("me_tags"),
            pl.lit(False).alias("me_calib_disabled"),
            pl.lit(False).alias("me_matched"),
        ])

    base = (
        base.with_columns([
            pl.col("me_event_count").fill_null(0),
            pl.col("me_warn_count").fill_null(0),
            pl.col("me_error_count").fill_null(0),
            pl.col("me_calib_disabled").fill_null(False),
            pl.col("me_matched").fill_null(False),
        ])
        .sort("_rec_idx")
        .drop(["_rec_idx", "_cid_key"])
    )

    if base.height != n_rec:
        raise AssertionError(f"cid trace fanout invariant violated: {base.height} != {n_rec}")

    rpc_matched = int(base.get_column("rpc_matched").sum())
    st_matched = int(base.get_column("st_matched").sum())
    me_matched = int(base.get_column("me_matched").sum())
    denom = float(max(1, n_rec))
    coverage = {
        "total_recalls": int(n_rec),
        "rpc_matched": rpc_matched,
        "rpc_pct": round(100.0 * rpc_matched / denom, 4),
        "state_ticks_matched": st_matched,
        "state_ticks_pct": round(100.0 * st_matched / denom, 4),
        "module_events_matched": me_matched,
        "module_events_pct": round(100.0 * me_matched / denom, 4),
    }
    return base, coverage


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[/\\][^\s'\"]+")
_UNIX_PATH_RE = re.compile(r"/(?:home|users|tmp|var|etc|workspace)/[^\s'\"]+", re.IGNORECASE)
_GUARD_KEY_RE = re.compile(r"key=['\"]?([^\s'\"]+)")
_LONG_DIGITS_RE = re.compile(r"\d{4,}")


def redact_pii_str(text: str, max_len: int = 120) -> str:
    """Deterministically redact emails, filesystem paths, and long IDs from keys or details."""
    s = str(text or "")
    s = _EMAIL_RE.sub("<email>", s)
    s = _WIN_PATH_RE.sub("<path>", s)
    s = _UNIX_PATH_RE.sub("<path>", s)
    s = _HEX_RE.sub("<hex>", s)
    s = _LONG_DIGITS_RE.sub("<id>", s)
    s = _WS_RE.sub(" ", s).strip()
    return s[:max_len]


def _tables_from_input(bundle_or_tables: Any) -> dict[str, pl.DataFrame]:
    if isinstance(bundle_or_tables, dict):
        return {
            name: (bundle_or_tables.get(name) if isinstance(bundle_or_tables.get(name), pl.DataFrame) else pl.DataFrame())
            for name in TELEMETRY_TABLES
        }
    if hasattr(bundle_or_tables, "tables") and callable(bundle_or_tables.tables):
        tbls = bundle_or_tables.tables()
        return {
            name: (tbls.get(name) if isinstance(tbls.get(name), pl.DataFrame) else pl.DataFrame())
            for name in TELEMETRY_TABLES
        }
    return {
        name: (
            getattr(bundle_or_tables, name)
            if isinstance(getattr(bundle_or_tables, name, None), pl.DataFrame)
            else pl.DataFrame()
        )
        for name in TELEMETRY_TABLES
    }


def compute_window_metadata(bundle_or_tables: Any) -> dict[str, Any]:
    """Compute UTC time span, duration in hours, and event rates per min across all 7 telemetry rings."""
    tables = _tables_from_input(bundle_or_tables)
    row_counts = {name: int(tables[name].height) for name in TELEMETRY_TABLES}
    min_ts: float | None = None
    max_ts: float | None = None

    for name in TELEMETRY_TABLES:
        df = tables[name]
        if df.height == 0 or "epoch_s" not in df.columns:
            continue
        ep = df.get_column("epoch_s").cast(pl.Float64, strict=False)
        valid = ep.filter(ep.is_finite() & (ep > 0.0))
        if valid.len() == 0:
            continue
        t_lo = float(valid.min())  # type: ignore[arg-type]
        t_hi = float(valid.max())  # type: ignore[arg-type]
        if min_ts is None or t_lo < min_ts:
            min_ts = t_lo
        if max_ts is None or t_hi > max_ts:
            max_ts = t_hi

    if min_ts is None or max_ts is None:
        return {
            "window_start_utc": None,
            "window_end_utc": None,
            "min_epoch_s": None,
            "max_epoch_s": None,
            "duration_seconds": 0.0,
            "duration_hours": 0.0,
            "row_counts": row_counts,
            "events_per_min_by_ring": {name: 0.0 for name in TELEMETRY_TABLES},
        }

    dur_s = max(0.0, max_ts - min_ts)
    dur_h = dur_s / 3600.0
    dur_min = dur_s / 60.0
    rates = {
        name: round(float(row_counts[name]) / dur_min, 4) if dur_min > 1e-6 else 0.0
        for name in TELEMETRY_TABLES
    }
    return {
        "window_start_utc": datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat(),
        "window_end_utc": datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat(),
        "min_epoch_s": round(min_ts, 3),
        "max_epoch_s": round(max_ts, 3),
        "duration_seconds": round(dur_s, 3),
        "duration_hours": round(dur_h, 4),
        "row_counts": row_counts,
        "events_per_min_by_ring": rates,
    }


def _decode_str_or_int(col_expr: pl.Expr, int_map: dict[int, str], default: str = "unknown") -> pl.Expr:
    str_cast = col_expr.cast(pl.String, strict=False).str.strip_chars()
    int_cast = col_expr.cast(pl.Int64, strict=False)
    mapped_int = int_cast.replace_strict(int_map, default=None, return_dtype=pl.String)
    return (
        pl.when(mapped_int.is_not_null())
        .then(mapped_int)
        .when(str_cast.is_not_null() & (str_cast != ""))
        .then(str_cast)
        .otherwise(pl.lit(default))
    )


_STATE_METRICS: tuple[str, ...] = (
    "free_energy_nats",
    "jepa_cosine_dist",
    "jepa_divergence",
    "effective_rank",
    "coh_l0_l1",
    "ttt_step_energy",
)


def _stratify_state_group(df: pl.DataFrame, group_col: str, id_col_out: str, name_col_out: str, mapping: dict[int, str], total: int) -> list[dict[str, Any]]:
    if group_col not in df.columns:
        return []
    present_metrics = [m for m in _STATE_METRICS if m in df.columns]
    prep = df.with_columns([
        df.get_column(group_col).cast(pl.Int64, strict=False).alias("_gid"),
        _decode_str_or_int(pl.col(group_col), mapping, "UNKNOWN").alias("_gname"),
        *[pl.col(m).cast(pl.Float64, strict=False).fill_nan(None).alias(m) for m in present_metrics],
    ])
    aggs: list[pl.Expr] = [
        pl.len().alias("n"),
        pl.col("_gid").first().alias("_gid_first"),
    ]
    for m in present_metrics:
        aggs.append(pl.col(m).quantile(0.50).alias(f"{m}__p50"))
        aggs.append(pl.col(m).quantile(0.95).alias(f"{m}__p95"))
    grouped = prep.group_by("_gname").agg(aggs).sort("n", descending=True)

    rows_out: list[dict[str, Any]] = []
    denom = float(max(1, total))
    for r in grouped.to_dicts():
        n_val = int(r["n"])
        metrics_dict = {
            m: {
                "p50": _sf(r.get(f"{m}__p50"), digits=4),
                "p95": _sf(r.get(f"{m}__p95"), digits=4),
            }
            for m in present_metrics
        }
        rows_out.append({
            id_col_out: r.get("_gid_first"),
            name_col_out: str(r["_gname"]),
            "n": n_val,
            "share_pct": round(100.0 * n_val / denom, 2),
            "metrics": metrics_dict,
        })
    return rows_out


def stratify_state_ticks(state_ticks: pl.DataFrame) -> dict[str, Any]:
    """Stratify state_ticks by `regime_id` and `lifecycle_phase` with p50/p95 for core state metrics."""
    if state_ticks is None or state_ticks.height == 0:
        return {"total_rows": 0, "by_regime": [], "by_lifecycle_phase": []}
    total = int(state_ticks.height)
    return {
        "total_rows": total,
        "by_regime": _stratify_state_group(state_ticks, "regime_id", "regime_id", "regime_name", REGIME_NAMES, total),
        "by_lifecycle_phase": _stratify_state_group(state_ticks, "lifecycle_phase", "lifecycle_phase", "phase_name", LIFECYCLE_NAMES, total),
    }


def _bool_expr(df: pl.DataFrame, col_name: str) -> pl.Expr:
    dtype = df.schema.get(col_name)
    if dtype == pl.Boolean:
        return pl.col(col_name).fill_null(False)
    if dtype is not None and dtype.is_numeric():
        return pl.col(col_name).cast(pl.Float64, strict=False).fill_null(0.0) != 0.0
    return (
        pl.col(col_name)
        .cast(pl.String, strict=False)
        .fill_null("")
        .str.strip_chars()
        .str.to_lowercase()
        .is_in(["true", "1", "yes", "hit"])
    )


def _recall_group_table(df: pl.DataFrame, key_expr: pl.Expr, key_name: str, total: int, as_bool: bool = False) -> list[dict[str, Any]]:
    has_lat = "latency_ms" in df.columns
    has_gat = "span_gather_ms" in df.columns
    has_onx = "span_onnx_q_ms" in df.columns
    has_top = "gate_top_score" in df.columns
    has_out = "outcome" in df.columns
    has_dec = "decision" in df.columns

    prep = df.with_columns([
        key_expr.alias("_gkey"),
        (pl.col("latency_ms").cast(pl.Float64, strict=False).fill_nan(None) if has_lat else pl.lit(None, dtype=pl.Float64)).alias("_lat"),
        (pl.col("span_gather_ms").cast(pl.Float64, strict=False).fill_nan(None) if has_gat else pl.lit(None, dtype=pl.Float64)).alias("_gat"),
        (pl.col("span_onnx_q_ms").cast(pl.Float64, strict=False).fill_nan(None) if has_onx else pl.lit(None, dtype=pl.Float64)).alias("_onx"),
        (pl.col("gate_top_score").cast(pl.Float64, strict=False).fill_nan(None) if has_top else pl.lit(None, dtype=pl.Float64)).alias("_top"),
        (
            (
                (pl.col("outcome").cast(pl.Int64, strict=False).fill_null(-1) == 2)
                | (pl.col("outcome").cast(pl.String, strict=False).fill_null("").str.to_lowercase() == "admitted")
            )
            if has_out
            else (
                (
                    (pl.col("decision").cast(pl.Int64, strict=False).fill_null(-1) == 1)
                    | (pl.col("decision").cast(pl.String, strict=False).fill_null("").str.to_uppercase() == "ADMIT")
                )
                if has_dec
                else pl.lit(False)
            )
        )
        .cast(pl.Float64)
        .alias("_adm"),
    ])
    grouped = (
        prep.group_by("_gkey")
        .agg([
            pl.len().alias("n"),
            pl.col("_lat").quantile(0.50).alias("latency_p50_ms"),
            pl.col("_lat").quantile(0.95).alias("latency_p95_ms"),
            pl.col("_gat").quantile(0.50).alias("gather_p50_ms"),
            pl.col("_gat").quantile(0.95).alias("gather_p95_ms"),
            pl.col("_onx").quantile(0.50).alias("onnx_q_p50_ms"),
            pl.col("_onx").quantile(0.95).alias("onnx_q_p95_ms"),
            pl.col("_top").quantile(0.50).alias("top_score_p50"),
            pl.col("_adm").mean().alias("admission_rate"),
        ])
        .sort("n", descending=True)
    )
    denom = float(max(1, total))
    out: list[dict[str, Any]] = []
    for r in grouped.to_dicts():
        n_val = int(r["n"])
        raw_k = r["_gkey"]
        k_val: Any = bool(raw_k) if as_bool and raw_k is not None else raw_k
        out.append({
            key_name: k_val,
            "n": n_val,
            "share_pct": round(100.0 * n_val / denom, 2),
            "latency_p50_ms": _sf(r["latency_p50_ms"], digits=3),
            "latency_p95_ms": _sf(r["latency_p95_ms"], digits=3),
            "gather_p50_ms": _sf(r["gather_p50_ms"], digits=3),
            "gather_p95_ms": _sf(r["gather_p95_ms"], digits=3),
            "onnx_q_p50_ms": _sf(r["onnx_q_p50_ms"], digits=3),
            "onnx_q_p95_ms": _sf(r["onnx_q_p95_ms"], digits=3),
            "top_score_p50": _sf(r["top_score_p50"], digits=4),
            "admission_rate": _sf(r["admission_rate"], digits=4),
        })
    return out


def stratify_ops_recall(ops_recall: pl.DataFrame) -> dict[str, Any]:
    """Stratify ops_recall by gate_reason, query_type, voc_regime, and onnx_q_cache_hit."""
    if ops_recall is None or ops_recall.height == 0:
        return {
            "total_rows": 0,
            "by_gate_reason": [],
            "by_query_type": [],
            "by_voc_regime": [],
            "by_cache_hit": [],
            "cache_summary": {"cache_hit_rate": None, "onnx_q_speedup_ms": None, "latency_delta_ms": None},
        }
    total = int(ops_recall.height)
    cols = set(ops_recall.columns)

    by_gate_reason = (
        _recall_group_table(
            ops_recall,
            pl.col("gate_reason").cast(pl.String, strict=False).fill_null("unknown").str.strip_chars(),
            "gate_reason",
            total,
        )
        if "gate_reason" in cols
        else []
    )
    by_query_type = (
        _recall_group_table(
            ops_recall,
            _decode_str_or_int(pl.col("query_type"), QUERY_TYPE_NAMES, "unknown"),
            "query_type",
            total,
        )
        if "query_type" in cols
        else []
    )
    by_voc_regime = (
        _recall_group_table(
            ops_recall,
            _decode_str_or_int(pl.col("voc_regime"), VOC_REGIME_NAMES, "unknown"),
            "voc_regime",
            total,
        )
        if "voc_regime" in cols
        else []
    )
    by_cache_hit = (
        _recall_group_table(
            ops_recall,
            _bool_expr(ops_recall, "onnx_q_cache_hit"),
            "cache_hit",
            total,
            as_bool=True,
        )
        if "onnx_q_cache_hit" in cols
        else []
    )

    hit_row = next((r for r in by_cache_hit if r["cache_hit"] is True), None)
    miss_row = next((r for r in by_cache_hit if r["cache_hit"] is False), None)
    hit_rate = round(float(hit_row["n"]) / float(total), 4) if hit_row else (0.0 if by_cache_hit else None)
    onx_speedup: float | None = None
    lat_delta: float | None = None
    if hit_row and miss_row:
        if hit_row["onnx_q_p50_ms"] is not None and miss_row["onnx_q_p50_ms"] is not None:
            onx_speedup = round(float(miss_row["onnx_q_p50_ms"]) - float(hit_row["onnx_q_p50_ms"]), 3)
        if hit_row["latency_p50_ms"] is not None and miss_row["latency_p50_ms"] is not None:
            lat_delta = round(float(miss_row["latency_p50_ms"]) - float(hit_row["latency_p50_ms"]), 3)

    return {
        "total_rows": total,
        "by_gate_reason": by_gate_reason,
        "by_query_type": by_query_type,
        "by_voc_regime": by_voc_regime,
        "by_cache_hit": by_cache_hit,
        "cache_summary": {
            "cache_hit_rate": hit_rate,
            "onnx_q_speedup_ms": onx_speedup,
            "latency_delta_ms": lat_delta,
        },
    }


def normalize_detail_template(detail: str) -> str:
    """Normalize high-cardinality entity keys and numeric fields into compact root-cause templates."""
    txt = str(detail or "").strip()
    if not txt:
        return ""
    if "lesson:" in txt:
        txt = re.sub(r"lesson:[^\s'\"`]+", "lesson:*", txt)
    if "mnemosyne:ep:tool_output_warning" in txt:
        txt = re.sub(r"mnemosyne:ep:tool_output_warning[^\s'\"`]*", "mnemosyne:ep:tool_output_warning*", txt)
    if "mnemosyne:fact:" in txt:
        txt = re.sub(r"mnemosyne:fact:[^\s'\"`]+", "mnemosyne:fact:*", txt)
    if "sop:" in txt:
        txt = re.sub(r"sop:[^\s'\"`]+", "sop:*", txt)
    txt = redact_pii_str(txt, max_len=120)
    txt = _NUM_RE.sub("<n>", txt)
    return txt[:120]


def _extract_block_pattern(detail: str) -> str:
    m = _GUARD_KEY_RE.search(detail)
    raw_k = m.group(1).strip("'\"") if m else detail
    if "lesson:" in raw_k:
        return "lesson:*"
    if "mnemosyne:ep:tool_output_warning" in raw_k:
        return "mnemosyne:ep:tool_output_warning*"
    if ":" in raw_k:
        parts = [p for p in raw_k.split(":") if p]
        if len(parts) >= 2 and parts[0] == "mnemosyne":
            return f"mnemosyne:{parts[1]}:*"
        return f"{parts[0]}:*"
    return redact_pii_str(raw_k, max_len=64) or "unknown"


def stratify_ops_write(ops_write: pl.DataFrame, module_events: pl.DataFrame | None = None) -> dict[str, Any]:
    """Stratify ops_write by source, outcome, smt_unsat_triggered, paired with normalized block patterns from module_events."""
    if ops_write is None or ops_write.height == 0:
        return {
            "total_rows": 0,
            "by_source": [],
            "by_outcome": [],
            "by_smt_unsat": [],
            "top_block_patterns": [],
        }

    total = int(ops_write.height)
    denom = float(max(1, total))
    cols = set(ops_write.columns)
    has_lat = "latency_ms" in cols

    def _agg_write(key_expr: pl.Expr, out_key: str, *, as_int: bool = False) -> list[dict[str, Any]]:
        prep = ops_write.with_columns([
            key_expr.alias("_wk"),
            (pl.col("latency_ms").cast(pl.Float64, strict=False).fill_nan(None) if has_lat else pl.lit(None, dtype=pl.Float64)).alias("_lat"),
        ])
        grp = (
            prep.group_by("_wk")
            .agg([
                pl.len().alias("n"),
                pl.col("_lat").quantile(0.50).alias("latency_p50_ms"),
                pl.col("_lat").quantile(0.95).alias("latency_p95_ms"),
            ])
            .sort("n", descending=True)
        )
        return [
            {
                out_key: (int(r["_wk"]) if as_int and r["_wk"] is not None else r["_wk"]),
                "n": int(r["n"]),
                "share_pct": round(100.0 * int(r["n"]) / denom, 2),
                "latency_p50_ms": _sf(r["latency_p50_ms"], digits=3),
                "latency_p95_ms": _sf(r["latency_p95_ms"], digits=3),
            }
            for r in grp.to_dicts()
        ]

    by_source = _agg_write(_decode_str_or_int(pl.col("source"), WRITE_SOURCE_NAMES, "unknown"), "source") if "source" in cols else []
    by_outcome = _agg_write(_decode_str_or_int(pl.col("outcome"), OUTCOME_NAMES, "unknown"), "outcome") if "outcome" in cols else []
    by_smt_unsat = (
        _agg_write(pl.col("smt_unsat_triggered").cast(pl.Int64, strict=False).fill_null(0), "smt_unsat_triggered", as_int=True)
        if "smt_unsat_triggered" in cols
        else []
    )

    top_blocks: list[dict[str, Any]] = []
    if module_events is not None and module_events.height > 0 and "detail" in module_events.columns:
        blk = module_events.filter(
            pl.col("detail")
            .cast(pl.String, strict=False)
            .fill_null("")
            .str.contains("BLOCKED conflicting write|Epistemic Guard conflict")
        )
        if blk.height > 0:
            counts: dict[str, int] = {}
            for det in blk.get_column("detail").cast(pl.String, strict=False).to_list():
                pat = _extract_block_pattern(str(det or ""))
                counts[pat] = counts.get(pat, 0) + 1
            top_blocks = [
                {"pattern": k, "count": v}
                for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            ]

    return {
        "total_rows": total,
        "by_source": by_source,
        "by_outcome": by_outcome,
        "by_smt_unsat": by_smt_unsat,
        "top_block_patterns": top_blocks,
    }


def _sleep_cycle_summary(df: pl.DataFrame) -> dict[str, Any]:
    if df.height == 0:
        return {
            "n": 0,
            "notears_edges_total": 0,
            "notears_edges_mean": None,
            "records_consolidated_total": 0,
            "records_consolidated_mean": None,
            "sops_baked_total": 0,
            "latency_p50_ms": None,
        }
    nt = df.get_column("notears_edges").cast(pl.Float64, strict=False) if "notears_edges" in df.columns else pl.Series([], dtype=pl.Float64)
    rc = df.get_column("records_consolidated").cast(pl.Float64, strict=False) if "records_consolidated" in df.columns else pl.Series([], dtype=pl.Float64)
    sb = df.get_column("sops_newly_baked").cast(pl.Float64, strict=False) if "sops_newly_baked" in df.columns else pl.Series([], dtype=pl.Float64)
    lt = df.get_column("latency_ms").cast(pl.Float64, strict=False) if "latency_ms" in df.columns else pl.Series([], dtype=pl.Float64)
    return {
        "n": int(df.height),
        "notears_edges_total": int(nt.sum() or 0) if nt.len() > 0 else 0,
        "notears_edges_mean": _sf(nt.mean(), digits=4) if nt.len() > 0 else None,
        "records_consolidated_total": int(rc.sum() or 0) if rc.len() > 0 else 0,
        "records_consolidated_mean": _sf(rc.mean(), digits=4) if rc.len() > 0 else None,
        "sops_baked_total": int(sb.sum() or 0) if sb.len() > 0 else 0,
        "latency_p50_ms": _sf(lt.median(), digits=3) if lt.len() > 0 else None,
    }


def stratify_ops_sleep(ops_sleep: pl.DataFrame) -> dict[str, Any]:
    """Stratify ops_sleep by trigger_source and notears_status, separating active cycles from noop_unchanged_window."""
    if ops_sleep is None or ops_sleep.height == 0:
        empty_sum = _sleep_cycle_summary(pl.DataFrame())
        return {
            "total_rows": 0,
            "by_trigger_source": [],
            "by_notears_status": [],
            "all_cycles": empty_sum,
            "active_cycles_only": empty_sum,
        }

    total = int(ops_sleep.height)
    denom = float(max(1, total))
    cols = set(ops_sleep.columns)

    prep = ops_sleep.with_columns([
        (pl.col("latency_ms").cast(pl.Float64, strict=False).fill_nan(None) if "latency_ms" in cols else pl.lit(None, dtype=pl.Float64)).alias("_lat"),
        (pl.col("notears_edges").cast(pl.Float64, strict=False).fill_nan(None) if "notears_edges" in cols else pl.lit(0.0, dtype=pl.Float64)).alias("_edges"),
        (
            pl.col("records_consolidated").cast(pl.Float64, strict=False).fill_nan(None)
            if "records_consolidated" in cols
            else pl.lit(0.0, dtype=pl.Float64)
        ).alias("_cons"),
        (
            pl.col("sops_newly_baked").cast(pl.Float64, strict=False).fill_nan(None)
            if "sops_newly_baked" in cols
            else pl.lit(0.0, dtype=pl.Float64)
        ).alias("_sops"),
    ])

    by_trigger: list[dict[str, Any]] = []
    if "trigger_source" in cols:
        tgrp = (
            prep.with_columns(pl.col("trigger_source").cast(pl.String, strict=False).fill_null("unknown").alias("_trig"))
            .group_by("_trig")
            .agg([
                pl.len().alias("n"),
                pl.col("_lat").quantile(0.50).alias("latency_p50_ms"),
                pl.col("_lat").quantile(0.95).alias("latency_p95_ms"),
                pl.col("_edges").sum().alias("notears_edges_sum"),
                pl.col("_cons").sum().alias("records_consolidated_sum"),
                pl.col("_sops").sum().alias("sops_baked_sum"),
            ])
            .sort("n", descending=True)
        )
        by_trigger = [
            {
                "trigger_source": str(r["_trig"]),
                "n": int(r["n"]),
                "share_pct": round(100.0 * int(r["n"]) / denom, 2),
                "latency_p50_ms": _sf(r["latency_p50_ms"], digits=3),
                "latency_p95_ms": _sf(r["latency_p95_ms"], digits=3),
                "notears_edges_sum": int(r["notears_edges_sum"] or 0),
                "records_consolidated_sum": int(r["records_consolidated_sum"] or 0),
                "sops_baked_sum": int(r["sops_baked_sum"] or 0),
            }
            for r in tgrp.to_dicts()
        ]

    by_notears: list[dict[str, Any]] = []
    active_df = ops_sleep
    if "notears_status" in cols:
        ns_prep = prep.with_columns(pl.col("notears_status").cast(pl.String, strict=False).fill_null("unknown").alias("_ns"))
        ngrp = (
            ns_prep.group_by("_ns")
            .agg([
                pl.len().alias("n"),
                pl.col("_edges").mean().alias("notears_edges_mean"),
                pl.col("_cons").mean().alias("records_consolidated_mean"),
                pl.col("_lat").quantile(0.50).alias("latency_p50_ms"),
            ])
            .sort("n", descending=True)
        )
        by_notears = [
            {
                "notears_status": str(r["_ns"]),
                "n": int(r["n"]),
                "share_pct": round(100.0 * int(r["n"]) / denom, 2),
                "notears_edges_mean": _sf(r["notears_edges_mean"], digits=4),
                "records_consolidated_mean": _sf(r["records_consolidated_mean"], digits=4),
                "latency_p50_ms": _sf(r["latency_p50_ms"], digits=3),
            }
            for r in ngrp.to_dicts()
        ]
        active_df = ops_sleep.filter(
            pl.col("notears_status").cast(pl.String, strict=False).fill_null("") != "noop_unchanged_window"
        )

    return {
        "total_rows": total,
        "by_trigger_source": by_trigger,
        "by_notears_status": by_notears,
        "all_cycles": _sleep_cycle_summary(ops_sleep),
        "active_cycles_only": _sleep_cycle_summary(active_df),
    }


def summarize_module_events(module_events: pl.DataFrame) -> dict[str, Any]:
    """Summarize module_events: top-15 (subsystem, tag, event_kind), top-10 normalized warnings/errors, operational signatures."""
    empty_sigs = {
        "SMT_BLOCK": 0,
        "CALIB:disabled": 0,
        "Broken pipe": 0,
        "SLEEP:REM-2": 0,
        "audit_confidence_clamped": 0,
    }
    if module_events is None or module_events.height == 0:
        return {
            "total_rows": 0,
            "top_events": [],
            "top_warnings_errors": [],
            "operational_signatures": empty_sigs,
        }

    total = int(module_events.height)
    denom = float(max(1, total))
    cols = set(module_events.columns)
    prep = module_events.with_columns([
        (pl.col("subsystem").cast(pl.String, strict=False).fill_null("unknown") if "subsystem" in cols else pl.lit("unknown")).alias("_sub"),
        (pl.col("tag").cast(pl.String, strict=False).fill_null("") if "tag" in cols else pl.lit("")).alias("_tag"),
        (pl.col("event_kind").cast(pl.String, strict=False).fill_null("") if "event_kind" in cols else pl.lit("")).alias("_ek"),
        (pl.col("level").cast(pl.String, strict=False).fill_null("").str.to_lowercase() if "level" in cols else pl.lit("")).alias("_lvl"),
        (pl.col("detail").cast(pl.String, strict=False).fill_null("") if "detail" in cols else pl.lit("")).alias("_det"),
    ])

    top_ev_df = (
        prep.group_by(["_sub", "_tag", "_ek"])
        .len()
        .sort(["len", "_sub", "_tag"], descending=[True, False, False])
        .head(15)
    )
    top_events = [
        {
            "subsystem": str(r["_sub"]),
            "tag": str(r["_tag"]),
            "event_kind": str(r["_ek"]),
            "count": int(r["len"]),
            "share_pct": round(100.0 * int(r["len"]) / denom, 2),
        }
        for r in top_ev_df.to_dicts()
    ]

    warn_df = prep.filter(pl.col("_lvl").is_in(["warning", "warn", "error", "critical"]))
    we_counts: dict[tuple[str, str, str, str], int] = {}
    if warn_df.height > 0:
        for row in warn_df.select(["_sub", "_tag", "_lvl", "_det"]).iter_rows():
            sub_s, tag_s, lvl_s, det_s = str(row[0]), str(row[1]), str(row[2]), str(row[3])
            tmpl = normalize_detail_template(det_s)
            sig = (sub_s, tag_s, lvl_s, tmpl)
            we_counts[sig] = we_counts.get(sig, 0) + 1
    top_warnings_errors = [
        {
            "subsystem": k[0],
            "tag": k[1],
            "level": k[2],
            "template": k[3],
            "count": cnt,
        }
        for k, cnt in sorted(we_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    sigs = {
        "SMT_BLOCK": int(
            prep.filter(pl.col("_det").str.contains("BLOCKED conflicting write|Epistemic Guard conflict")).height
        ),
        "CALIB:disabled": int(prep.filter(pl.col("_tag") == "CALIB:disabled").height),
        "Broken pipe": int(prep.filter(pl.col("_det").str.contains("Broken pipe")).height),
        "SLEEP:REM-2": int(prep.filter(pl.col("_tag") == "SLEEP:REM-2").height),
        "audit_confidence_clamped": int(prep.filter(pl.col("_det").str.contains("audit_confidence_clamped")).height),
    }

    return {
        "total_rows": total,
        "top_events": top_events,
        "top_warnings_errors": top_warnings_errors,
        "operational_signatures": sigs,
    }


def _collect_bg_epochs(
    ops_rpc: pl.DataFrame | None,
    ops_sleep: pl.DataFrame | None,
) -> np.ndarray:
    ts_parts: list[np.ndarray] = []
    if ops_sleep is not None and ops_sleep.height > 0 and "epoch_s" in ops_sleep.columns:
        s_ep = ops_sleep.get_column("epoch_s").cast(pl.Float64, strict=False)
        arr = s_ep.filter(s_ep.is_finite()).to_numpy()
        if arr.size > 0:
            ts_parts.append(arr)
    if ops_rpc is not None and ops_rpc.height > 0 and {"epoch_s", "method"} <= set(ops_rpc.columns):
        sync_df = ops_rpc.filter(
            pl.col("method").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase() == "sync_mnemosyne"
        )
        if sync_df.height > 0:
            r_ep = sync_df.get_column("epoch_s").cast(pl.Float64, strict=False)
            arr = r_ep.filter(r_ep.is_finite()).to_numpy()
            if arr.size > 0:
                ts_parts.append(arr)
    if not ts_parts:
        return np.zeros(0, dtype=np.float64)
    return np.sort(np.concatenate(ts_parts))


def _concurrent_bg_pct(epochs: np.ndarray, bg_ts: np.ndarray, tol_s: float = 2.0) -> float | None:
    fin = epochs[np.isfinite(epochs)]
    if fin.size == 0:
        return None
    if bg_ts.size == 0:
        return 0.0
    hits = 0
    for t_val in fin:
        lo = int(np.searchsorted(bg_ts, t_val - tol_s, side="left"))
        hi = int(np.searchsorted(bg_ts, t_val + tol_s, side="right"))
        if hi > lo:
            hits += 1
    return round(100.0 * hits / float(fin.size), 2)


def _rpc_tail_profile(
    rpc_df: pl.DataFrame,
    methods: frozenset[str],
    bg_ts: np.ndarray,
) -> dict[str, Any]:
    if rpc_df is None or rpc_df.height == 0 or "method" not in rpc_df.columns or "latency_ms" not in rpc_df.columns:
        return {"n_total": 0, "n_tail": 0, "p95_threshold_ms": None, "top_methods": [], "concurrent_sleep_or_sync_pct": None}
    sub = rpc_df.filter(
        pl.col("method").cast(pl.String, strict=False).str.strip_chars().str.to_lowercase().is_in(list(methods))
    ).with_columns(
        pl.col("latency_ms").cast(pl.Float64, strict=False).alias("_lat")
    ).filter(pl.col("_lat").is_finite())
    if sub.height == 0:
        return {"n_total": 0, "n_tail": 0, "p95_threshold_ms": None, "top_methods": [], "concurrent_sleep_or_sync_pct": None}
    thr = float(sub.get_column("_lat").quantile(0.95))  # type: ignore[arg-type]
    tail = sub.filter(pl.col("_lat") >= thr)
    if tail.height == 0:
        tail = sub.sort("_lat", descending=True).head(max(1, math.ceil(0.05 * sub.height)))
    top_m = [
        {"method": str(r["method"]), "n": int(r["len"]), "max_ms": _sf(r["max_ms"], digits=2)}
        for r in tail.group_by("method").agg([pl.len().alias("len"), pl.col("_lat").max().alias("max_ms")]).sort(["len", "max_ms"], descending=[True, True]).head(5).to_dicts()
    ]
    conc = (
        _concurrent_bg_pct(tail.get_column("epoch_s").cast(pl.Float64, strict=False).to_numpy(), bg_ts)
        if "epoch_s" in tail.columns
        else None
    )
    return {
        "n_total": int(sub.height),
        "n_tail": int(tail.height),
        "p95_threshold_ms": round(thr, 3),
        "top_methods": top_m,
        "concurrent_sleep_or_sync_pct": conc,
    }


def compute_tail_attribution(
    ops_recall: pl.DataFrame,
    ops_rpc: pl.DataFrame | None = None,
    ops_sleep: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Profile >p95 latency tails for ops_recall and ops_rpc (hot vs batch_sync) with sleep/sync concurrency."""
    bg_ts = _collect_bg_epochs(ops_rpc, ops_sleep)

    if ops_recall is None or ops_recall.height == 0 or "latency_ms" not in ops_recall.columns:
        recall_tail: dict[str, Any] = {
            "n_total": 0,
            "n_tail": 0,
            "p95_threshold_ms": None,
            "cache_miss_pct": None,
            "gather_share_pct": None,
            "medians_tail": {},
            "medians_body": {},
            "concurrent_sleep_or_sync_pct": None,
        }
    else:
        valid_rec = ops_recall.with_columns(
            pl.col("latency_ms").cast(pl.Float64, strict=False).alias("_lat")
        ).filter(pl.col("_lat").is_finite())
        if valid_rec.height == 0:
            recall_tail = {
                "n_total": 0,
                "n_tail": 0,
                "p95_threshold_ms": None,
                "cache_miss_pct": None,
                "gather_share_pct": None,
                "medians_tail": {},
                "medians_body": {},
                "concurrent_sleep_or_sync_pct": None,
            }
        else:
            p95_thr = float(valid_rec.get_column("_lat").quantile(0.95))  # type: ignore[arg-type]
            tail = valid_rec.filter(pl.col("_lat") >= p95_thr)
            if tail.height == 0:
                tail = valid_rec.sort("_lat", descending=True).head(max(1, math.ceil(0.05 * valid_rec.height)))
            body = valid_rec.filter(pl.col("_lat") < p95_thr)
            if body.height == 0:
                body = valid_rec

            if "onnx_q_cache_hit" in tail.columns:
                hit_series = tail.select(_bool_expr(tail, "onnx_q_cache_hit").alias("_hit")).get_column("_hit")
                miss_pct = round(100.0 * float((~hit_series).sum()) / float(max(1, tail.height)), 2)
            else:
                miss_pct = None

            if "span_gather_ms" in tail.columns:
                gat_sum = float(tail.get_column("span_gather_ms").cast(pl.Float64, strict=False).fill_null(0.0).sum() or 0.0)
                lat_sum = float(tail.get_column("_lat").sum() or 0.0)
                gather_share = round(100.0 * gat_sum / max(lat_sum, 1e-6), 2)
            else:
                gather_share = None

            def _chan_medians(frame_in: pl.DataFrame) -> dict[str, float | None]:
                out_m: dict[str, float | None] = {}
                for col_c in ("ch_kv", "ch_vec", "ch_graph", "latency_ms", "span_gather_ms"):
                    if col_c in frame_in.columns and frame_in.height > 0:
                        s_val = frame_in.get_column(col_c).cast(pl.Float64, strict=False)
                        out_m[col_c] = _sf(s_val.median(), digits=2)
                return out_m

            conc_rec = (
                _concurrent_bg_pct(tail.get_column("epoch_s").cast(pl.Float64, strict=False).to_numpy(), bg_ts)
                if "epoch_s" in tail.columns
                else None
            )
            recall_tail = {
                "n_total": int(valid_rec.height),
                "n_tail": int(tail.height),
                "p95_threshold_ms": round(p95_thr, 3),
                "cache_miss_pct": miss_pct,
                "gather_share_pct": gather_share,
                "medians_tail": _chan_medians(tail),
                "medians_body": _chan_medians(body),
                "concurrent_sleep_or_sync_pct": conc_rec,
            }

    return {
        "recall_tail": recall_tail,
        "hot_rpc_tail": _rpc_tail_profile(ops_rpc if ops_rpc is not None else pl.DataFrame(), HOT_RPC_METHODS, bg_ts),
        "batch_rpc_tail": _rpc_tail_profile(ops_rpc if ops_rpc is not None else pl.DataFrame(), BATCH_SYNC_RPC_METHODS, bg_ts),
    }
