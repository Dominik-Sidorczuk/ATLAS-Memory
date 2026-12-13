"""Pure Polars Vectorized Telemetry Census & SLA Health Engine."""
from __future__ import annotations

import math
from typing import Any

import polars as pl

from .loader import TELEMETRY_TABLES, TelemetryBundle
from .ring_diagnostics import rpc_class_expr
from .stats_core import safe_float

SLA_THRESHOLDS_MS: dict[str, float] = {
    "span_onnx_q_ms": 25.0,
    "span_gather_ms": 15.0,
    "span_fuse_ms": 12.0,
    "span_kv_wal_ms": 10.0,
    "span_usearch_ms": 10.0,
    "span_ladybug_ms": 20.0,
    "span_nlp_ms": 15.0,
    "span_mcts_ms": 10.0,
    "span_rem2_ms": 500.0,
    "ops_rpc.hot_latency_ms": 50.0,
    "ops_rpc.control_feedback_latency_ms": 250.0,
    "ops_rpc.batch_sync_latency_ms": 5000.0,
    "ops_rpc.all_latency_ms": 500.0,
}

# Private alias of the same object: the wave-4 gate (and internal readers) address the
# SLA declarations as _SLA_THRESHOLDS / _SLA_PRIMARY_TABLE.
_SLA_THRESHOLDS: dict[str, float] = SLA_THRESHOLDS_MS

_RPC_SLA_CLASSES: dict[str, str] = {
    "ops_rpc.hot_latency_ms": "hot_rpc",
    "ops_rpc.control_feedback_latency_ms": "control_feedback_rpc",
    "ops_rpc.batch_sync_latency_ms": "batch_sync_rpc",
}
_RPC_ALL_METRIC = "ops_rpc.all_latency_ms"

_SLA_PRIMARY_TABLE: dict[str, str] = {
    "span_onnx_q_ms": "ops_recall",
    "span_gather_ms": "ops_recall",
    "span_fuse_ms": "ops_recall",
    "span_mcts_ms": "ops_recall",
    "span_nlp_ms": "ops_write",
    "span_kv_wal_ms": "ops_write",
    "span_usearch_ms": "ops_write",
    "span_ladybug_ms": "ops_write",
    "span_rem2_ms": "ops_sleep",
    "ops_rpc.hot_latency_ms": "ops_rpc",
    "ops_rpc.control_feedback_latency_ms": "ops_rpc",
    "ops_rpc.batch_sync_latency_ms": "ops_rpc",
    "ops_rpc.all_latency_ms": "ops_rpc",
}

_FLOAT_TYPES = (pl.Float32, pl.Float64)
_NON_ALARM_ID_COLS = frozenset({"pid", "seq_id", "cid", "eid", "mono_ns", "epoch_s", "ts", "ts_ms"})

_EXPLAIN_ALIAS_MAP: dict[str, str] = {
    "span_gather_ms": "spans_ms.gather_candidates",
    "span_onnx_q_ms": "spans_ms.onnx_q",
    "span_bm25_ms": "fields.attrib_bm25",
    "span_fuse_ms": "spans_ms.tensor_fuse_cpp23",
    "span_kv_wal_ms": "spans_ms.kv_wal",
    "span_usearch_ms": "spans_ms.usearch_hnsw",
    "span_ladybug_ms": "spans_ms.ladybug",
    "span_nlp_ms": "spans_ms.nlp",
    "span_mcts_ms": "fields.mcts_latency_us",
    "span_rem2_ms": "spans_ms.rem2",
    "free_energy_nats": "state.free_energy_F",
    "coh_l0_l1": "state.hierarchy_coherence_l0_l1",
    "coh_l1_l2": "state.hierarchy_coherence_l1_l2",
    "jepa_cosine_dist": "state.jepa_energy",
    "jepa_divergence": "state.jepa_divergence",
    "notears_edges": "fields.notears_edges_discovered",
    "notears_h": "fields.notears_acyclicity_h",
}

# V365: sections ported from the retired scripts/atlas_metric_census.py (verbatim explanations dict).
from .census_explanations import COLUMN_EXPLANATIONS  # noqa: E402


def explain_column(name: str) -> str | None:
    """Returns the documented meaning of a telemetry column family, resolving canonical V364+ aliases."""
    bare = name.split(".", 1)[-1] if "." in name and name.split(".", 1)[0] in TELEMETRY_TABLES else name
    for cand in (name, bare, _EXPLAIN_ALIAS_MAP.get(bare, ""), f"fields.{bare}", f"state.{bare}"):
        if cand and cand in COLUMN_EXPLANATIONS:
            return COLUMN_EXPLANATIONS[cand]
    return None


def missingness_by_event(tables: dict[str, pl.DataFrame]) -> dict[str, dict[str, float]]:
    """Per-table (event-type) fraction of NULLs for every column present in that table."""
    out: dict[str, dict[str, float]] = {}
    for tbl, df in tables.items():
        n = df.height
        if n == 0:
            out[tbl] = {}
            continue
        out[tbl] = {col: round(df[col].null_count() / float(n), 6) for col in df.columns}
    return out


def constant_columns_values(tables: dict[str, pl.DataFrame], min_rows: int = 2) -> dict[str, dict[str, Any]]:
    """Constant (single-valued) columns per table with their literal value: dead telemetry sensors."""
    out: dict[str, dict[str, Any]] = {}
    for tbl, df in tables.items():
        consts: dict[str, Any] = {}
        if df.height >= min_rows:
            for col in df.columns:
                series = df[col].drop_nulls()
                if series.len() == 0:
                    continue
                first = series[0]
                if series.n_unique() == 1:
                    consts[col] = first if isinstance(first, (int, float, str, bool)) else str(first)
        if consts:
            out[tbl] = consts
    return out


def per_pid_medians(tables: dict[str, pl.DataFrame], min_rows: int = 5) -> dict[str, dict[int, float]]:
    """Per-PID medians per table (`table.col`) plus shared cross-table metrics when present across all tables."""
    if not tables:
        return {}
    out: dict[str, dict[int, float]] = {}
    for tbl, df in sorted(tables.items()):
        if df.height == 0 or "pid" not in df.columns:
            continue
        for col, dt in df.schema.items():
            if col in _NON_ALARM_ID_COLS or not dt.is_numeric():
                continue
            sub = df.select("pid", pl.col(col).cast(pl.Float64, strict=False).alias("v")).drop_nulls()
            if sub.height < min_rows:
                continue
            per_pid: dict[int, float] = {}
            for pid_val, n, med in sub.group_by("pid").agg(
                pl.col("v").len().alias("n"), pl.col("v").median().alias("median")
            ).iter_rows():
                if n >= min_rows and med is not None and math.isfinite(float(med)):
                    per_pid[int(pid_val)] = round(float(med), 6)
            if per_pid:
                out[f"{tbl}.{col}"] = per_pid

    non_empty = [df for df in tables.values() if df.height > 0 and "pid" in df.columns]
    if non_empty:
        shared: set[str] | None = None
        for df in non_empty:
            numeric = {
                c for c, dt in df.schema.items() if c not in _NON_ALARM_ID_COLS and (dt.is_numeric() or dt == pl.Null)
            }
            shared = numeric if shared is None else (shared & numeric)
        for col in sorted(shared or set()):
            parts = [
                df.select("pid", pl.col(col).cast(pl.Float64, strict=False).alias("v")).drop_nulls() for df in non_empty
            ]
            pooled = pl.concat(parts)
            if pooled.height < min_rows:
                continue
            per_pid = {}
            for pid_val, n, med in pooled.group_by("pid").agg(
                pl.col("v").len().alias("n"), pl.col("v").median().alias("median")
            ).iter_rows():
                if n >= min_rows and med is not None and math.isfinite(float(med)):
                    per_pid[int(pid_val)] = round(float(med), 6)
            if per_pid:
                out[col] = per_pid
    return out



def _vectorized_table_census(df: pl.DataFrame) -> dict[str, Any]:
    n_rows = df.height
    n_cols = df.width
    numeric_cols = [name for name, dtype in df.schema.items() if dtype.is_numeric()]

    columns: dict[str, dict[str, Any]] = {}
    constant_columns: list[str] = []
    saturated_columns: list[str] = []
    empty_subspans: list[str] = []

    if n_rows == 0 or not numeric_cols:
        for col in numeric_cols:
            columns[col] = {
                "n": 0,
                "nulls": n_rows,
                "null_pct": 100.0 if n_rows > 0 else 0.0,
                "mean": None,
                "std": None,
                "min": None,
                "p50": None,
                "p95": None,
                "p99": None,
                "max": None,
            }
        return {
            "rows": n_rows,
            "cols": n_cols,
            "columns": columns,
            "constant_columns": constant_columns,
            "saturated_columns": saturated_columns,
            "empty_subspans": empty_subspans,
        }

    exprs: list[pl.Expr] = []
    for col in numeric_cols:
        dtype = df.schema[col]
        base = pl.col(col).fill_nan(None) if dtype in _FLOAT_TYPES else pl.col(col)
        f64 = base.cast(pl.Float64)
        exprs.extend([
            f64.count().alias(f"{col}__n"),
            f64.null_count().alias(f"{col}__nulls"),
            f64.mean().alias(f"{col}__mean"),
            f64.std().alias(f"{col}__std"),
            f64.min().alias(f"{col}__min"),
            f64.quantile(0.50, interpolation="linear").alias(f"{col}__p50"),
            f64.quantile(0.95, interpolation="linear").alias(f"{col}__p95"),
            f64.quantile(0.99, interpolation="linear").alias(f"{col}__p99"),
            f64.max().alias(f"{col}__max"),
            ((f64 == f64.max()).sum().cast(pl.Float64) / f64.count().cast(pl.Float64)).alias(f"{col}__frac_max"),
        ])

    agg_row = df.select(exprs).row(0, named=True)

    for col in numeric_cols:
        n_valid = int(agg_row.get(f"{col}__n") or 0)
        nulls = int(agg_row.get(f"{col}__nulls") or 0)
        null_pct = round((100.0 * nulls / float(n_rows)) if n_rows > 0 else 0.0, 4)

        mean_v = safe_float(agg_row.get(f"{col}__mean"))
        std_v = safe_float(agg_row.get(f"{col}__std"), 0.0 if n_valid == 1 else None)
        min_v = safe_float(agg_row.get(f"{col}__min"))
        p50_v = safe_float(agg_row.get(f"{col}__p50"))
        p95_v = safe_float(agg_row.get(f"{col}__p95"))
        p99_v = safe_float(agg_row.get(f"{col}__p99"))
        max_v = safe_float(agg_row.get(f"{col}__max"))
        frac_max = safe_float(agg_row.get(f"{col}__frac_max"), 0.0) or 0.0

        columns[col] = {
            "n": n_valid,
            "nulls": nulls,
            "null_pct": null_pct,
            "mean": round(mean_v, 6) if mean_v is not None else None,
            "std": round(std_v, 6) if std_v is not None else None,
            "min": round(min_v, 6) if min_v is not None else None,
            "p50": round(p50_v, 6) if p50_v is not None else None,
            "p95": round(p95_v, 6) if p95_v is not None else None,
            "p99": round(p99_v, 6) if p99_v is not None else None,
            "max": round(max_v, 6) if max_v is not None else None,
        }

        if n_valid > 0 and min_v is not None and max_v is not None:
            val_range = max_v - min_v
            if col not in _NON_ALARM_ID_COLS:
                if val_range <= 1e-12:
                    constant_columns.append(col)
                if frac_max >= 0.90 and max_v > 0.0 and (val_range <= 1e-6 or max_v >= 0.999):
                    saturated_columns.append(col)
            if col.startswith("span_") and col.endswith("_ms") and max_v <= 0.0:
                empty_subspans.append(col)

    return {
        "rows": n_rows,
        "cols": n_cols,
        "columns": columns,
        "constant_columns": constant_columns,
        "saturated_columns": saturated_columns,
        "empty_subspans": empty_subspans,
    }


def _build_sla_checks(
    table_reports: dict[str, dict[str, Any]],
    tables_map: dict[str, pl.DataFrame] | None = None,
) -> dict[str, dict[str, Any]]:
    sla_checks: dict[str, dict[str, Any]] = {}
    for metric, threshold_ms in SLA_THRESHOLDS_MS.items():
        if metric in _RPC_SLA_CLASSES or metric == _RPC_ALL_METRIC:
            rpc_df = tables_map.get("ops_rpc") if tables_map is not None else None
            chosen_tbl = "ops_rpc"
            chosen_stats = None
            if rpc_df is not None and rpc_df.height > 0 and "latency_ms" in rpc_df.columns:
                sub_rpc = rpc_df
                rpc_class = _RPC_SLA_CLASSES.get(metric)
                if rpc_class is not None:
                    if "method" in rpc_df.columns:
                        sub_rpc = (
                            rpc_df.with_columns(
                                pl.col("method")
                                .cast(pl.String, strict=False)
                                .fill_null("")
                                .str.strip_chars()
                                .str.to_lowercase()
                                .alias("_method_clean")
                            )
                            .filter(rpc_class_expr("_method_clean", alias=None) == pl.lit(rpc_class))
                        )
                    else:
                        sub_rpc = rpc_df.head(0)
                if sub_rpc.height > 0:
                    chosen_stats = _vectorized_table_census(sub_rpc).get("columns", {}).get("latency_ms")
        else:
            col_name = metric.split(".", 1)[1] if "." in metric else metric
            primary_tbl = _SLA_PRIMARY_TABLE.get(metric, "ops_recall")
            chosen_tbl = primary_tbl
            chosen_stats = table_reports.get(primary_tbl, {}).get("columns", {}).get(col_name)
            if ("." not in metric) and (not chosen_stats or chosen_stats.get("n", 0) == 0):
                for tbl in TELEMETRY_TABLES:
                    cand = table_reports.get(tbl, {}).get("columns", {}).get(col_name)
                    if cand and cand.get("n", 0) > 0:
                        chosen_tbl = tbl
                        chosen_stats = cand
                        break

        if chosen_stats and chosen_stats.get("n", 0) > 0:
            p95 = chosen_stats.get("p95")
            sla_checks[metric] = {
                "table": chosen_tbl,
                "n": int(chosen_stats["n"]),
                "p50": chosen_stats.get("p50"),
                "p95": p95,
                "p99": chosen_stats.get("p99"),
                "max": chosen_stats.get("max"),
                "threshold_ms": float(threshold_ms),
                "exceeded": bool(p95 is not None and p95 > threshold_ms),
            }
        else:
            sla_checks[metric] = {
                "table": chosen_tbl,
                "n": 0,
                "p50": None,
                "p95": None,
                "p99": None,
                "max": None,
                "threshold_ms": float(threshold_ms),
                "exceeded": False,
            }
    return sla_checks


def run_vectorized_census(bundle: TelemetryBundle) -> dict[str, Any]:
    """Computes pure Polars vectorized census across all 7 tables + SLA checks."""
    tables_map = bundle.tables()
    table_reports: dict[str, dict[str, Any]] = {
        tbl: _vectorized_table_census(tables_map[tbl]) for tbl in TELEMETRY_TABLES
    }
    sla_checks = _build_sla_checks(table_reports, tables_map)
    return {
        "snapshot_sha256": bundle.snapshot_sha256,
        "total_rows": int(bundle.total_rows),
        "pids": list(bundle.pids),
        "qualifying_pids": list(bundle.qualifying_pids),
        "tables": table_reports,
        "sla_checks": sla_checks,
        "missingness_by_event": missingness_by_event(tables_map),
        "constant_columns": {
            tbl: rep["constant_columns"]
            for tbl, rep in table_reports.items()
            if rep.get("constant_columns")
        },
        "saturated_columns": {
            tbl: rep["saturated_columns"]
            for tbl, rep in table_reports.items()
            if rep.get("saturated_columns")
        },
        "empty_subspans": {
            tbl: rep["empty_subspans"]
            for tbl, rep in table_reports.items()
            if rep.get("empty_subspans")
        },
    }


def render_census_markdown(
    summary: dict[str, Any],
    *,
    missingness: dict[str, dict[str, float]] | None = None,
    per_pid_medians_map: dict[str, dict[int, float]] | None = None,
    constants: dict[str, dict[str, Any]] | None = None,
    per_pid_medians: dict[str, dict[int, float]] | None = None,
) -> str:
    """Renders the retired census report sections: SLA, Missingness, Mediany per PID, Kolumny stałe."""
    lines: list[str] = ["# ATLAS Telemetry Census", ""]
    pids = summary.get("pids")
    lines.append(f"- events: {summary.get('events', summary.get('total_rows'))}")
    lines.append(f"- kolumn: {summary.get('columns')}")
    lines.append(f"- PIDy: {pids}")
    lines.append(f"- snapshot: {summary.get('snapshot_sha256', 'n/a')}")
    lines.append("")

    lines.append("## SLA")
    sla = summary.get("sla_checks")
    if isinstance(sla, dict):
        sla_rows = list(sla.values())
    elif isinstance(sla, list):
        sla_rows = sla
    else:
        sla_rows = []
    if not sla_rows:
        lines.append("_brak pomiarów SLA_")
    for row in sla_rows:
        if not isinstance(row, dict):
            lines.append(f"- {row}")
            continue
        name = row.get("metric") or row.get("table") or "ułamek"
        lines.append(
            f"- {name}: n={row.get('n')} p50={row.get('p50')} p95={row.get('p95')} "
            f"p99={row.get('p99')} próg={row.get('threshold_ms')} exceeded={row.get('exceeded')}"
        )
    lines.append("")

    lines.append("## Missingness (NULL%)")
    if not missingness:
        lines.append("_brak danych_")
    else:
        for tbl, cols in sorted(missingness.items()):
            flagged = {c: f for c, f in cols.items() if f and f > 0.0}
            if not flagged:
                continue
            lines.append(f"### {tbl}")
            for col, frac in sorted(flagged.items(), key=lambda kv: -kv[1]):
                expl = explain_column(col)
                suffix = f" — {expl}" if expl else ""
                lines.append(f"- {col}: {frac * 100.0:.2f}%{suffix}")
    lines.append("")

    medians = per_pid_medians_map if per_pid_medians_map is not None else per_pid_medians
    lines.append("## Mediany per PID")
    if not medians:
        lines.append("_brak kolumn wspólnych dla wszystkich PID_")
    else:
        for col, by_pid in sorted(medians.items()):
            pairs = ", ".join(f"pid {pid}: {val}" for pid, val in sorted(by_pid.items()))
            lines.append(f"- {col}: {pairs}")
        lines.append("")
        lines.append("### Objaśnienia kolumn")
        for col in sorted(medians):
            expl = explain_column(col)
            if expl:
                lines.append(f"- {col}: {expl}")
    lines.append("")

    lines.append("## Kolumny stałe")
    if not constants:
        lines.append("_brak kolumn stałych_")
    else:
        for tbl, cols in sorted(constants.items()):
            lines.append(f"### {tbl}")
            for col, val in sorted(cols.items()):
                lines.append(f"- {col} = {val!r}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "COLUMN_EXPLANATIONS",
    "SLA_THRESHOLDS_MS",
    "constant_columns_values",
    "explain_column",
    "missingness_by_event",
    "per_pid_medians",
    "render_census_markdown",
    "run_vectorized_census",
]
