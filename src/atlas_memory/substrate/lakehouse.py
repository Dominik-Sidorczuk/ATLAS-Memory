"""Ring 2 (substrate): Zero-Copy Cognitive Lakehouse (Apache Arrow + DuckDB + Polars + LadybugDB)."""
from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
from polars.exceptions import PolarsError

from atlas_memory.math.causal_discovery import is_ontological_domain_entity
from atlas_memory.spec.bus import INHIBITING_PREDICATES, POSITIVE_PREDICATES
from atlas_memory.spec.models import MISSING_CONFIDENCE_DEFAULT, resolve_confidence
from atlas_memory.spec.paths import resolve_atlas_data_root
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_arrow_ring
from atlas_memory.substrate.arrow_causal import CAUSAL_EDGE_ARROW_SCHEMA, causal_edge_columns

# One causal vocabulary for the whole ring: the bus owns the predicate set, so the export
# can never publish a predicate the Arrow bus would refuse (or sign wrongly).
_CAUSAL_PREDICATE_SET: frozenset[str] = POSITIVE_PREDICATES | INHIBITING_PREDICATES
_CYPHER_PREDICATE_LIST: str = ", ".join(f"'{predicate}'" for predicate in sorted(_CAUSAL_PREDICATE_SET))
_METADATA_NODE_PREFIXES: tuple[str, ...] = (
    "raport:",
    "atlas:",
    "observatory:",
    "audit_wal:",
    "semantic_map:",
    "rejestr:",
    "sop:",
    "self:",
)


def _is_clean_causal_edge(source: str, predicate: str, target: str) -> bool:
    s_low = str(source or "").strip().lower()
    t_low = str(target or "").strip().lower()
    p_up = str(predicate or "").strip().upper()
    if not s_low or not t_low or s_low == t_low:
        return False
    if p_up not in _CAUSAL_PREDICATE_SET:
        return False
    return not (s_low.startswith(_METADATA_NODE_PREFIXES) or t_low.startswith(_METADATA_NODE_PREFIXES))


def _cypher_metadata_free(alias: str) -> str:
    """One metadata-prefix guard for Cypher, derived from the SAME prefix list Python uses."""
    return " AND ".join(f"NOT LOWER({alias}) STARTS WITH '{prefix}'" for prefix in _METADATA_NODE_PREFIXES)


def _typed_edge_weight(value: Any) -> float:
    """Read one stored confidence without inventing it.

    ``None``/unparseable/non-finite means the attribute is absent -> the documented
    ``MISSING_CONFIDENCE_DEFAULT``; a real ``0.0`` stays ``0.0`` (the old ``c or 0.5`` glue
    silently promoted the weakest edges into mid-confidence ones).
    """
    if value is None:
        return MISSING_CONFIDENCE_DEFAULT
    if isinstance(value, bool):
        return MISSING_CONFIDENCE_DEFAULT
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return MISSING_CONFIDENCE_DEFAULT
    if not np.isfinite(weight):
        return MISSING_CONFIDENCE_DEFAULT
    return max(0.0, min(1.0, weight))


def _causal_edge_table_from_columns(
    sources: Sequence[Any],
    targets: Sequence[Any],
    weights: Sequence[Any],
    predicates: Sequence[Any],
    *,
    min_confidence: float,
    causal_only: bool,
    limit: int,
) -> pa.Table:
    """Filter typed edge COLUMNS and hand them to the canonical Arrow builder.

    Nothing is re-shaped into row tuples and no weight is invented: the predicate column is
    the stored predicate, the polarity column is derived inside ``causal_edge_columns``,
    so ``INHIBITS``/``MITIGATES`` can never arrive as a positive parent.
    """
    source_col = [str(value or "").strip() for value in sources]
    target_col = [str(value or "").strip() for value in targets]
    predicate_col = [str(value or "").strip().upper() for value in predicates]
    weight_col = np.asarray([_typed_edge_weight(value) for value in weights], dtype=np.float64)
    floor = float(min_confidence)
    keep = np.asarray(
        [
            bool(
                weight >= floor
                and predicate in _CAUSAL_PREDICATE_SET
                and (not causal_only or _is_clean_causal_edge(source, predicate, target))
            )
            for source, target, predicate, weight in zip(
                source_col, target_col, predicate_col, weight_col, strict=True
            )
        ],
        dtype=bool,
    )
    if not keep.any():
        return CAUSAL_EDGE_ARROW_SCHEMA.empty_table()
    candidates = np.flatnonzero(keep)
    ranked = candidates[np.argsort(-weight_col[candidates], kind="stable")][: max(1, int(limit))]
    return causal_edge_columns(
        [source_col[int(idx)] for idx in ranked],
        [target_col[int(idx)] for idx in ranked],
        weight_col[ranked],
        [predicate_col[int(idx)] for idx in ranked],
    )


class CognitiveLakehouse:
    """Unified zero-copy columnar analytical substrate over Parquet, Arrow IPC WAL, and LadybugDB Arrow."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        graph_store: Any | None = None,
        telemetry_dir: Path | str | None = None,
        metrics_path: Path | str | None = None,
        trajectories_path: Path | str | None = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else resolve_atlas_data_root()
        self.graph_store = graph_store
        if telemetry_dir is not None:
            self._telemetry_dir_override: Path | None = Path(telemetry_dir)
        elif metrics_path is not None:
            mp = Path(metrics_path)
            self._telemetry_dir_override = (
                (mp.parent / "telemetry") if mp.suffix.lower() == ".jsonl" else mp
            )
        else:
            self._telemetry_dir_override = None
        self.trajectories_path = (
            Path(trajectories_path) if trajectories_path is not None else (self.base_dir / "trajectories.parquet")
        )

    def _empty_graph_arrow(self) -> pa.Table:
        return pa.table({
            "src": pa.array([], type=pa.string()),
            "pred": pa.array([], type=pa.string()),
            "dst": pa.array([], type=pa.string()),
            "conf": pa.array([], type=pa.float64()),
        })

    def export_graph_arrow(self) -> pa.Table:
        """Exports active directed edges from LadybugDB directly as zero-copy Apache Arrow."""
        gs = self.graph_store
        conn = getattr(gs, "conn", None) if gs is not None else None
        if conn is not None:
            lock = getattr(gs, "_graph_lock", None)
            cypher = (
                "MATCH (a:Entity)-[r:RELATION]->(b:Entity) "
                "RETURN a.name AS src, r.predicate AS pred, b.name AS dst, r.confidence AS conf"
            )
            try:
                if lock is not None:
                    with lock:
                        res = conn.execute(cypher)
                        return res.get_as_arrow()
                res = conn.execute(cypher)
                return res.get_as_arrow()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
                log_event("l2_semantic.lakehouse", "DEBUG", "Ladybug Arrow export fallback: %s", exc)
        nx_g = getattr(gs, "nx_graph", None) if gs is not None else None
        if nx_g is not None and hasattr(nx_g, "edges"):
            srcs, preds, dsts, confs = [], [], [], []
            for u, v, d in nx_g.edges(data=True):
                pred = str((d or {}).get("predicate") or "")
                if pred in ("CONTAINS", "SYNONYM"):
                    continue
                srcs.append(str(u))
                preds.append(pred or "RELATION")
                dsts.append(str(v))
                confs.append(resolve_confidence((d or {}).get("confidence"), default=MISSING_CONFIDENCE_DEFAULT))
            if srcs:
                return pa.table({
                    "src": pa.array(srcs, type=pa.string()),
                    "pred": pa.array(preds, type=pa.string()),
                    "dst": pa.array(dsts, type=pa.string()),
                    "conf": pa.array(confs, type=pa.float64()),
                })
        return self._empty_graph_arrow()

    def _resolve_trajectory_table(
        self,
        trajectory_table: pa.Table | None = None,
        trajectory_buffer: Any | None = None,
    ) -> pa.Table | None:
        if trajectory_table is not None:
            return trajectory_table
        if trajectory_buffer is not None and callable(getattr(trajectory_buffer, "to_arrow_table", None)):
            tbl = trajectory_buffer.to_arrow_table()
            if tbl is not None and tbl.num_rows > 0:
                return tbl
        if self.trajectories_path.is_file() and self.trajectories_path.stat().st_size > 0:
            try:
                return pq.read_table(self.trajectories_path)
            except (OSError, ValueError, RuntimeError, pa.ArrowInvalid) as exc:
                log_event("l2_semantic.lakehouse", "DEBUG", "Parquet read fallback: %s", exc)
        return None

    def query_trajectories_sql(  # Boundary I/O: read-only DuckDB SQL query over Arrow table
        self,
        sql_query: str,
        *,
        trajectory_table: pa.Table | None = None,
        trajectory_buffer: Any | None = None,
    ) -> list[tuple[Any, ...]]:
        """Executes vectorized read-only DuckDB SQL directly over Arrow trajectories table."""
        tbl = self._resolve_trajectory_table(trajectory_table=trajectory_table, trajectory_buffer=trajectory_buffer)
        if tbl is None or tbl.num_rows == 0:
            return []
        con = duckdb.connect(":memory:")
        try:
            con.register("trajectories", tbl)
            return con.execute(sql_query).fetchall()
        except (duckdb.Error, ValueError, RuntimeError, TypeError) as exc:
            log_event("l2_semantic.lakehouse", "DEBUG", "DuckDB trajectories SQL note: %s", exc)
            return []
        finally:
            con.close()

    def select_high_surprise_episodes(  # Boundary I/O: DuckDB Arrow episode selection
        self,
        top_k: int = 32,
        window_s: float = 86400.0,
        *,
        min_pain: float = 0.0,
        trajectory_table: pa.Table | None = None,
        trajectory_buffer: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Selects top-K high-surprise / high-pain counterfactual episodes via DuckDB over Arrow/Parquet."""
        k = max(1, int(top_k))
        tbl = self._resolve_trajectory_table(trajectory_table=trajectory_table, trajectory_buffer=trajectory_buffer)
        if tbl is None or tbl.num_rows == 0:
            return []

        cols = set(tbl.column_names)
        has_meta = "metadata" in cols
        meta_ref = "CAST(metadata AS VARCHAR)"

        def _meta_str(field: str) -> str:
            if not has_meta:
                return "NULL"
            return (
                f"(CASE WHEN json_valid({meta_ref}) "
                f"THEN NULLIF(json_extract_string({meta_ref}, '$.{field}'), '') END)"
            )

        def _meta_num(field: str) -> str:
            if not has_meta:
                return "NULL"
            return (
                f"(CASE WHEN json_valid({meta_ref}) "
                f"THEN TRY_CAST(json_extract_string({meta_ref}, '$.{field}') AS DOUBLE) END)"
            )

        ts_expr = "COALESCE(CAST(timestamp AS DOUBLE), 0.0)" if "timestamp" in cols else "0.0"
        rew_expr = "COALESCE(CAST(reward AS DOUBLE), 0.0)" if "reward" in cols else "0.0"
        pe_col = "COALESCE(CAST(prediction_error AS DOUBLE), 0.0)" if "prediction_error" in cols else "0.0"
        unc_expr = "COALESCE(CAST(uncertainty AS DOUBLE), 0.0)" if "uncertainty" in cols else "0.0"
        cost_col = "COALESCE(CAST(actual_cost AS DOUBLE), 0.0)" if "actual_cost" in cols else "0.0"
        ent_col = "COALESCE(CAST(entity AS VARCHAR), '')" if "entity" in cols else "''"
        pe_expr = f"COALESCE({_meta_num('prediction_error')}, {pe_col})"
        cost_expr = f"COALESCE({_meta_num('actual_cost')}, {cost_col})"
        ent_expr = f"COALESCE({_meta_str('entity')}, {ent_col})"
        unc_pred = f"COALESCE({_meta_num('uncertainty')}, {unc_expr})"
        act_col = "action_name" if "action_name" in cols else ("action" if "action" in cols else None)
        act_expr = f"COALESCE(CAST({act_col} AS VARCHAR), 'inspect')" if act_col else "'inspect'"
        act_expr = f"COALESCE({_meta_str('action')}, {act_expr})"
        step_expr = "COALESCE(CAST(step_id AS BIGINT), 0)" if "step_id" in cols else "0"

        con = duckdb.connect(":memory:")
        try:
            con.register("traj", tbl)
            rows = con.execute(
                f"""
                WITH enriched AS (
                    SELECT
                        {step_expr} AS step_id,
                        {act_expr} AS action_name,
                        {ent_expr} AS entity,
                        {rew_expr} AS reward,
                        {pe_expr} AS prediction_error,
                        {unc_pred} AS uncertainty,
                        {cost_expr} AS actual_cost,
                        {ts_expr} AS ts,
                        (
                            (CASE WHEN ({rew_expr}) < 0.0 THEN -({rew_expr}) ELSE 0.0 END)
                            + ABS(CASE WHEN ABS({pe_expr}) > 0.0 THEN ({pe_expr}) ELSE ({unc_pred}) END)
                            + GREATEST(0.0, ({cost_expr}))
                        ) AS pain_score,
                        MAX({ts_expr}) OVER () AS max_ts
                    FROM traj
                )
                SELECT step_id, action_name, entity, reward, prediction_error, uncertainty, actual_cost, ts, pain_score
                FROM enriched
                WHERE (max_ts <= 0.0 OR ts >= max_ts - ?)
                  AND pain_score > ?
                ORDER BY pain_score DESC, step_id DESC
                LIMIT ?
                """,
                [float(max(0.0, window_s)), float(min_pain), k],
            ).fetchall()
        finally:
            con.close()

        return [
            {
                "step_id": int(r[0]),
                "action": str(r[1] or "inspect"),
                "action_name": str(r[1] or "inspect"),
                "entity": str(r[2] or ""),
                "reward": float(r[3]),
                "prediction_error": float(r[4]),
                "uncertainty": float(r[5]),
                "actual_cost": float(r[6]),
                "timestamp": float(r[7]),
                "pain_score": round(float(r[8]), 6),
            }
            for r in rows
        ]

    def build_notears_trajectory_matrix(
        self,
        max_rows: int = 256,
        min_support: int = 3,
        *,
        trajectory_table: pa.Table | None = None,
        trajectory_buffer: Any | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Builds an ontologically grounded float64 trajectory matrix via Polars + Ladybug Arrow."""
        tbl = self._resolve_trajectory_table(trajectory_table=trajectory_table, trajectory_buffer=trajectory_buffer)
        if tbl is None or tbl.num_rows == 0:
            return np.empty((0, 0), dtype=np.float64), []

        df = pl.from_arrow(tbl)
        if isinstance(df, pl.Series):
            df = df.to_frame()
        vec_col = next((c for c in ("state_vector", "latent_vector") if c in df.columns), None)
        if vec_col is None or df.height == 0:
            return np.empty((0, 0), dtype=np.float64), []

        sort_cols = [c for c in ("session_id", "timestamp", "step_id") if c in df.columns]
        if sort_cols:
            df = df.sort(sort_cols)
        if df.height > max_rows:
            df = df.tail(int(max_rows))

        # Vectorized filter & support ranking of ontological entity identifiers
        graph_arrow = self.export_graph_arrow()
        graph_entities: list[str] = []
        if graph_arrow.num_rows > 0:
            gdf = pl.from_arrow(graph_arrow)
            raw_g = pl.concat([gdf.get_column("src"), gdf.get_column("dst")]).drop_nulls().unique().to_arrow().to_numpy(zero_copy_only=False)
            graph_entities = [str(x).strip() for x in raw_g if is_ontological_domain_entity(x)]

        obs_entities: list[str] = []
        label_col = next((c for c in ("entity", "action_name", "tool_name") if c in df.columns), None)
        if label_col is not None:
            ent_counts = (
                df.select(pl.col(label_col).cast(pl.String).alias("ent"))
                .drop_nulls()
                .group_by("ent")
                .len()
                .filter(pl.col("len") >= max(1, int(min_support)))
                .sort("len", descending=True)
            )
            obs_entities = [
                str(e).strip()
                for e in ent_counts.get_column("ent").cast(pl.String).to_arrow().to_numpy(zero_copy_only=False)
                if is_ontological_domain_entity(e)
            ]
            if not obs_entities:
                raw_ents = (
                    df.get_column(label_col).cast(pl.String).drop_nulls().unique(maintain_order=True).to_arrow().to_numpy(zero_copy_only=False)
                )
                obs_entities = [str(e).strip() for e in raw_ents if is_ontological_domain_entity(e)]

        raw_vecs = df.get_column(vec_col).to_numpy()
        if isinstance(raw_vecs, np.ndarray) and raw_vecs.ndim == 2 and np.issubdtype(raw_vecs.dtype, np.number):
            mat_f64 = np.asarray(raw_vecs, dtype=np.float64)
            if mat_f64.shape[0] == 0 or mat_f64.shape[1] == 0:
                return np.empty((0, 0), dtype=np.float64), []
            finite_rows = np.all(np.isfinite(mat_f64), axis=1)
            mat = np.ascontiguousarray(mat_f64[finite_rows], dtype=np.float64)
            if mat.shape[0] == 0:
                return np.empty((0, 0), dtype=np.float64), []
        else:
            valid_rows = []
            for v in raw_vecs:
                if v is None or len(v) == 0:
                    continue
                arr = np.asarray(v, dtype=np.float64).ravel()
                if arr.size > 0 and np.all(np.isfinite(arr)):
                    valid_rows.append(arr)
            if not valid_rows:
                return np.empty((0, 0), dtype=np.float64), []
            min_dim = min(len(v) for v in valid_rows)
            mat = np.ascontiguousarray(np.stack([v[:min_dim] for v in valid_rows], axis=0), dtype=np.float64)
        pool: list[str] = []
        for cand in obs_entities + graph_entities:
            if cand not in pool:
                pool.append(cand)
        if not pool:
            return np.empty((0, 0), dtype=np.float64), []

        # Keep at most min(min_dim, len(pool)) ontologically grounded columns (highest variance first)
        k_cols = min(mat.shape[1], max(len(pool), 2))
        col_sd = np.std(mat, axis=0) if mat.shape[0] > 1 else np.zeros(mat.shape[1], dtype=np.float64)
        top_cols = sorted([int(i) for i in np.argsort(col_sd, kind="stable")[::-1][:k_cols]])
        x_out = np.ascontiguousarray(mat[:, top_cols], dtype=np.float64)

        names: list[str] = []
        used: set[str] = set()
        for idx in range(x_out.shape[1]):
            if idx < len(pool):
                nm = pool[idx]
            else:
                anchor = pool[idx % len(pool)]
                root = anchor.split(":", 1)[-1] if ":" in anchor else anchor
                nm = f"{root}:axis_{top_cols[idx]}"
                while nm in used:
                    nm = f"{nm}_x"
            used.add(nm)
            names.append(nm)
        return x_out, names

    def _telemetry_dir(self) -> Path:
        if self._telemetry_dir_override is not None:
            return Path(self._telemetry_dir_override)
        return self.base_dir / "telemetry"

    def _load_arrow_telemetry_pl(self, table_name: str, *, last_n: int | None = None) -> pl.DataFrame:
        tel_dir = self._telemetry_dir()
        frames: list[pl.DataFrame] = []
        if self._telemetry_dir_override is None and self.base_dir.resolve() == resolve_atlas_data_root().resolve():
            ring = get_arrow_ring()
            if ring is not None and hasattr(ring, "to_arrow"):
                try:
                    batch = ring.to_arrow(table_name, last_n=last_n)
                    if batch is not None:
                        df_ram = pl.from_arrow(batch)
                        if df_ram is not None and df_ram.height > 0:
                            # Warstwa RAM nie moze obcinac historii dyskowej (Parquet/WAL).
                            frames.append(df_ram)
                except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                    log_event("substrate.lakehouse", "DEBUG", "Live arrow ring read skipped for %s: %s", table_name, exc)
        pq_dir = tel_dir / "parquet" / table_name
        if pq_dir.is_dir():
            for pq_file in sorted(pq_dir.rglob("*.parquet")):
                try:
                    # Tier 3: kolumnowe skanowanie przez LazyFrame + silnik streaming
                    lf_pq = pl.scan_parquet(str(pq_file))
                    df_pq = lf_pq.collect(engine="streaming")
                    if df_pq.height > 0:
                        frames.append(df_pq)
                except (OSError, ValueError, RuntimeError, pa.ArrowInvalid, PolarsError) as exc:
                    log_event("substrate.lakehouse", "DEBUG", "Parquet read skipped %s (%s): %s", table_name, pq_file, exc)
        wal_dir = tel_dir / "wal"
        if wal_dir.is_dir():
            for wf in sorted(wal_dir.glob(f"{table_name}*.arrows")):
                if wf.is_file() and wf.stat().st_size > 0:
                    try:
                        lf_wal = pl.scan_ipc(str(wf))
                        df_wal = lf_wal.collect(engine="streaming")
                        if df_wal.height > 0:
                            frames.append(df_wal)
                        continue
                    except (OSError, ValueError, RuntimeError, pa.ArrowInvalid, PolarsError) as exc:
                        log_event("substrate.lakehouse", "DEBUG", "WAL streaming scan skipped %s (%s): %s", table_name, wf, exc)
                    try:
                        with pa_ipc.open_stream(wf) as reader:
                            tbl = reader.read_all()
                        if tbl.num_rows > 0:
                            frames.append(pl.from_arrow(tbl))
                    except (OSError, pa.ArrowInvalid, ValueError) as exc:
                        log_event("substrate.lakehouse", "DEBUG", "WAL segment skipped %s (%s): %s", table_name, wf, exc)
        if not frames:
            return pl.DataFrame()
        df_all = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
        # Pelna historia RAM+Parquet/WAL z dedupem po (pid, seq_id) — pozniejsza warstwa
        # (Parquet/WAL) wygrywa duplikat, zaden zapis nie moze zniknac z historii.
        dedup_keys = [c for c in ("pid", "seq_id") if c in df_all.columns]
        if len(dedup_keys) == 2:
            df_all = df_all.unique(subset=dedup_keys, keep="last", maintain_order=True)
        return df_all.tail(int(last_n)) if last_n is not None and df_all.height > int(last_n) else df_all

    def extract_external_truth_calibration_pairs(
        self,
        *,
        tolerance_s: float = 300.0,
        window_s: float | None = None,
        max_rows: int = 50_000,
    ) -> tuple[pa.Table, dict[str, int]]:
        """Pair recalls with the nearest future external truth in the same session."""
        schema = pa.schema([
            ("pid", pa.int64()),
            ("seq_id", pa.int64()),
            ("session_id", pa.string()),
            ("recall_epoch_s", pa.float64()),
            ("truth_epoch_s", pa.float64()),
            ("label", pa.float32()),
            ("provenance", pa.string()),
            ("score", pa.float64()),
        ])
        recalls_df = self._load_arrow_telemetry_pl("ops_recall")
        truths_df = self._load_arrow_telemetry_pl("module_events")
        recall_columns = {"pid", "seq_id", "session_id", "epoch_s", "gate_top_score"}
        truth_columns = {"session_id", "epoch_s", "tag", "event_kind", "detail"}
        if not recall_columns.issubset(recalls_df.columns):
            return pa.Table.from_batches([], schema=schema), {"records": 0, "paired": 0, "echo_rejected": 0, "no_truth": 0}

        recalls = recalls_df.lazy().select(
            pl.col("pid").cast(pl.Int64),
            pl.col("seq_id").cast(pl.Int64),
            pl.col("session_id").cast(pl.String),
            pl.col("epoch_s").cast(pl.Float64),
            pl.col("gate_top_score").cast(pl.Float64).alias("score"),
        ).filter(pl.col("epoch_s").is_not_null())
        if window_s is not None and float(window_s) > 0.0:
            cutoff = time.time() - float(window_s)
            recalls = recalls.filter(pl.col("epoch_s") >= cutoff)
        recalls = recalls.sort("epoch_s").tail(max(int(max_rows), 0))

        if truth_columns.issubset(truths_df.columns):
            truths = (
                truths_df.lazy()
                .filter(
                    (pl.col("tag").cast(pl.String) == "CALIB:TRUTH")
                    & pl.col("event_kind").cast(pl.String).is_in(["external_truth_pos", "external_truth_neg"])
                )
                .select(
                    pl.col("session_id").cast(pl.String),
                    pl.col("epoch_s").cast(pl.Float64).alias("truth_epoch_s"),
                    pl.when(pl.col("event_kind").cast(pl.String) == "external_truth_pos")
                    .then(pl.lit(1.0, dtype=pl.Float32))
                    .otherwise(pl.lit(0.0, dtype=pl.Float32)).alias("label"),
                    pl.when(pl.col("detail").cast(pl.String).str.contains("src=action_outcome"))
                    .then(pl.lit("external_outcome"))
                    .when(pl.col("detail").cast(pl.String).str.contains("src=corroboration"))
                    .then(pl.lit("external_corroboration"))
                    .when(pl.col("detail").cast(pl.String).str.contains("src=falsification"))
                    .then(pl.lit("external_falsification"))
                    .otherwise(pl.lit(None, dtype=pl.String)).alias("provenance"),
                )
                .filter(pl.col("session_id").is_not_null() & pl.col("truth_epoch_s").is_not_null())
            )
            truth_sessions = truths.select("session_id").unique().with_columns(pl.lit(True).alias("_has_truth"))
        else:
            truths = pl.LazyFrame(schema={
                "session_id": pl.String,
                "truth_epoch_s": pl.Float64,
                "label": pl.Float32,
                "provenance": pl.String,
            })
            truth_sessions = pl.LazyFrame(schema={"session_id": pl.String, "_has_truth": pl.Boolean})

        # Polars as-of requires the join key to be sorted within each by-group.
        paired = recalls.sort(["session_id", "epoch_s"]).join_asof(
            truths.sort(["session_id", "truth_epoch_s"]),
            left_on="epoch_s",
            right_on="truth_epoch_s",
            by="session_id",
            strategy="forward",
            tolerance=max(float(tolerance_s), 0.0),
        ).join(truth_sessions, on="session_id", how="left")

        aggregates = paired.select(
            pl.len().cast(pl.Int64).alias("records"),
            pl.col("truth_epoch_s").is_not_null().sum().cast(pl.Int64).alias("paired"),
            (pl.col("truth_epoch_s").is_null() & pl.col("_has_truth").is_null())
            .sum().cast(pl.Int64).alias("echo_rejected"),
            (pl.col("truth_epoch_s").is_null() & pl.col("_has_truth").fill_null(False))
            .sum().cast(pl.Int64).alias("no_truth"),
        ).collect()
        stats = {name: int(aggregates.get_column(name)[0]) for name in ("records", "paired", "echo_rejected", "no_truth")}

        output = (
            paired.filter(pl.col("truth_epoch_s").is_not_null())
            .select(
                pl.col("pid").cast(pl.Int64),
                pl.col("seq_id").cast(pl.Int64),
                pl.col("session_id").cast(pl.String),
                pl.col("epoch_s").cast(pl.Float64).alias("recall_epoch_s"),
                pl.col("truth_epoch_s").cast(pl.Float64),
                pl.col("label").cast(pl.Float32),
                pl.col("provenance").cast(pl.String),
                pl.col("score").cast(pl.Float64),
            )
            .collect(engine="streaming")
            .to_arrow()
            .cast(schema)
        )
        return output, stats

    def extract_external_truth_map(
        self,
        *,
        tolerance_s: float = 300.0,
        window_s: float | None = None,
        max_rows: int = 50_000,
    ) -> dict[tuple[int, int], float]:
        """Return recall identity labels derived solely from the shared pair table."""
        pairs, _ = self.extract_external_truth_calibration_pairs(
            tolerance_s=tolerance_s,
            window_s=window_s,
            max_rows=max_rows,
        )
        if pairs.num_rows == 0:
            return {}
        frame = pl.from_arrow(pairs)
        pids = frame.get_column("pid").to_arrow().to_numpy(zero_copy_only=False)
        seqs = frame.get_column("seq_id").to_numpy()
        labels = frame.get_column("label").to_numpy()
        return {(int(p), int(s)): float(lbl) for p, s, lbl in zip(pids, seqs, labels, strict=True)}

    def extract_calibration_dataset(
        self,
        window_s: float = 604800.0,
        max_rows: int = 4096,
    ) -> pl.DataFrame:
        """Builds a structured Polars calibration dataset strictly from Arrow Lakehouse."""
        df_rec = self._load_arrow_telemetry_pl("ops_recall", last_n=max_rows)
        df_st = self._load_arrow_telemetry_pl("state_ticks", last_n=max_rows)
        if df_rec.height > 0:
            if df_st.height > 0:
                df_j = df_rec.join(
                    df_st.select(["pid", "seq_id", "u_epist_nats", "u_contra_nats"]),
                    on=["pid", "seq_id"],
                    how="left",
                )
            else:
                df_j = df_rec.with_columns(
                    pl.lit(0.0).alias("u_epist_nats"),
                    pl.lit(0.0).alias("u_contra_nats"),
                )
            max_ep = float(df_j["epoch_s"].max() or 0.0)
            if max_ep > 0.0 and window_s > 0.0:
                df_j = df_j.filter(pl.col("epoch_s") >= (max_ep - float(window_s)))
            df_j = df_j.tail(int(max_rows))
            if df_j.height > 0:
                return df_j.select([
                    pl.col("epoch_s").cast(pl.Float64),
                    pl.col("gate_top_score").cast(pl.Float64).alias("score"),
                    pl.when(pl.col("decision") == 3)
                    .then(pl.lit("CONFLICT_ESCALATE"))
                    .when(pl.col("decision") == 2)
                    .then(pl.lit("ABSTAIN_UNKNOWN"))
                    .otherwise(pl.lit("ADMIT"))
                    .alias("decision"),
                    pl.col("u_epist_nats").fill_null(0.0).cast(pl.Float64).alias("u_epist"),
                    pl.col("u_contra_nats").fill_null(0.0).cast(pl.Float64).alias("u_contra"),
                    pl.when(pl.col("query_type") == 2)
                    .then(pl.lit("symbolic"))
                    .otherwise(pl.lit("prose"))
                    .alias("query_type"),
                ])
        return pl.DataFrame(schema={
            "epoch_s": pl.Float64,
            "score": pl.Float64,
            "decision": pl.String,
            "u_epist": pl.Float64,
            "u_contra": pl.Float64,
            "query_type": pl.String,
        })

    def extract_self_introspection_window(
        self,
        pid: int | None = None,
        max_rows: int = 512,
    ) -> pl.DataFrame:
        """Extracts flat Polars telemetry DataFrame for GMM-BIC regimes, MinCovDet, and Sleep Gate."""
        intro_schema = {
            "epoch_s": pl.Float64,
            "seq_id": pl.Int64,
            "event": pl.String,
            "free_energy_F": pl.Float64,
            "jepa_divergence": pl.Float64,
            "effective_rank": pl.Float64,
            "ttt_step_energy": pl.Float64,
            "u_epist_nats": pl.Float64,
            "u_contra_nats": pl.Float64,
            "mcts_simulations": pl.Float64,
            "spans_ms_nrem": pl.Float64,
            "coh_l0_l1_before": pl.Float64,
            "coh_l0_l1_after": pl.Float64,
        }
        df_st = self._load_arrow_telemetry_pl("state_ticks", last_n=max(max_rows * 2, 1024))
        if df_st.height <= 0:
            return pl.DataFrame(schema=intro_schema)
        df_st = df_st.filter(pl.col("lifecycle_phase") != 0)
        if pid is not None:
            df_st = df_st.filter(pl.col("pid") == int(pid))
        if df_st.height <= 0:
            return pl.DataFrame(schema=intro_schema)
        df_rec = self._load_arrow_telemetry_pl("ops_recall", last_n=max(max_rows * 2, 1024))
        df_slp = self._load_arrow_telemetry_pl("ops_sleep", last_n=max_rows)
        joined = df_st
        if df_rec.height > 0:
            joined = joined.join(
                df_rec.select(["pid", "seq_id", "mcts_simulations"]),
                on=["pid", "seq_id"],
                how="left",
            )
        else:
            joined = joined.with_columns(pl.lit(0.0).alias("mcts_simulations"))
        if df_slp.height > 0:
            joined = joined.join(
                df_slp.select(["pid", "seq_id", "span_nrem_ms", "coh_l0_l1_before", "coh_l0_l1_after"]),
                on=["pid", "seq_id"],
                how="left",
            )
        else:
            joined = joined.with_columns([
                pl.lit(None, dtype=pl.Float64).alias("span_nrem_ms"),
                pl.lit(None, dtype=pl.Float64).alias("coh_l0_l1_before"),
                pl.lit(None, dtype=pl.Float64).alias("coh_l0_l1_after"),
            ])
        if "ttt_step_energy" not in joined.columns:
            joined = joined.with_columns(pl.lit(0.0).alias("ttt_step_energy"))
        ev_map = {1: "recall", 2: "remember", 3: "sleep", 4: "cognitive_pulse", 5: "what_if"}
        return joined.select([
            pl.col("epoch_s").cast(pl.Float64),
            pl.col("seq_id").cast(pl.Int64),
            pl.col("event_kind").replace_strict(ev_map, default="unknown", return_dtype=pl.String).alias("event"),
            pl.col("free_energy_nats").cast(pl.Float64).alias("free_energy_F"),
            pl.col("jepa_divergence").cast(pl.Float64),
            pl.col("effective_rank").cast(pl.Float64),
            pl.col("ttt_step_energy").fill_null(0.0).cast(pl.Float64),
            pl.col("u_epist_nats").cast(pl.Float64),
            pl.col("u_contra_nats").cast(pl.Float64),
            pl.col("mcts_simulations").fill_null(0.0).cast(pl.Float64),
            pl.col("span_nrem_ms").cast(pl.Float64).alias("spans_ms_nrem"),
            pl.col("coh_l0_l1_before").cast(pl.Float64),
            pl.col("coh_l0_l1_after").cast(pl.Float64),
        ]).sort(["epoch_s", "seq_id"]).tail(int(max_rows))

    def export_causal_subgraph_arrow(
        self,
        min_confidence: float = 0.0,
        limit: int = 10000,
        *,
        causal_only: bool = True,
    ) -> pa.Table:
        """Export the causal subgraph as the canonical typed Arrow edge table.

        Both the LadybugDB and the networkx path return exactly
        ``CAUSAL_EDGE_ARROW_SCHEMA`` (source, target, weight, predicate, polarity):
        columns are assembled through ``causal_edge_columns``, so polarity is derived
        once from the bus predicate vocabulary, the stored predicate travels with the edge,
        and an absent confidence is the documented default instead of a per-caller guess.
        ``causal_only`` keeps the metadata-endpoint guard (``self:``/``raport:``...), while
        the predicate column is ALWAYS filtered on the bus vocabulary: a predicate outside
        ``POSITIVE_PREDICATES|INHIBITING_PREDICATES`` has no place on this schema, so it is
        dropped instead of being signed by a guess.
        """
        gs = self.graph_store
        empty = CAUSAL_EDGE_ARROW_SCHEMA.empty_table()
        if gs is None:
            return empty
        conn = getattr(gs, "conn", None)
        if conn is not None:
            lock = getattr(gs, "_graph_lock", None)
            endpoint_guard = ""
            if causal_only:
                endpoint_guard = f"AND {_cypher_metadata_free('a.name')} AND {_cypher_metadata_free('b.name')} "
            cypher = (
                "MATCH (a)-[r:RELATION]->(b) "
                "WHERE r.confidence >= $min_conf "
                f"AND UPPER(r.predicate) IN [{_CYPHER_PREDICATE_LIST}] "
                f"{endpoint_guard}"
                "RETURN a.name AS source, r.predicate AS predicate, b.name AS target, "
                "r.confidence AS weight ORDER BY r.confidence DESC LIMIT $lim"
            )
            params = {"min_conf": float(min_confidence), "lim": max(1, int(limit))}
            try:
                if lock is not None:
                    with lock:
                        result = conn.execute(cypher, params)
                        table = result.get_as_arrow()
                else:
                    result = conn.execute(cypher, params)
                    table = result.get_as_arrow()
                sources = table.column("source").to_numpy(zero_copy_only=False)
                targets = table.column("target").to_numpy(zero_copy_only=False)
                predicates = table.column("predicate").to_numpy(zero_copy_only=False)
                weights = table.column("weight").to_numpy(zero_copy_only=False)
                return _causal_edge_table_from_columns(
                    sources,
                    targets,
                    weights,
                    predicates,
                    min_confidence=min_confidence,
                    causal_only=causal_only,
                    limit=limit,
                )
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                log_event("substrate.lakehouse", "WARNING", "export_causal_subgraph_arrow Ladybug fallback: %s", exc)
        nxg = getattr(gs, "nx_graph", None)
        if nxg is None or not hasattr(nxg, "edges"):
            return empty
        nxg_lock = getattr(gs, "_graph_lock", None) or getattr(nxg, "_lock", None) or getattr(nxg, "lock", None)
        source_col: list[str] = []
        target_col: list[str] = []
        weight_col: list[float] = []
        predicate_col: list[str] = []
        with nxg_lock if nxg_lock is not None else contextlib.nullcontext():
            for source, target, attrs in nxg.edges(data=True):
                source_col.append(str(source))
                target_col.append(str(target))
                predicate_col.append(str(attrs.get("predicate") or ""))
                weight_col.append(_typed_edge_weight(attrs.get("confidence", attrs.get("weight"))))
        return _causal_edge_table_from_columns(
            source_col,
            target_col,
            weight_col,
            predicate_col,
            min_confidence=min_confidence,
            causal_only=causal_only,
            limit=limit,
        )

    def extract_introspection_and_calibration_window(
        self,
        *,
        pid: int | None = None,
        max_rows: int = 512,
        window_s: float = 604800.0,
    ) -> dict[str, pl.DataFrame]:
        """Extracts paired Polars telemetry windows for Self-Introspection and PAVA Calibration."""
        return {
            "introspection": self.extract_self_introspection_window(pid=pid, max_rows=max_rows),
            "calibration": self.extract_calibration_dataset(window_s=window_s, max_rows=max_rows),
        }
