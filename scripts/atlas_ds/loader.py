"""Atomic Snapshot & Pure Columnar Polars/Arrow Lakehouse Telemetry Loader."""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

TELEMETRY_TABLES: tuple[str, ...] = (
    "state_ticks",
    "ops_recall",
    "ops_write",
    "ops_sleep",
    "ops_system2",
    "ops_rpc",
    "module_events",
)

_TRANSIENT_SUFFIXES: tuple[str, ...] = (".tmp", ".partial", ".lock")

_FALLBACK_SPECS: dict[str, tuple[tuple[str, str], ...]] = {
    "state_ticks": (
        ("seq_id", "i64"), ("pid", "i32"), ("cid", "u64"), ("eid", "str"), ("cid_hex", "str"),
        ("mono_ns", "i64"), ("epoch_s", "f64"), ("lifecycle_phase", "u8"), ("event_kind", "u8"),
        ("regime_id", "u8"), ("ttt_step", "i32"), ("ttt_step_energy", "f32"),
        ("ttt_lifetime_energy", "f32"), ("jepa_cosine_dist", "f32"), ("jepa_divergence", "f32"),
        ("query_novelty_dist", "f32"), ("f_hier_nats", "f32"), ("vicreg_loss", "f32"),
        ("hopfield_energy", "f32"), ("effective_rank", "f32"), ("free_energy_nats", "f32"),
        ("cpof_count", "i32"), ("cpof_severity_prob", "f32"), ("stiefel_ortho_err", "f64"),
        ("stiefel_evr_gain", "f32"), ("coh_l0_l1", "f32"), ("coh_l1_l2", "f32"),
        ("tau0_delta", "f32"), ("tau1_delta", "f32"), ("tau2_delta", "f32"),
        ("tau0_chord", "f32"), ("tau1_chord", "f32"), ("tau2_chord", "f32"),
        ("u_alea_nats", "f32"), ("u_epist_nats", "f32"), ("u_contra_nats", "f32"),
    ),
    "ops_recall": (
        ("seq_id", "i64"), ("pid", "i32"), ("eid", "str"), ("cid", "str"),
        ("epoch_s", "f64"), ("session_id", "dict_str"),
        ("outcome", "u8"), ("decision", "u8"), ("latency_ms", "f32"),
        ("span_onnx_q_ms", "f32"), ("span_gather_ms", "f32"), ("span_bm25_ms", "f32"),
        ("span_fuse_ms", "f32"), ("span_gate_ms", "f32"), ("span_mcts_ms", "f32"),
        ("span_knapsack_ms", "f32"), ("ch_kv", "i32"), ("ch_vec", "i32"),
        ("ch_graph", "i32"), ("ch_hot", "i32"), ("gate_threshold", "f32"),
        ("gate_top_score", "f32"), ("tokens_used", "i32"), ("token_budget", "i32"),
        ("tokens_pruned", "i32"), ("winners_cnt", "i32"), ("onnx_q_cache_hit", "bool"),
        ("shannon_entropy_bits", "f32"), ("snr_ratio", "f32"), ("lemma_coverage", "f32"),
        ("coherence_score", "f32"), ("mcts_simulations", "i32"), ("mcts_max_depth", "i32"),
        ("mcts_latency_us", "f32"), ("expected_free_energy_G", "f32"), ("hazard_cost", "f32"),
        ("voc_regime", "u8"), ("query_type", "u8"), ("gate_reason", "dict_str"),
        ("attrib_dense", "f32"), ("attrib_bm25", "f32"), ("attrib_ppr", "f32"),
        ("attrib_jepa", "f32"), ("attrib_ttt", "f32"), ("attrib_cpof_penalty", "f32"),
        ("attrib_synergy", "f32"), ("what_if_latency_ms", "f32"),
        ("do_calculus_confounding_shift", "f32"), ("do_calculus_ate", "f32"),
        ("counterfactual_s3_shift", "f32"),
    ),
    "ops_write": (
        ("seq_id", "i64"), ("pid", "i32"), ("eid", "str"), ("cid", "str"),
        ("epoch_s", "f64"), ("session_id", "dict_str"),
        ("event_kind", "u8"), ("outcome", "u8"), ("source", "u8"), ("latency_ms", "f32"),
        ("span_nlp_ms", "f32"), ("span_arbitrate_ms", "f32"), ("span_onnx_enc_ms", "f32"),
        ("span_kv_wal_ms", "f32"), ("span_usearch_ms", "f32"), ("span_ladybug_ms", "f32"),
        ("span_cpof_ms", "f32"), ("conf", "f32"), ("edges_added", "i32"),
        ("unpromoted_tokens", "i32"), ("vector_indexed", "bool"), ("kv_persisted", "bool"),
        ("audit_verified", "bool"), ("smt_unsat_triggered", "u8"),
        ("smt_unsat_core_len", "u16"), ("graph_mutation_latency_ms", "f32"),
        ("oed_entropy_reduction", "f32"), ("oed_frontier_closed", "u16"),
    ),
    "ops_sleep": (
        ("seq_id", "i64"), ("pid", "i32"), ("eid", "str"), ("cid", "str"),
        ("epoch_s", "f64"), ("trigger_source", "dict_str"),
        ("latency_ms", "f32"), ("span_introspection_ms", "f32"), ("span_nrem_ms", "f32"),
        ("span_rem1_ms", "f32"), ("span_rem2_ms", "f32"), ("span_orphan_gc_ms", "f32"),
        ("span_wal_ms", "f32"), ("replay_episodes_n", "i32"), ("replay_mean_G", "f32"),
        ("replay_mean_mcts_us", "f32"), ("notears_edges", "i32"), ("notears_confounders", "i32"),
        ("notears_h", "f64"), ("notears_status", "dict_str"), ("mala_iterations", "i32"),
        ("mala_converged", "bool"), ("mala_acceptance_rate", "f32"),
        ("coh_l0_l1_before", "f32"), ("coh_l0_l1_after", "f32"),
        ("coh_l1_l2_before", "f32"), ("coh_l1_l2_after", "f32"),
        ("lie_jepa_pairs", "i32"), ("lie_jepa_mean_cos", "f32"), ("lie_jepa_delta_cos", "f32"),
        ("bary_coh_l0_l1_before", "f32"), ("bary_coh_l0_l1_after", "f32"),
        ("bary_coh_l1_l2_before", "f32"), ("bary_coh_l1_l2_after", "f32"),
        ("gw_topology_drift", "f32"), ("sops_total_active", "i32"), ("sops_newly_baked", "i32"),
        ("gmm_k_selected", "u8"), ("gmm_thresh_low", "f32"), ("gmm_thresh_high", "f32"),
        ("latent_confounders_cnt", "u16"), ("records_analyzed", "u32"),
        ("records_consolidated", "u32"), ("records_pruned", "u32"), ("mdl_schemas_baked", "u32"),
        ("mala_temp_scale", "f32"), ("mcd_outlier_frac", "f32"), ("replay_top_k", "u16"),
        ("mdl_bits_saved", "f32"), ("mdl_episodes_compressed", "u32"),
    ),
    "ops_system2": (
        ("seq_id", "i64"), ("pid", "i32"), ("eid", "str"), ("cid", "str"),
        ("epoch_s", "f64"), ("session_id", "dict_str"),
        ("outcome", "u8"), ("decision", "u8"), ("latency_ms", "f32"),
        ("mcts_simulations", "i32"), ("mcts_max_depth", "i32"), ("mcts_latency_us", "f32"),
        ("expected_free_energy_G", "f32"), ("hazard_cost", "f32"),
        ("what_if_latency_ms", "f32"), ("do_calculus_confounding_shift", "f32"),
        ("do_calculus_ate", "f32"), ("counterfactual_s3_shift", "f32"),
    ),
    "ops_rpc": (
        ("seq_id", "i64"), ("pid", "i32"), ("eid", "utf8"), ("cid", "utf8"),
        ("mono_ns", "i64"), ("epoch_s", "f64"), ("session_id", "utf8"),
        ("subsystem", "utf8"), ("method", "utf8"), ("status", "utf8"),
        ("outcome", "u8"), ("latency_ms", "f32"), ("sig", "utf8"),
    ),
    "module_events": (
        ("seq_id", "i64"), ("pid", "i32"), ("eid", "utf8"), ("cid", "utf8"),
        ("mono_ns", "i64"), ("epoch_s", "f64"), ("session_id", "utf8"),
        ("subsystem", "utf8"), ("level", "utf8"), ("tag", "utf8"),
        ("event_kind", "utf8"), ("outcome", "u8"), ("duration_ms", "f32"),
        ("detail", "utf8"),
    ),
}

_PL_TYPES: dict[str, pl.DataType] = {
    "i64": pl.Int64,
    "i32": pl.Int32,
    "u64": pl.UInt64,
    "u32": pl.UInt32,
    "u16": pl.UInt16,
    "u8": pl.UInt8,
    "f64": pl.Float64,
    "f32": pl.Float32,
    "bool": pl.Boolean,
    "dict_str": pl.String,
    "str": pl.String,
    "utf8": pl.String,
}

_PA_TYPES: dict[str, pa.DataType] = {
    "i64": pa.int64(),
    "i32": pa.int32(),
    "u64": pa.uint64(),
    "u32": pa.uint32(),
    "u16": pa.uint16(),
    "u8": pa.uint8(),
    "f64": pa.float64(),
    "f32": pa.float32(),
    "bool": pa.bool_(),
    "dict_str": pa.string(),
    "str": pa.string(),
    "utf8": pa.string(),
}


def _load_table_specs() -> dict[str, tuple[tuple[str, str], ...]]:
    try:
        from atlas_memory.spec.events import TABLE_SPECS
    except ImportError:
        repo_src = Path(__file__).resolve().parent.parent.parent / "src"
        if repo_src.is_dir() and str(repo_src) not in sys.path:
            sys.path.append(str(repo_src))
        try:
            from atlas_memory.spec.events import TABLE_SPECS
        except ImportError:
            return _FALLBACK_SPECS
    return {
        tbl: tuple((name, kind) for name, kind, *_ in spec)
        for tbl, spec in TABLE_SPECS.items()
    }


_RESOLVED_SPECS = _load_table_specs()

ARROW_SCHEMAS: dict[str, pa.Schema] = {
    tbl: pa.schema([pa.field(name, _PA_TYPES.get(kind, pa.string()), nullable=False) for name, kind in spec])
    for tbl, spec in _RESOLVED_SPECS.items()
}

EMPTY_SCHEMAS: dict[str, pl.Schema] = {
    tbl: pl.Schema({name: _PL_TYPES.get(kind, pl.String) for name, kind in spec})
    for tbl, spec in _RESOLVED_SPECS.items()
}


@dataclass(frozen=True, slots=True)
class TelemetryBundle:
    """Immutable bundle of all 7 columnar Polars telemetry tables from an atomic snapshot."""

    source_dir: Path
    snapshot_dir: Path
    snapshot_sha256: str
    state_ticks: pl.DataFrame
    ops_recall: pl.DataFrame
    ops_write: pl.DataFrame
    ops_sleep: pl.DataFrame
    ops_system2: pl.DataFrame
    ops_rpc: pl.DataFrame
    module_events: pl.DataFrame
    pids: list[int]
    qualifying_pids: list[int]
    table_counts: dict[str, int]
    total_rows: int

    def tables(self) -> dict[str, pl.DataFrame]:
        """Returns mapping of canonical table names to their Polars DataFrames."""
        return {
            "state_ticks": self.state_ticks,
            "ops_recall": self.ops_recall,
            "ops_write": self.ops_write,
            "ops_sleep": self.ops_sleep,
            "ops_system2": self.ops_system2,
            "ops_rpc": self.ops_rpc,
            "module_events": self.module_events,
        }


LakehouseBundle = TelemetryBundle


def _is_transient_name(name: str) -> bool:
    low = name.lower()
    return (
        low.endswith(_TRANSIENT_SUFFIXES)
        or ".partial_" in low
        or ".tmp." in low
        or ".lock." in low
    )


def _hash_snapshot_tree(root: Path) -> str:
    hasher = hashlib.sha256()
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and not _is_transient_name(p.name)),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        st = fp.stat()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(st.st_size).encode("ascii"))
        hasher.update(b"\0")
        with fp.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_arrow_table_for_polars(tbl: pa.Table) -> pa.Table:
    """Convert Arrow extension columns (e.g. `pa.fixed_shape_tensor`) to Polars-compatible storage arrays."""
    needs_cast = any(isinstance(field.type, pa.ExtensionType) for field in tbl.schema)
    if not needs_cast:
        return tbl
    new_fields: list[pa.Field] = []
    new_cols: list[pa.ChunkedArray | pa.Array] = []
    for idx, field in enumerate(tbl.schema):
        col = tbl.column(idx)
        if isinstance(field.type, pa.ExtensionType):
            storage_type = field.type.storage_type
            new_fields.append(pa.field(field.name, storage_type, nullable=field.nullable))
            chunks = [chunk.storage for chunk in col.chunks]
            new_cols.append(pa.chunked_array(chunks, type=storage_type))
        else:
            new_fields.append(field)
            new_cols.append(col)
    return pa.Table.from_arrays(new_cols, schema=pa.schema(new_fields))


def snapshot_telemetry_dir(src_dir: Path, dst_dir: Path) -> tuple[Path, str]:
    """Atomically snapshots `parquet/` and `wal/*.{arrows,arrow,ipc}` from `src_dir` to `dst_dir`."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        return dst, _hash_snapshot_tree(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.parent / f"{dst.name}.partial_{os.getpid()}"
    if partial.exists():
        shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, exist_ok=True)

    try:
        src_parquet = src / "parquet"
        if src_parquet.is_dir():
            for pf in sorted(src_parquet.rglob("*.parquet")):
                if not pf.is_file() or _is_transient_name(pf.name):
                    continue
                if any(_is_transient_name(part) for part in pf.relative_to(src_parquet).parts):
                    continue
                rel = pf.relative_to(src)
                target = partial / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pf, target)

        src_wal = src / "wal"
        if src_wal.is_dir():
            dst_wal = partial / "wal"
            dst_wal.mkdir(parents=True, exist_ok=True)
            for wf in sorted(src_wal.iterdir()):
                if not wf.is_file() or _is_transient_name(wf.name):
                    continue
                if wf.suffix.lower() not in (".arrows", ".arrow", ".ipc"):
                    continue
                shutil.copy2(wf, dst_wal / wf.name)

        sha256 = _hash_snapshot_tree(partial)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        os.replace(partial, dst)
        return dst, sha256
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def _cast_categoricals_to_string(df: pl.DataFrame) -> pl.DataFrame:
    cat_cols = [
        name for name, dtype in df.schema.items()
        if isinstance(dtype, (pl.Categorical, pl.Enum))
    ]
    if not cat_cols:
        return df
    return df.cast({col: pl.String for col in cat_cols})


def _read_table_from_snapshot(snap_dir: Path, table_name: str) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []

    pq_dir = snap_dir / "parquet" / table_name
    if pq_dir.is_dir():
        for pf in sorted(pq_dir.rglob("*.parquet")):
            if not pf.is_file() or _is_transient_name(pf.name) or pf.stat().st_size == 0:
                continue
            try:
                df_pq = _cast_categoricals_to_string(pl.scan_parquet(str(pf)).collect(engine="streaming"))
            except (pl.exceptions.PolarsError, ValueError, TypeError, OSError) as exc:
                print(f"atlas_ds: Parquet streaming fallback via PyArrow {pf.name}: {exc}", file=sys.stderr)
                tbl = _normalize_arrow_table_for_polars(pq.read_table(str(pf)))
                df_pq = _cast_categoricals_to_string(pl.from_arrow(tbl))
            if df_pq.height > 0:
                frames.append(df_pq)

    wal_dir = snap_dir / "wal"
    if wal_dir.is_dir():
        wal_files = sorted(
            wf
            for ext in ("*.arrows", "*.arrow", "*.ipc")
            for wf in wal_dir.glob(f"{table_name}{ext}")
        )
        for wf in wal_files:
            if not wf.is_file() or _is_transient_name(wf.name) or wf.stat().st_size == 0:
                continue
            is_stream = wf.suffix.lower() == ".arrows"
            if not is_stream:
                try:
                    # Tier 3: LazyFrame + silnik streaming nad segmentem Arrow IPC file (zero-copy)
                    df_wal = _cast_categoricals_to_string(pl.scan_ipc(str(wf)).collect(engine="streaming"))
                    if df_wal.height > 0:
                        frames.append(df_wal)
                    continue
                except (pl.exceptions.PolarsError, ValueError, TypeError, OSError) as exc:
                    print(f"atlas_ds: WAL streaming scan fallback {wf.name}: {exc}", file=sys.stderr)
            tbl = None
            openers = (pa_ipc.open_stream, pa_ipc.open_file) if is_stream else (pa_ipc.open_file, pa_ipc.open_stream)
            for opener in openers:
                try:
                    with opener(wf) as reader:
                        tbl = reader.read_all()
                    break
                except (pa.ArrowInvalid, OSError):
                    tbl = None
            if tbl is None:
                print(f"atlas_ds: WAL unreadable {wf.name}", file=sys.stderr)
                continue
            if tbl.num_rows > 0:
                tbl = _normalize_arrow_table_for_polars(tbl)
                df_wal = _cast_categoricals_to_string(pl.from_arrow(tbl))
                if df_wal.height > 0:
                    frames.append(df_wal)

    if not frames:
        return pl.DataFrame(schema=EMPTY_SCHEMAS[table_name])

    df = pl.concat(frames, how="diagonal_relaxed") if len(frames) > 1 else frames[0]
    df = _cast_categoricals_to_string(df)
    if {"pid", "seq_id"}.issubset(df.columns):
        df = df.unique(subset=["pid", "seq_id"], keep="last", maintain_order=True)
    elif "eid" in df.columns:
        df = df.unique(subset=["eid"], keep="last", maintain_order=True)
    return df


def _resolve_telemetry_source(metrics_path: Path) -> Path:
    path = Path(metrics_path)
    if path.is_dir():
        return path
    sibling = path.parent / "telemetry"
    if sibling.is_dir():
        return sibling
    return path


def _collect_pid_counts(tables: dict[str, pl.DataFrame]) -> tuple[dict[int, int], dict[int, int]]:
    state_counts: dict[int, int] = {}
    total_counts: dict[int, int] = {}
    for tbl_name, df in tables.items():
        if df.height == 0 or "pid" not in df.columns:
            continue
        grp = (
            df.select(pl.col("pid").cast(pl.Int64))
            .drop_nulls()
            .group_by("pid")
            .len()
        )
        for pid_val, cnt in grp.iter_rows():
            p = int(pid_val)
            c = int(cnt)
            total_counts[p] = total_counts.get(p, 0) + c
            if tbl_name == "state_ticks":
                state_counts[p] = state_counts.get(p, 0) + c
    return state_counts, total_counts


def load_telemetry_bundle(
    metrics_path: Path,
    *,
    pid: int | None = None,
    since_hours: float | None = None,
    qualifying_min_events: int = 10,
    snapshot_parent: Path | None = None,
    max_rows_per_table: int | None = None,
) -> TelemetryBundle:
    """Snapshots Arrow/Parquet telemetry atomically and loads all 7 tables in pure Polars."""
    src_dir = _resolve_telemetry_source(Path(metrics_path))
    owned_tmp = snapshot_parent is None
    parent = Path(snapshot_parent) if snapshot_parent is not None else Path(tempfile.mkdtemp(prefix="atlas_ds_snap_"))
    parent.mkdir(parents=True, exist_ok=True)
    try:
        snap_dir, snap_sha = snapshot_telemetry_dir(src_dir, parent / "telemetry")
        raw_tables = {
            tbl: _read_table_from_snapshot(snap_dir, tbl) for tbl in TELEMETRY_TABLES
        }
    finally:
        if owned_tmp:
            shutil.rmtree(parent, ignore_errors=True)

    state_counts, total_counts = _collect_pid_counts(raw_tables)
    pids = sorted(total_counts.keys())
    min_ev = int(qualifying_min_events)
    qualifying_pids = [
        p for p in pids
        if state_counts.get(p, 0) >= min_ev or total_counts.get(p, 0) >= min_ev
    ]

    filtered: dict[str, pl.DataFrame] = {}
    for tbl, df in raw_tables.items():
        cur = df
        if pid is not None and cur.height > 0 and "pid" in cur.columns:
            cur = cur.filter(pl.col("pid") == int(pid))
        filtered[tbl] = cur

    if since_hours is not None:
        max_epoch: float | None = None
        for df in filtered.values():
            if df.height == 0 or "epoch_s" not in df.columns:
                continue
            ep = df.select(
                pl.col("epoch_s")
                .cast(pl.Float64)
                .filter(pl.col("epoch_s").is_finite() & (pl.col("epoch_s") > 0.0))
                .max()
            ).item()
            if ep is not None:
                f_ep = float(ep)
                if max_epoch is None or f_ep > max_epoch:
                    max_epoch = f_ep
        if max_epoch is not None:
            cutoff = max_epoch - float(since_hours) * 3600.0
            for tbl, df in filtered.items():
                if df.height > 0 and "epoch_s" in df.columns:
                    filtered[tbl] = df.filter(pl.col("epoch_s").cast(pl.Float64) >= cutoff)

    sorted_tables: dict[str, pl.DataFrame] = {}
    row_cap = int(max_rows_per_table) if max_rows_per_table is not None and int(max_rows_per_table) > 0 else None
    for tbl, df in filtered.items():
        if df.height > 0:
            sort_cols = [c for c in ("epoch_s", "seq_id") if c in df.columns]
            cur_df = df.sort(sort_cols) if sort_cols else df
            if row_cap is not None and cur_df.height > row_cap:
                cur_df = cur_df.tail(row_cap)
            sorted_tables[tbl] = cur_df
        else:
            sorted_tables[tbl] = pl.DataFrame(schema=df.schema if df.width > 0 else EMPTY_SCHEMAS[tbl])

    table_counts = {tbl: sorted_tables[tbl].height for tbl in TELEMETRY_TABLES}
    total_rows = sum(table_counts.values())

    return TelemetryBundle(
        source_dir=src_dir,
        snapshot_dir=snap_dir,
        snapshot_sha256=snap_sha,
        state_ticks=sorted_tables["state_ticks"],
        ops_recall=sorted_tables["ops_recall"],
        ops_write=sorted_tables["ops_write"],
        ops_sleep=sorted_tables["ops_sleep"],
        ops_system2=sorted_tables["ops_system2"],
        ops_rpc=sorted_tables["ops_rpc"],
        module_events=sorted_tables["module_events"],
        pids=pids,
        qualifying_pids=qualifying_pids,
        table_counts=table_counts,
        total_rows=total_rows,
    )


def load_lakehouse(
    metrics_path: Path,
    *,
    max_rows_per_table: int | None = None,
    pid: int | None = None,
    since_hours: float | None = None,
    qualifying_min_events: int = 10,
    snapshot_parent: Path | None = None,
) -> TelemetryBundle:
    """Loads full 7-table Arrow/Parquet lakehouse snapshot into a TelemetryBundle."""
    return load_telemetry_bundle(
        metrics_path,
        pid=pid,
        since_hours=since_hours,
        qualifying_min_events=qualifying_min_events,
        snapshot_parent=snapshot_parent,
        max_rows_per_table=max_rows_per_table,
    )


_LIFECYCLE_MAP = {0: "BOOT", 1: "RUNTIME", 2: "SLEEP"}
_EVENT_MAP = {
    0: "unknown", 1: "recall", 2: "remember", 3: "sleep", 4: "cognitive_pulse",
    5: "what_if", 6: "graph_mutation", 7: "delete", 8: "subsystem_boot",
    9: "swallow", 10: "error", 11: "trajectory_ingest", 12: "commit_observation",
}
_OUTCOME_MAP = {
    0: "unknown", 1: "ok", 2: "admitted", 3: "skipped", 4: "persisted",
    5: "blocked", 6: "consolidated", 7: "invalid", 8: "error", 9: "failed", 10: "swallowed",
}
_REGIME_MAP = {0: "COLD_IDLE", 1: "CRYSTALLIZED", 2: "EXPLORING", 3: "CRITICAL_PLASTICITY"}
_QT_MAP = {0: "", 1: "prose", 2: "symbolic"}
_VOC_MAP = {0: "unknown", 1: "ROUTINE_FAST", 2: "MODERATE_SEARCH", 3: "DEEP_COUNTERFACTUAL"}
_DEC_MAP = {0: "UNKNOWN", 1: "ADMIT", 2: "ABSTAIN_UNKNOWN", 3: "CONFLICT_ESCALATE", 4: "DEFER"}

# Table -> canonical event label. The laws key on `event` strings, so the label
# comes from the table identity, not from a column the ops tables do not carry.
_TABLE_EVENT: dict[str, str] = {
    "ops_recall": "recall",
    "ops_write": "remember",
    "ops_sleep": "sleep",
    "ops_system2": "cognitive_pulse",
}

# State-tick metrics the control laws pair with ops-event rows (join_asof context).
_TICK_CONTEXT_COLS: tuple[str, ...] = (
    "query_novelty_dist",
    "free_energy_nats",
    "jepa_divergence",
    "jepa_cosine_dist",
    "u_alea_nats",
    "u_epist_nats",
    "u_contra_nats",
    "cpof_severity_prob",
    "coh_l0_l1",
    "coh_l1_l2",
    "ttt_step",
)


def _decode_code(
    df: pl.DataFrame, src: str, mapping: dict[int, str], out: str, default: str
) -> pl.DataFrame:
    """Adds `out` as the decoded string of integer code column `src` (missing column -> '')."""
    if src not in df.columns:
        return df.with_columns(pl.lit("").alias(out))
    return df.with_columns(
        pl.col(src)
        .cast(pl.Int64, strict=False)
        .replace_strict(mapping, default=default, return_dtype=pl.String)
        .alias(out)
    )


def _decorate_event_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Decodes outcome/decision codes and exposes the flat aliases the control laws read."""
    if "outcome" in df.columns:
        df = _decode_code(df, "outcome", _OUTCOME_MAP, "outcome", "unknown")
    if "decision" in df.columns:
        df = _decode_code(df, "decision", _DEC_MAP, "epistemic_decision", "UNKNOWN").drop("decision")
    if "query_novelty_dist" in df.columns and "query_novelty_cosine_dist" not in df.columns:
        df = df.with_columns(
            pl.col("query_novelty_dist").cast(pl.Float64, strict=False).alias("query_novelty_cosine_dist")
        )
    if "coh_l0_l1" in df.columns and "hierarchy_coherence_l0_l1" not in df.columns:
        df = df.with_columns(
            pl.col("coh_l0_l1").cast(pl.Float64, strict=False).alias("hierarchy_coherence_l0_l1")
        )
    for src, dst in (("span_mcts_ms", "spans_ms.mcts_plan"), ("span_onnx_q_ms", "spans_ms.onnx_q")):
        if src in df.columns and dst not in df.columns:
            df = df.with_columns(pl.col(src).cast(pl.Float64, strict=False).alias(dst))
    if "mcts_latency_us" in df.columns and "diag_mcts_latency_us" not in df.columns:
        df = df.with_columns(
            pl.col("mcts_latency_us").cast(pl.Float64, strict=False).alias("diag_mcts_latency_us")
        )
    if {"coh_l0_l1_before", "coh_l0_l1_after"} <= set(df.columns):
        df = df.with_columns(
            (
                pl.col("coh_l0_l1_after").cast(pl.Float64, strict=False)
                - pl.col("coh_l0_l1_before").cast(pl.Float64, strict=False)
            ).alias("sleep_dcoh_l0_l1")
        )
    return df


def build_event_frame(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Canonical event frame: ONE data-science body for control laws and calibration.

    Attaches `state_ticks` context preferring exact `(pid, seq_id)` matches
    (`ctx_join_mode="exact_seq"`), with deterministic backward `join_asof`
    (`tolerance="5s"`, `ctx_join_mode="asof_5s"`) by `pid` when exact `seq_id`
    alignment is absent, plus optional `ops_rpc` external feedback outcomes.
    """
    st = tables.get("state_ticks")
    st = st if st is not None else pl.DataFrame()
    parts: list[pl.DataFrame] = []

    ctx_cols = [c for c in _TICK_CONTEXT_COLS if c in st.columns] if st.height else []
    exact_ctx = (
        st.select(["pid", "seq_id", *ctx_cols])
        .with_columns([
            pl.col("pid").cast(pl.Int64, strict=False),
            pl.col("seq_id").cast(pl.Int64, strict=False),
            pl.lit(True).alias("_exact_hit"),
        ])
        .unique(subset=["pid", "seq_id"], keep="last", maintain_order=True)
        if st.height and {"pid", "seq_id"} <= set(st.columns)
        else pl.DataFrame()
    )
    asof_ctx = (
        st.select(["pid", "epoch_s", *ctx_cols])
        .with_columns([
            pl.col("pid").cast(pl.Int64, strict=False),
            pl.col("epoch_s").cast(pl.Float64, strict=False),
            pl.lit(True).alias("_asof_hit"),
        ])
        .filter(pl.col("pid").is_not_null() & pl.col("epoch_s").is_finite())
        .sort(["epoch_s", "pid"])
        if st.height and {"pid", "epoch_s"} <= set(st.columns) and ctx_cols
        else pl.DataFrame()
    )

    for name, ev in _TABLE_EVENT.items():
        df = tables.get(name)
        if df is None or not df.height:
            continue
        df = df.with_columns([pl.lit(ev).alias("event"), pl.lit("none").alias("ctx_join_mode")])
        if exact_ctx.height and {"pid", "seq_id"} <= set(df.columns):
            df = df.with_columns([
                pl.col("pid").cast(pl.Int64, strict=False),
                pl.col("seq_id").cast(pl.Int64, strict=False),
            ])
            owned = set(df.columns)
            right = exact_ctx.select([c for c in exact_ctx.columns if c not in owned or c in ("pid", "seq_id", "_exact_hit")])
            df = df.join(right, on=["pid", "seq_id"], how="left", suffix="_tick")
            for c in ctx_cols:
                tcol = f"{c}_tick"
                if tcol in df.columns:
                    if c in df.columns:
                        df = df.with_columns(pl.coalesce([pl.col(c), pl.col(tcol)]).alias(c)).drop(tcol)
                    else:
                        df = df.rename({tcol: c})
            df = df.with_columns(
                pl.when(pl.col("_exact_hit").fill_null(False))
                .then(pl.lit("exact_seq"))
                .otherwise(pl.col("ctx_join_mode"))
                .alias("ctx_join_mode")
            ).drop("_exact_hit")

        if asof_ctx.height and {"pid", "epoch_s"} <= set(df.columns):
            matched_exact = df.filter(pl.col("ctx_join_mode") == "exact_seq")
            unmatched = df.filter(pl.col("ctx_join_mode") != "exact_seq")
            if unmatched.height > 0:
                unmatched = unmatched.with_columns([
                    pl.col("pid").cast(pl.Int64, strict=False),
                    pl.col("epoch_s").cast(pl.Float64, strict=False),
                ])
                valid_u = unmatched.filter(pl.col("pid").is_not_null() & pl.col("epoch_s").is_finite()).sort(["epoch_s", "pid"])
                invalid_u = unmatched.filter(~(pl.col("pid").is_not_null() & pl.col("epoch_s").is_finite()))
                if valid_u.height > 0:
                    valid_u = valid_u.join_asof(
                        asof_ctx,
                        on="epoch_s",
                        by="pid",
                        strategy="backward",
                        tolerance=5.0,
                        suffix="_asof",
                        check_sortedness=False,
                    )
                    for c in ctx_cols:
                        acol = f"{c}_asof"
                        if acol in valid_u.columns:
                            if c in valid_u.columns:
                                valid_u = valid_u.with_columns(pl.coalesce([pl.col(c), pl.col(acol)]).alias(c)).drop(acol)
                            else:
                                valid_u = valid_u.rename({acol: c})
                    valid_u = valid_u.with_columns(
                        pl.when(pl.col("_asof_hit").fill_null(False))
                        .then(pl.lit("asof_5s"))
                        .otherwise(pl.col("ctx_join_mode"))
                        .alias("ctx_join_mode")
                    ).drop("_asof_hit")
                df = pl.concat([p for p in (matched_exact, valid_u, invalid_u) if p.height > 0], how="diagonal_relaxed")
        parts.append(_decorate_event_rows(df))

    rpc_df = tables.get("ops_rpc")
    if rpc_df is not None and rpc_df.height > 0:
        rpc_norm = rpc_df.with_columns([
            pl.lit("rpc").alias("event"),
            pl.lit("none").alias("ctx_join_mode"),
            *(
                [pl.col("method").cast(pl.String, strict=False).alias("method")]
                if "method" in rpc_df.columns
                else [pl.lit("").alias("method")]
            ),
            *(
                [pl.col("status").cast(pl.String, strict=False).alias("status")]
                if "status" in rpc_df.columns
                else [pl.lit("").alias("status")]
            ),
            *(
                [pl.col("latency_ms").cast(pl.Float64, strict=False).alias("latency_ms")]
                if "latency_ms" in rpc_df.columns
                else [pl.lit(None, dtype=pl.Float64).alias("latency_ms")]
            ),
        ])
        rpc_norm = _decorate_event_rows(rpc_norm)
        is_fb = pl.col("method").str.to_lowercase().is_in(["task_feedback", "record_action_outcome"])
        is_rpc_err = (pl.col("status").str.to_lowercase() == "error") | (pl.col("outcome") == "error")
        pos_outcome = pl.col("outcome").is_in(["ok", "admitted", "persisted", "consolidated"])
        neg_outcome = pl.col("outcome").is_in(["failed", "blocked", "invalid", "skipped", "swallowed"])
        pos_status = pl.col("status").str.to_lowercase().is_in(["ok", "success", "succeeded", "admitted"])
        neg_status = pl.col("status").str.to_lowercase().is_in(["failed", "denied"])
        rpc_norm = rpc_norm.with_columns(
            pl.when(is_fb & (~is_rpc_err) & (pos_outcome | pos_status))
            .then(pl.lit(1.0))
            .when(is_fb & (~is_rpc_err) & (neg_outcome | neg_status))
            .then(pl.lit(0.0))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("external_feedback_ok")
        )
        parts.append(rpc_norm)

    if not parts:
        return pl.DataFrame({"pid": [], "epoch_s": [], "event": [], "prev_event": [], "ctx_join_mode": []})
    frame = pl.concat(parts, how="diagonal_relaxed")
    sort_cols = [c for c in ("pid", "epoch_s", "seq_id") if c in frame.columns]
    if sort_cols:
        frame = frame.sort(sort_cols)
    if "pid" in frame.columns:
        return frame.with_columns(pl.col("event").shift(1).over("pid").fill_null("").alias("prev_event"))
    return frame.with_columns(pl.col("event").shift(1).fill_null("").alias("prev_event"))



def load_joined_telemetry_dicts(tel_dir: Path | str) -> list[dict[str, Any]]:
    """Pure-Polars left-join of Arrow/Parquet lakehouse tables into canonical event dicts (zero pandas)."""
    bundle = load_telemetry_bundle(Path(tel_dir), qualifying_min_events=0)
    df = bundle.state_ticks
    if df.height == 0:
        return []

    joins: tuple[tuple[pl.DataFrame, tuple[str, ...], str], ...] = (
        (bundle.ops_recall, ("epoch_s",), "_rec"),
        (bundle.ops_system2, ("epoch_s",), "_sys2"),
        (bundle.ops_write, ("epoch_s", "event_kind"), "_wr"),
        (bundle.ops_sleep, ("epoch_s",), "_slp"),
    )
    for other, drop_cols, suffix in joins:
        if other.height == 0:
            continue
        sel = [c for c in other.columns if c not in drop_cols]
        df = df.join(other.select(sel), on=["pid", "seq_id"], how="left", suffix=suffix)

    out: list[dict[str, Any]] = []
    for raw in df.to_dicts():
        rec: dict[str, Any] = {}
        for k, v in raw.items():
            if v is None:
                continue
            if isinstance(v, float) and not math.isfinite(v):
                continue
            rec[k] = v

        rec["lifecycle_phase"] = _LIFECYCLE_MAP.get(int(rec.get("lifecycle_phase", 1)), "RUNTIME")
        rec["event"] = _EVENT_MAP.get(int(rec.get("event_kind", 0)), "unknown")
        rec["epistemic_regime"] = _REGIME_MAP.get(int(rec.get("regime_id", 0)), "COLD_IDLE")

        # Coalesce joined operation table columns (*_rec, *_sys2, *_wr, *_slp) onto canonical base names.
        for sfx in ("_rec", "_sys2", "_wr", "_slp"):
            for k in list(rec.keys()):
                if not k.endswith(sfx) or k.startswith("outcome"):
                    continue
                base = k[: -len(sfx)]
                cur = rec.get(base)
                if cur is None or cur in (0, 0.0, "", False):
                    rec[base] = rec[k]

        out_code = rec.get("outcome")
        if out_code is None:
            for extra in ("outcome_rec", "outcome_sys2", "outcome_wr", "outcome_slp"):
                if extra in rec:
                    out_code = rec[extra]
                    break
        rec["outcome"] = _OUTCOME_MAP.get(int(out_code), "ok") if out_code is not None else "ok"

        for src_col, dst_col, mapping in (
            ("query_type", "query_type", _QT_MAP),
            ("voc_regime", "voc_regime", _VOC_MAP),
            ("decision", "decision", _DEC_MAP),
        ):
            if src_col in rec and isinstance(rec[src_col], int):
                rec[dst_col] = mapping.get(int(rec[src_col]), str(rec[src_col]))

        spans_ms: dict[str, float] = {}
        for col, sp_key in (
            ("span_onnx_q_ms", "onnx_q"),
            ("span_gather_ms", "gather_candidates"),
            ("span_bm25_ms", "bm25"),
            ("span_fuse_ms", "fuse"),
            ("span_gate_ms", "gate"),
            ("span_mcts_ms", "mcts_plan"),
            ("span_knapsack_ms", "knapsack"),
        ):
            if col in rec and float(rec[col]) > 0.0:
                spans_ms[sp_key] = float(rec[col])
        if spans_ms:
            rec["spans_ms"] = spans_ms
        if "epoch_s" in rec and "ts" not in rec:
            rec["ts"] = float(rec["epoch_s"])

        for canon_col, alias_col in (
            ("free_energy_nats", "free_energy_F"),
            ("jepa_cosine_dist", "jepa_energy"),
            ("jepa_cosine_dist", "jepa_energy_cosine_dist"),
            ("cpof_severity_prob", "cpof_severity"),
            ("cpof_count", "cpof_cycle_count"),
            ("query_novelty_dist", "query_novelty_cosine_dist"),
            ("coh_l0_l1", "hierarchy_coherence_l0_l1"),
            ("coh_l1_l2", "hierarchy_coherence_l1_l2"),
            ("tau0_chord", "tau0_barycentric_chord_norm"),
            ("tau1_chord", "tau1_barycentric_chord_norm"),
            ("tau2_chord", "tau2_barycentric_chord_norm"),
            ("tau0_norm", "tau0_sphere_norm"),
            ("tau1_norm", "tau1_sphere_norm"),
            ("tau2_norm", "tau2_sphere_norm"),
        ):
            if canon_col in rec and alias_col not in rec:
                rec[alias_col] = rec[canon_col]

        out.append(rec)
    return out
