"""Ring 4 (telemetry): Unified Zero-Copy SoA Arrow Ring, Arrow IPC WAL & Zstd Parquet Sink."""
from __future__ import annotations

import contextlib
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

if not os.environ.get("ATLAS_UNLIMITED_ARROW_THREADS"):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

from atlas_memory.spec.events import (
    DECISION_IDS,
    EVENT_KIND_IDS,
    LEVEL_CODES,
    LEVEL_FALLBACK_CODE,
    LEVEL_NAMES,
    LIFECYCLE_PHASE_IDS,
    MODULE_EVENTS_SPEC,
    OPS_RECALL_SPEC,
    OPS_RPC_SPEC,
    OPS_SLEEP_SPEC,
    OPS_SYSTEM2_SPEC,
    OPS_WRITE_SPEC,
    OUTCOME_IDS,
    OUTCOME_NAMES,
    QUERY_TYPE_IDS,
    REGIME_IDS,
    RPC_STATUS_CODES,
    RPC_STATUS_FALLBACK_CODE,
    RPC_STATUS_NAMES,
    SOURCE_IDS,
    STATE_TICK_SPEC,
    TABLE_SPECS,
    VOC_REGIME_IDS,
    ColumnSpec,
    DiagnosticEvent,
    EventStruct,
    LifecycleEvent,
    ModuleEvent,
    RecallEvent,
    RecallSpans,
    RpcEvent,
    SleepEvent,
    SleepSpans,
    StateTickEvent,
    System2Event,
    WriteEvent,
    WriteSpans,
    make_eid,
)
from atlas_memory.spec.protocols import emit_log_event

NP_DTYPES: dict[str, Any] = {
    "i64": np.int64,
    "i32": np.int32,
    "u64": np.uint64,
    "u32": np.uint32,
    "u16": np.uint16,
    "u8": np.uint8,
    "f64": np.float64,
    "f32": np.float32,
    "bool": np.bool_,
}

PA_TYPES: dict[str, pa.DataType] = {
    "i64": pa.int64(),
    "i32": pa.int32(),
    "u64": pa.uint64(),
    "u32": pa.uint32(),
    "u16": pa.uint16(),
    "u8": pa.uint8(),
    "f64": pa.float64(),
    "f32": pa.float32(),
    "bool": pa.bool_(),
    "dict_str": pa.dictionary(pa.int32(), pa.string()),
    "str": pa.string(),
    "utf8": pa.string(),
}

# T2 (Native Columnar Vectorization): static registry of the enum u8/u16 columns
# exported as Arrow dictionaries (strings visible to polars/duckdb/lakehouse).
# table -> column -> "static" (closed code table) | "registry" (dynamic per ring).
ENUM_COLUMN_KINDS: dict[str, dict[str, str]] = {
    "module_events": {"level": "static", "subsystem": "registry", "tag": "registry", "event_kind": "registry"},
    "ops_rpc": {"status": "static", "subsystem": "registry", "method": "registry"},
}
STATIC_ENUM_NAMES: dict[str, tuple[str, ...]] = {"level": LEVEL_NAMES, "status": RPC_STATUS_NAMES}
STATIC_ENUM_CODES: dict[str, dict[str, int]] = {"level": LEVEL_CODES, "status": RPC_STATUS_CODES}
STATIC_ENUM_FALLBACKS: dict[str, int] = {"level": LEVEL_FALLBACK_CODE, "status": RPC_STATUS_FALLBACK_CODE}
# Deterministic pre-seeded dynamic registries (code 0 == "" sentinel).
ENUM_REGISTRY_SEEDS: dict[str, dict[str, tuple[str, ...]]] = {
    "ops_rpc": {"subsystem": ("", "runtime.rpc")},
}
ENUM_INDEX_TYPES: dict[str, pa.DataType] = {"u8": pa.uint8(), "u16": pa.uint16()}

# T3 (Tier 1 Multi-Tier Data Bus): active segments are published into the shm
# bus /dev/shm/atlas_bus_<uid>/ as Arrow IPC streams (EOS-terminated), one
# per (table, pid). External readers mmap them read-only via pa.memory_map.
# The WAL dir stays the durability anchor: publication is best-effort and a
# /dev/shm failure never blocks or loses a flush (fallback contract).
SHM_BUS_ROOT: Path = Path("/dev/shm")
SHM_BUS_MIN_FREE_BYTES: int = 8 * 1024 * 1024


def shm_bus_dir() -> Path | None:
    """Active Tier-1 bus dir ``/dev/shm/atlas_bus_<uid>`` when writable & spacious."""
    try:
        uid = os.getuid()
    except AttributeError:  # pragma: no cover - non-POSIX
        return None
    bus_dir = SHM_BUS_ROOT / f"atlas_bus_{uid}"
    try:
        st = os.statvfs(SHM_BUS_ROOT)
        if st.f_bavail * st.f_frsize < SHM_BUS_MIN_FREE_BYTES:
            return None
        bus_dir.mkdir(parents=True, exist_ok=True)
        try:
            bus_dir.chmod(0o700)
        except OSError as chmod_exc:  # foreign-owned bus dir: keep using it while writable
            emit_log_event(
                "telemetry.arrow_ring",
                "WARNING",
                "shm bus: chmod 0700 on %s skipped: %s",
                bus_dir,
                chmod_exc,
            )
        if not os.access(bus_dir, os.R_OK | os.W_OK | os.X_OK):
            return None
    except OSError:
        return None
    return bus_dir


def _shm_segment_name(table_name: str) -> str:
    """Segment file name: ``<table>_pid<pid>.arrows`` (one active segment per pid)."""
    return f"{table_name}_pid{os.getpid()}.arrows"


def build_arrow_schema(spec: tuple[ColumnSpec, ...], table_name: str | None = None) -> pa.Schema:
    enum_cols = ENUM_COLUMN_KINDS.get(table_name, {}) if table_name else {}
    fields: list[pa.Field] = []
    for name, kind, _default in spec:
        ftype = PA_TYPES[kind]
        if enum_cols and name in enum_cols and kind in ("u8", "u16"):
            ftype = pa.dictionary(ENUM_INDEX_TYPES[kind], pa.string())
        fields.append(pa.field(name, ftype, nullable=False))
    return pa.schema(fields)


def _canonical_outcome(outcome: Any, fallback: str = "ok") -> tuple[int, str]:
    raw = str(outcome or "").strip().lower()
    if raw in OUTCOME_IDS:
        oc_id = OUTCOME_IDS[raw]
        return oc_id, OUTCOME_NAMES[oc_id]
    fb_id = OUTCOME_IDS.get(fallback, 1)
    return fb_id, OUTCOME_NAMES.get(fb_id, "ok")


TABLE_SCHEMAS: dict[str, pa.Schema] = {
    tbl: build_arrow_schema(spec, tbl) for tbl, spec in TABLE_SPECS.items()
}


def _cid_hash64(cid: Any) -> int:
    s = str(cid or "root")
    acc = 0xCBF29CE484222325
    for b in s.encode("utf-8", errors="ignore"):
        acc = ((acc ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return acc


def _safe_num(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        fv = float(val)
        return fv if np.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _align_table_to_schema(tbl: pa.Table, tbl_name: str, schema: pa.Schema) -> pa.Table:
    """Aligns historical WAL/Parquet batches to current non-nullable schema with spec defaults."""
    if tbl.schema.equals(schema):
        return tbl
    defaults = {name: default for name, _kind, default in TABLE_SPECS[tbl_name]}
    cols: list[Any] = []
    n_rows = int(tbl.num_rows)
    col_names = set(tbl.column_names)
    for field in schema:
        if field.name in col_names:
            col = tbl.column(field.name)
            if col.null_count > 0:
                # V365: historical WAL/Parquet files may carry nulls in columns the
                # current schema declares non-nullable - fill from the spec default
                # before any cast so `from_arrays(schema=...)` never raises ArrowInvalid.
                dval = defaults[field.name]
                if pa.types.is_dictionary(field.type):
                    as_str = pc.cast(col, pa.string()) if col.type != pa.string() else col
                    col = pc.fill_null(as_str, "" if not isinstance(dval, str) else dval)
                    dictionary = field.type.value_dictionary
                    names = [dictionary[i].as_py() for i in range(len(dictionary))]
                    if isinstance(dval, str) and dval not in names:
                        dictionary = pa.array(names + [dval], type=pa.string())
                    name_to_idx = {n: i for i, n in enumerate(names)}
                    default_idx = name_to_idx.get(dval, 0) if isinstance(dval, str) else 0
                    codes = [name_to_idx.get(col[i].as_py(), default_idx) for i in range(len(col))]
                    idx = pa.array(codes, type=field.type.index_type)
                    col = pa.DictionaryArray.from_arrays(idx, dictionary)
                else:
                    col = pc.fill_null(col.cast(field.type), pa.scalar(dval, type=field.type))
            elif col.type != field.type:
                col = col.cast(field.type)
            cols.append(col)
        else:
            dval = defaults[field.name]
            if pa.types.is_dictionary(field.type):
                # Enum dictionary columns are filled from codes, not raw values.
                code = dval if isinstance(dval, int) else 0
                names = list(STATIC_ENUM_NAMES.get(field.name, ("",)))
                while len(names) <= code:
                    names.append("")
                idx = pa.array([code] * n_rows, type=field.type.index_type)
                cols.append(pa.DictionaryArray.from_arrays(idx, pa.array(names, type=pa.string())))
            else:
                cols.append(pa.array([dval] * n_rows, type=field.type))
    return pa.Table.from_arrays(cols, schema=schema)


_LAKEHOUSE_IO_LOCK = threading.Lock()
_UNREADABLE_LAKEHOUSE_FILES: int = 0


def get_unreadable_lakehouse_files_count() -> int:
    """Returns count of unreadable Parquet/WAL lakehouse files skipped during reads."""
    with _LAKEHOUSE_IO_LOCK:
        return _UNREADABLE_LAKEHOUSE_FILES


def reset_lakehouse_error_counters() -> None:
    """Resets global lakehouse unreadable-file counter (for isolated tests)."""
    global _UNREADABLE_LAKEHOUSE_FILES
    with _LAKEHOUSE_IO_LOCK:
        _UNREADABLE_LAKEHOUSE_FILES = 0


class _SoAColumnRing:
    """Pre-allocated Struct-of-Arrays circular ring buffer producing zero-copy Arrow RecordBatches."""

    def __init__(
        self,
        spec: tuple[ColumnSpec, ...],
        schema: pa.Schema,
        capacity: int,
        table_name: str = "",
    ) -> None:
        self.spec = spec
        self.schema = schema
        self.capacity = max(64, int(capacity))
        self.total_written: int = 0
        self.wal_cursor: int = 0
        self.dropped_overflow_events: int = 0
        self.cols: dict[str, np.ndarray | list[str]] = {}
        # T2: enum u8/u16 columns -> deterministic code arrays + decode dictionaries.
        self._enum_kinds: dict[str, str] = dict(ENUM_COLUMN_KINDS.get(table_name, {}))
        self._registries: dict[str, dict[str, int]] = {}
        self._registry_names: dict[str, list[str]] = {}
        for col_name, enum_kind in self._enum_kinds.items():
            if enum_kind == "registry":
                seeds = list(ENUM_REGISTRY_SEEDS.get(table_name, {}).get(col_name, ("",)))
                reg = {name: code for code, name in enumerate(seeds)}
                self._registries[col_name] = reg
                self._registry_names[col_name] = seeds
        encoders: list[Any] = []
        slots: list[tuple[Any, bool, Any]] = []
        for name, kind, default in spec:
            enum_kind = self._enum_kinds.get(name)
            if kind in NP_DTYPES:
                buf = np.full(self.capacity, default, dtype=NP_DTYPES[kind])
                self.cols[name] = buf
                encoders.append(self._make_encoder(name, enum_kind))
                slots.append((buf, True, encoders[-1]))
            else:
                sbuf = [str(default)] * self.capacity
                self.cols[name] = sbuf
                encoders.append(None)
                slots.append((sbuf, False, None))
        self._col_slots: tuple[tuple[Any, bool, Any], ...] = tuple(slots)

    def _make_encoder(self, name: str, enum_kind: str | None) -> Any:
        if enum_kind is None:
            return None
        if enum_kind == "static":
            codes = STATIC_ENUM_CODES[name]
            fallback = STATIC_ENUM_FALLBACKS[name]

            def _enc_static(val: Any) -> int:
                try:
                    return codes[str(val).strip().lower()]
                except (KeyError, TypeError, ValueError):
                    return fallback

            return _enc_static
        reg = self._registries[name]
        names = self._registry_names[name]

        def _enc_registry(val: Any) -> int:
            s = str(val)
            code = reg.get(s)
            if code is None:
                code = len(reg)
                if code > 65535:
                    return 0
                reg[s] = code
                names.append(s)
            return code

        return _enc_registry

    def append(self, values: tuple[Any, ...]) -> None:
        if (self.total_written - self.wal_cursor) >= self.capacity:
            self.dropped_overflow_events += 1
            self.wal_cursor = self.total_written - self.capacity + 1
        pos = self.total_written % self.capacity
        for (col, is_np, enc), val in zip(self._col_slots, values, strict=True):
            if enc is not None:
                col[pos] = enc(val)
            elif is_np:
                col[pos] = val
            else:
                col[pos] = str(val)
        self.total_written += 1

    def enum_dictionaries(self) -> dict[str, list[str]]:
        """Decode tables for enum columns: index == stored u8/u16 code."""
        out: dict[str, list[str]] = {}
        for name, enum_kind in self._enum_kinds.items():
            if enum_kind == "registry":
                reg = self._registries[name]
                names = [""] * len(reg)
                for s, code in reg.items():
                    names[code] = s
                out[name] = names
            else:
                out[name] = list(STATIC_ENUM_NAMES[name])
        return out

    def clear(self) -> None:
        self.total_written = 0
        self.wal_cursor = 0
        self.dropped_overflow_events = 0

    def stats(self) -> dict[str, int]:
        return {
            "capacity": self.capacity,
            "total_written": self.total_written,
            "wal_cursor": self.wal_cursor,
            "unflushed": max(0, self.total_written - self.wal_cursor),
            "dropped_overflow_events": self.dropped_overflow_events,
        }

    def slice_window(self, last_n: int | None = None, *, since_total: int | None = None) -> pa.RecordBatch:
        avail = min(self.total_written, self.capacity)
        if since_total is not None:
            want = max(0, min(avail, self.total_written - int(since_total)))
        elif last_n is not None:
            want = max(0, min(avail, int(last_n)))
        else:
            want = avail
        if want == 0:
            return pa.RecordBatch.from_arrays(
                [pa.array([], type=f.type) for f in self.schema], schema=self.schema
            )
        start_abs = self.total_written - want
        head = start_abs % self.capacity
        tail = self.total_written % self.capacity
        contiguous = self.total_written <= self.capacity or head < tail
        arrays: list[pa.Array] = []
        for name, kind, _default in self.spec:
            col = self.cols[name]
            pa_t = PA_TYPES[kind]
            if kind in NP_DTYPES:
                arr = col  # type: ignore[assignment]
                if contiguous:
                    sliced = arr[head : head + want]
                else:
                    sliced = np.concatenate((arr[head:], arr[:tail]))
                if name in self._enum_kinds:
                    names = STATIC_ENUM_NAMES.get(name) or self._registry_names.get(name) or [""]
                    arrays.append(
                        pa.DictionaryArray.from_arrays(
                            pa.array(sliced, type=ENUM_INDEX_TYPES[kind]),
                            pa.array(list(names), type=pa.string()),
                        )
                    )
                else:
                    arrays.append(pa.array(sliced, type=pa_t))
            else:
                str_col = col  # type: ignore[assignment]
                if contiguous:
                    items = str_col[head : head + want]
                else:
                    items = str_col[head:] + str_col[:tail]
                raw_pa = pa.array(items, type=pa.string())
                arrays.append(raw_pa.dictionary_encode() if kind == "dict_str" else raw_pa)
        return pa.RecordBatch.from_arrays(arrays, schema=self.schema)


class UnifiedArrowRing:
    """Thread-safe 7-table SoA telemetry ring with Arrow C export, IPC WAL, and Zstd Parquet."""

    def __init__(self, capacity: int = 8192) -> None:
        self._capacity = max(64, int(capacity))
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._seq_id: int = 0
        self._corrupt_wal_segments_replaced: int = 0
        # T3 (Tier 1): shm bus publication state — best-effort, WAL stays the fallback.
        self._shm_segments: dict[str, Path] = {}
        self._shm_published: int = 0
        self._shm_publish_failures: int = 0
        self._shm_bus_disabled: bool = False
        self._tables: dict[str, _SoAColumnRing] = {
            name: _SoAColumnRing(spec, TABLE_SCHEMAS[name], self._capacity, table_name=name)
            for name, spec in TABLE_SPECS.items()
        }

    def enum_dictionaries(self) -> dict[str, dict[str, list[str]]]:
        """Per-table decode dictionaries for enum u8/u16 columns (index == code)."""
        with self._lock:
            return {name: buf.enum_dictionaries() for name, buf in self._tables.items()}

    def reset(self) -> None:
        with self._lock:
            self._seq_id = 0
            self._corrupt_wal_segments_replaced = 0
            self._shm_published = 0
            self._shm_publish_failures = 0
            self._shm_bus_disabled = False
            for buf in self._tables.values():
                buf.clear()

    @property
    def dropped_overflow_events(self) -> int:
        with self._lock:
            return max((buf.dropped_overflow_events for buf in self._tables.values()), default=0)

    @property
    def corrupt_wal_segments_replaced(self) -> int:
        with self._lock:
            return self._corrupt_wal_segments_replaced

    def stats(self) -> dict[str, Any]:
        with self._lock:
            st = self._tables["state_ticks"]
            dropped = max((buf.dropped_overflow_events for buf in self._tables.values()), default=0)
            return {
                "capacity": self._capacity,
                "total_written": st.total_written,
                "live_rows": int(sum(min(b.total_written, b.capacity) for b in self._tables.values())),
                "wal_cursor": st.wal_cursor,
                "dropped_overflow_events": dropped,
                "corrupt_wal_segments_replaced": self._corrupt_wal_segments_replaced,
                "unreadable_lakehouse_files": get_unreadable_lakehouse_files_count(),
                "shm_segments_published": len(self._shm_segments),
                "shm_published": self._shm_published,
                "shm_publish_failures": self._shm_publish_failures,
                "shm_bus_disabled": self._shm_bus_disabled,
                "tables": {k: v.stats() for k, v in self._tables.items()},
            }

    @staticmethod
    def _state_tick_tuple(
        eff_seq: int,
        eff_pid: int,
        eff_eid: str,
        eff_cid: str,
        eff_mono: int,
        eff_epoch: float,
        lp_id: int,
        ev_id: int,
        st: StateTickEvent | None,
    ) -> tuple[Any, ...]:
        if st is None:
            return (
                eff_seq, eff_pid, _cid_hash64(eff_cid), eff_eid, eff_cid, eff_mono, eff_epoch,
                lp_id, ev_id, 0,
                0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
            )
        reg_id = REGIME_IDS.get(st.regime, 0)
        return (
            eff_seq,
            eff_pid,
            _cid_hash64(eff_cid),
            eff_eid,
            eff_cid,
            eff_mono,
            eff_epoch,
            LIFECYCLE_PHASE_IDS.get(st.lifecycle_phase, lp_id),
            EVENT_KIND_IDS.get(st.event_kind, ev_id),
            reg_id,
            st.ttt_step,
            st.ttt_step_energy,
            st.ttt_lifetime_energy,
            st.jepa_cosine_dist,
            st.jepa_divergence,
            st.query_novelty_dist,
            st.f_hier_nats,
            st.vicreg_loss,
            st.hopfield_energy,
            st.effective_rank,
            st.free_energy_nats,
            st.cpof_count,
            st.cpof_severity_prob,
            st.stiefel_ortho_err,
            st.stiefel_evr_gain,
            st.coh_l0_l1,
            st.coh_l1_l2,
            st.tau0_delta,
            st.tau1_delta,
            st.tau2_delta,
            st.tau0_chord,
            st.tau1_chord,
            st.tau2_chord,
            st.u_alea_nats,
            st.u_epist_nats,
            st.u_contra_nats,
        )

    def record_typed_event(
        self,
        event: EventStruct,
        *,
        seq_id: int | None = None,
        state_tick: StateTickEvent | None = None,
    ) -> int:
        """Records a Ring 0 typed `*Event` directly into SoA ColumnBuffers with zero dict lookups."""
        eff_eid = event.eid or make_eid()
        eff_cid = event.cid or "00000000"
        eff_pid = event.pid if event.pid else os.getpid()
        eff_mono = event.mono_ns if event.mono_ns else time.monotonic_ns()
        eff_epoch = event.epoch_s if event.epoch_s else time.time()

        with self._lock:
            if seq_id is not None:
                eff_seq = int(seq_id)
                if eff_seq > self._seq_id:
                    self._seq_id = eff_seq
            else:
                self._seq_id += 1
                eff_seq = self._seq_id

            if isinstance(event, StateTickEvent):
                lp_id = LIFECYCLE_PHASE_IDS.get(event.lifecycle_phase, 1)
                ev_id = EVENT_KIND_IDS.get(event.event_kind, 4)
                self._tables["state_ticks"].append(
                    self._state_tick_tuple(
                        eff_seq, eff_pid, eff_eid, eff_cid, eff_mono, eff_epoch, lp_id, ev_id, event
                    )
                )
            elif isinstance(event, WriteEvent):
                ev_id = EVENT_KIND_IDS.get(event.event_kind, 2)
                oc_id = OUTCOME_IDS.get(event.outcome, 0)
                src_id = SOURCE_IDS.get(event.source, 0)
                sp: WriteSpans = event.spans
                self._tables["state_ticks"].append(
                    self._state_tick_tuple(
                        eff_seq, eff_pid, eff_eid, eff_cid, eff_mono, eff_epoch, 1, ev_id, state_tick
                    )
                )
                if str(event.event_kind or "").strip().lower() != "graph_mutation":
                    self._tables["ops_write"].append((
                        eff_seq,
                        eff_pid,
                        eff_eid,
                        eff_cid,
                        eff_epoch,
                        event.session_id or "hermes_default",
                        ev_id,
                        oc_id,
                        src_id,
                        event.latency_ms,
                        sp.span_nlp_ms,
                        sp.span_arbitrate_ms,
                        sp.span_onnx_enc_ms,
                        sp.span_kv_wal_ms,
                        sp.span_usearch_ms,
                        sp.span_ladybug_ms,
                        sp.span_cpof_ms,
                        event.conf,
                        event.edges_added,
                        event.unpromoted_tokens,
                        event.vector_indexed,
                        event.kv_persisted,
                        bool(event.audit_verified and event.audit_hash),
                        event.smt_unsat_triggered,
                        min(65535, max(0, event.smt_unsat_core_len)),
                        event.graph_mutation_latency_ms,
                        event.oed_entropy_reduction,
                        min(65535, max(0, event.oed_frontier_closed)),
                    ))
            elif isinstance(event, RecallEvent):
                oc_id = OUTCOME_IDS.get(event.outcome, 0)
                dec_id = DECISION_IDS.get(event.decision, 0)
                voc_id = VOC_REGIME_IDS.get(event.voc_regime, 0)
                qt_id = QUERY_TYPE_IDS.get(event.query_type, 0)
                rsp: RecallSpans = event.spans
                self._tables["state_ticks"].append(
                    self._state_tick_tuple(
                        eff_seq, eff_pid, eff_eid, eff_cid, eff_mono, eff_epoch, 1, 1, state_tick
                    )
                )
                self._tables["ops_recall"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    event.session_id or "hermes_default",
                    oc_id,
                    dec_id,
                    event.latency_ms,
                    rsp.span_onnx_q_ms,
                    rsp.span_gather_ms,
                    rsp.span_bm25_ms,
                    rsp.span_fuse_ms,
                    rsp.span_gate_ms,
                    rsp.span_mcts_ms,
                    rsp.span_knapsack_ms,
                    event.ch_kv,
                    event.ch_vec,
                    event.ch_graph,
                    event.ch_hot,
                    event.gate_threshold,
                    event.gate_top_score,
                    event.tokens_used,
                    event.token_budget,
                    event.tokens_pruned,
                    event.winners_cnt,
                    event.onnx_q_cache_hit,
                    event.shannon_entropy_bits,
                    event.snr_ratio,
                    event.lemma_coverage,
                    event.coherence_score,
                    event.mcts_simulations,
                    event.mcts_max_depth,
                    event.mcts_latency_us,
                    event.expected_free_energy_G,
                    event.hazard_cost,
                    voc_id,
                    qt_id,
                    event.gate_reason[:64],
                    event.attrib_dense,
                    event.attrib_bm25,
                    event.attrib_ppr,
                    event.attrib_jepa,
                    event.attrib_ttt,
                    event.attrib_cpof_penalty,
                    event.attrib_synergy,
                    event.what_if_latency_ms,
                    event.do_calculus_confounding_shift,
                    event.do_calculus_ate,
                    event.counterfactual_s3_shift,
                ))
            elif isinstance(event, System2Event):
                oc_id = OUTCOME_IDS.get(event.outcome, 0)
                dec_id = DECISION_IDS.get(event.decision, 0)
                self._tables["state_ticks"].append(
                    self._state_tick_tuple(
                        eff_seq, eff_pid, eff_eid, eff_cid, eff_mono, eff_epoch, 1, 5, state_tick
                    )
                )
                self._tables["ops_system2"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    event.session_id or "hermes_default",
                    oc_id,
                    dec_id,
                    event.latency_ms,
                    event.mcts_simulations,
                    event.mcts_max_depth,
                    event.mcts_latency_us,
                    event.expected_free_energy_G,
                    event.hazard_cost,
                    event.what_if_latency_ms,
                    event.do_calculus_confounding_shift,
                    event.do_calculus_ate,
                    event.counterfactual_s3_shift,
                ))
            elif isinstance(event, SleepEvent):
                ssp: SleepSpans = event.spans
                self._tables["state_ticks"].append(
                    self._state_tick_tuple(
                        eff_seq, eff_pid, eff_eid, eff_cid, eff_mono, eff_epoch, 2, 3, state_tick
                    )
                )
                self._tables["ops_sleep"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    (event.trigger_source or "sleep_cycle")[:48],
                    event.latency_ms,
                    ssp.span_introspection_ms,
                    ssp.span_nrem_ms,
                    ssp.span_rem1_ms,
                    ssp.span_rem2_ms,
                    ssp.span_orphan_gc_ms,
                    ssp.span_wal_ms,
                    event.replay_episodes_n,
                    event.replay_mean_G,
                    event.replay_mean_mcts_us,
                    event.notears_edges,
                    event.notears_confounders,
                    event.notears_h,
                    (event.notears_status or "unknown")[:32],
                    event.mala_iterations,
                    event.mala_converged,
                    event.mala_acceptance_rate,
                    event.coh_l0_l1_before,
                    event.coh_l0_l1_after,
                    event.coh_l1_l2_before,
                    event.coh_l1_l2_after,
                    max(0, _safe_int(event.lie_jepa_pairs, 0)),
                    _safe_num(event.lie_jepa_mean_cos, 0.0),
                    _safe_num(event.lie_jepa_delta_cos, 0.0),
                    _safe_num(event.bary_coh_l0_l1_before, 0.0),
                    _safe_num(event.bary_coh_l0_l1_after, 0.0),
                    _safe_num(event.bary_coh_l1_l2_before, 0.0),
                    _safe_num(event.bary_coh_l1_l2_after, 0.0),
                    event.gw_topology_drift,
                    event.sops_total_active,
                    event.sops_newly_baked,
                    min(255, max(0, event.gmm_k_selected)),
                    event.gmm_thresh_low,
                    event.gmm_thresh_high,
                    min(65535, max(0, event.latent_confounders_cnt)),
                    max(0, event.records_analyzed),
                    max(0, event.records_consolidated),
                    max(0, event.records_pruned),
                    max(0, event.mdl_schemas_baked),
                    event.mala_temp_scale,
                    event.mcd_outlier_frac,
                    min(65535, max(0, event.replay_top_k)),
                    event.mdl_bits_saved,
                    max(0, event.mdl_episodes_compressed),
                ))
            elif isinstance(event, LifecycleEvent):
                self._tables["state_ticks"].append(
                    self._state_tick_tuple(
                        eff_seq, eff_pid, eff_eid, eff_cid, eff_mono, eff_epoch, 0, 8, state_tick
                    )
                )
                sub_str = str(event.subsystem or "runtime.boot_dag")
                tag = (
                    "BOOT:HEALTH"
                    if event.component == "system_health"
                    else ("BOOT:DAG" if sub_str == "runtime.boot_dag" else "COG:LIFECYCLE")
                )
                oc_id, _ = _canonical_outcome(event.outcome, "ok")
                detail_parts: list[str] = []
                if event.component:
                    detail_parts.append(f"component={event.component}")
                if event.tier:
                    detail_parts.append(f"tier={event.tier}")
                if event.status:
                    detail_parts.append(f"status={event.status}")
                if event.detail:
                    detail_parts.append(str(event.detail))
                if event.error:
                    detail_parts.append(f"error={event.error}")
                self._tables["module_events"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_mono,
                    eff_epoch,
                    event.session_id or "boot",
                    sub_str[:64],
                    str(event.level or "info").lower()[:16],
                    tag,
                    "subsystem_boot",
                    oc_id,
                    _safe_num(event.duration_ms, 0.0),
                    " ".join(detail_parts)[:512],
                ))
            elif isinstance(event, RpcEvent):
                oc_id = OUTCOME_IDS.get(
                    str(event.outcome or "").strip().lower(),
                    OUTCOME_IDS.get(str(event.status or "").strip().lower(), 1),
                )
                self._tables["ops_rpc"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_mono,
                    eff_epoch,
                    event.session_id or "hermes_default",
                    str(event.subsystem or "runtime.rpc")[:64],
                    str(event.method or "")[:64],
                    str(event.status or "ok")[:32],
                    oc_id,
                    _safe_num(event.latency_ms, 0.0),
                    str(event.sig or "")[:256],
                ))
            elif isinstance(event, ModuleEvent):
                oc_id, _ = _canonical_outcome(event.outcome, "ok")
                self._tables["module_events"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_mono,
                    eff_epoch,
                    event.session_id or "hermes_default",
                    str(event.subsystem or "cognition")[:64],
                    str(event.level or "info").lower()[:16],
                    str(event.tag or "COG:EVENT")[:48],
                    str(event.event_kind or "module_event")[:64],
                    oc_id,
                    0.0,
                    str(event.detail or "")[:512],
                ))
            elif isinstance(event, DiagnosticEvent):
                oc_id, _ = _canonical_outcome(event.outcome, "ok")
                code_tok = str(event.code or "unknown").strip() or "unknown"
                self._tables["module_events"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_mono,
                    eff_epoch,
                    event.session_id or "hermes_default",
                    str(event.subsystem or "math")[:64],
                    str(event.severity or "warning").lower()[:16],
                    "COG:DIAG",
                    f"diag_{code_tok}"[:64],
                    oc_id,
                    0.0,
                    str(event.detail or "")[:512],
                ))
            return eff_seq

    def record_event(
        self,
        *,
        pid: int | None = None,
        seq_id: int | None = None,
        eid: str | None = None,
        cid: Any = "00000000",
        mono_ns: int | None = None,
        epoch_s: float | None = None,
        lifecycle_phase: str = "RUNTIME",
        event: str = "unknown",
        outcome: str = "ok",
        session_id: str = "hermes_default",
        latency_ms: float | None = None,
        spans_ms: dict[str, float] | None = None,
        state: dict[str, Any] | None = None,
        fields: dict[str, Any] | None = None,
    ) -> int:
        st = state or {}
        fl = fields or {}
        sp = spans_ms or fl.get("spans_ms") or {}
        eff_pid = int(pid if pid is not None else os.getpid())
        eff_eid = str(eid or fl.get("eid") or make_eid())
        eff_cid = str(cid if cid is not None else "00000000") or "00000000"
        eff_mono = int(mono_ns if mono_ns is not None else time.monotonic_ns())
        eff_epoch = float(epoch_s if epoch_s is not None else time.time())
        lp_norm = str(lifecycle_phase or "RUNTIME").strip().upper()
        lp_id = LIFECYCLE_PHASE_IDS.get(lp_norm, 1)
        ev_norm = str(event or "unknown").strip().lower()
        ev_id = EVENT_KIND_IDS.get(ev_norm, 0)
        oc_norm = str(outcome or "ok").strip().lower()
        oc_id = OUTCOME_IDS.get(oc_norm, 0)

        prov = str(st.get("telemetry_provenance") or "uninitialized").strip().lower()
        raw_reg = str(st.get("epistemic_regime") or "").strip().upper()
        if raw_reg.startswith("EPISTEMICREGIME."):
            raw_reg = raw_reg.split(".", 1)[1]
        if lp_id == 0 or prov == "uninitialized" or not raw_reg:
            reg_id = 0  # COLD_IDLE invariant during uninitialized / BOOT
        else:
            reg_id = REGIME_IDS.get(raw_reg, 0)

        lat_val = _safe_num(latency_ms, 0.0)
        eff_sid = str(session_id or fl.get("session_id") or "hermes_default")

        with self._lock:
            if seq_id is not None:
                eff_seq = int(seq_id)
                if eff_seq > self._seq_id:
                    self._seq_id = eff_seq
            else:
                self._seq_id += 1
                eff_seq = self._seq_id

            self._tables["state_ticks"].append((
                eff_seq,
                eff_pid,
                _cid_hash64(eff_cid),
                eff_eid,
                eff_cid,
                eff_mono,
                eff_epoch,
                lp_id,
                ev_id,
                reg_id,
                _safe_int(st.get("ttt_step"), 0),
                _safe_num(st.get("ttt_step_energy"), 0.0),
                _safe_num(st.get("ttt_lifetime_energy"), 0.0),
                _safe_num(st.get("jepa_cosine_dist", st.get("jepa_energy_cosine_dist", st.get("jepa_energy"))), 0.0),
                _safe_num(st.get("jepa_divergence"), 0.0),
                _safe_num(st.get("query_novelty_dist", st.get("query_novelty_cosine_dist")), 0.0),
                _safe_num(st.get("f_hier_nats"), 0.0),
                _safe_num(st.get("vicreg_loss"), 0.0),
                _safe_num(st.get("hopfield_energy"), 0.0),
                _safe_num(st.get("effective_rank"), 1.0),
                _safe_num(st.get("free_energy_nats", st.get("free_energy_F")), 0.0),
                _safe_int(st.get("cpof_count", st.get("cpof_cycle_count")), 0),
                _safe_num(st.get("cpof_severity_prob", st.get("cpof_severity")), 0.0),
                _safe_num(st.get("stiefel_ortho_err"), 0.0),
                _safe_num(st.get("stiefel_evr_gain"), 0.0),
                _safe_num(st.get("coh_l0_l1", st.get("hierarchy_coherence_l0_l1")), 0.0),
                _safe_num(st.get("coh_l1_l2", st.get("hierarchy_coherence_l1_l2")), 0.0),
                _safe_num(st.get("tau0_delta"), 0.0),
                _safe_num(st.get("tau1_delta"), 0.0),
                _safe_num(st.get("tau2_delta"), 0.0),
                _safe_num(st.get("tau0_chord", st.get("tau0_barycentric_chord_norm")), 0.0),
                _safe_num(st.get("tau1_chord", st.get("tau1_barycentric_chord_norm")), 0.0),
                _safe_num(st.get("tau2_chord", st.get("tau2_barycentric_chord_norm")), 0.0),
                _safe_num(fl.get("u_alea_nats", fl.get("diag_u_alea_nats")) or st.get("u_alea_nats"), 0.0),
                _safe_num(fl.get("u_epist_nats", fl.get("diag_u_epist_nats")) or st.get("u_epist_nats"), 0.0),
                _safe_num(fl.get("u_contra_nats", fl.get("diag_u_contra_nats")) or st.get("u_contra_nats"), 0.0),
            ))

            if ev_norm == "recall":
                cd = fl.get("channel_distribution") or {}
                qt_str = str(fl.get("query_type", fl.get("diag_query_type", fl.get("mode", ""))) or "").strip().lower()
                dec_str = str(fl.get("epistemic_decision", fl.get("diag_epistemic_decision", "ADMIT" if oc_norm == "admitted" else "ABSTAIN_UNKNOWN")) or "UNKNOWN").strip().upper()
                voc_str = str(fl.get("voc_regime", fl.get("diag_voc_regime", "unknown")) or "unknown").strip().upper()
                self._tables["ops_recall"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    eff_sid,
                    oc_id,
                    DECISION_IDS.get(dec_str, 0),
                    lat_val,
                    _safe_num(sp.get("onnx_q"), 0.0),
                    _safe_num(sp.get("gather_candidates"), 0.0),
                    _safe_num(sp.get("score_bm25"), 0.0),
                    _safe_num(sp.get("tensor_fuse_cpp23", sp.get("fuse")), 0.0),
                    _safe_num(sp.get("gate_diag", sp.get("gate")), 0.0),
                    _safe_num(sp.get("mcts_plan", sp.get("mcts")), 0.0),
                    _safe_num(sp.get("knapsack", sp.get("assemble_select")), 0.0),
                    _safe_int(fl.get("ch_kv", cd.get("kv")), 0),
                    _safe_int(fl.get("ch_vec", cd.get("vec")), 0),
                    _safe_int(fl.get("ch_graph", cd.get("graph")), 0),
                    _safe_int(fl.get("ch_hot", cd.get("hot")), 0),
                    _safe_num(fl.get("gate_threshold", fl.get("diag_gate_threshold")), 0.0),
                    _safe_num(fl.get("gate_top_score", fl.get("diag_gate_top_score", fl.get("max_score"))), -1.0),
                    _safe_int(fl.get("tokens_used"), 0),
                    _safe_int(fl.get("token_budget"), 1500),
                    _safe_int(fl.get("tokens_pruned"), 0),
                    _safe_int(fl.get("winners_cnt"), 0),
                    bool(fl.get("onnx_q_cache_hit", False)),
                    _safe_num(fl.get("shannon_entropy_bits", fl.get("diag_shannon_entropy_bits")), 0.0),
                    _safe_num(fl.get("snr_ratio", fl.get("diag_snr_ratio")), 0.0),
                    _safe_num(fl.get("query_lemma_coverage", fl.get("diag_query_lemma_coverage", fl.get("lemma_coverage"))), 0.0),
                    _safe_num(fl.get("coherence_score", fl.get("diag_coherence_score")), 0.0),
                    _safe_int(fl.get("mcts_simulations", fl.get("diag_mcts_simulations")), 0),
                    _safe_int(fl.get("mcts_max_depth", fl.get("diag_mcts_max_depth")), 0),
                    _safe_num(fl.get("mcts_latency_us", fl.get("diag_mcts_latency_us")), 0.0),
                    _safe_num(fl.get("expected_free_energy_G", fl.get("diag_expected_free_energy_G")), 0.0),
                    _safe_num(fl.get("hazard_cost", fl.get("diag_hazard_cost")), 0.0),
                    VOC_REGIME_IDS.get(voc_str, 0),
                    QUERY_TYPE_IDS.get(qt_str, 0),
                    str(fl.get("gate_reason") or fl.get("diag_gate_reason") or "")[:64],
                    _safe_num(fl.get("attrib_dense"), 0.0),
                    _safe_num(fl.get("attrib_bm25"), 0.0),
                    _safe_num(fl.get("attrib_ppr"), 0.0),
                    _safe_num(fl.get("attrib_jepa"), 0.0),
                    _safe_num(fl.get("attrib_ttt"), 0.0),
                    _safe_num(fl.get("attrib_cpof_penalty"), 0.0),
                    _safe_num(fl.get("attrib_synergy"), 0.0),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ))
            elif ev_norm == "what_if":
                dec_str = str(fl.get("epistemic_decision", fl.get("diag_epistemic_decision", "ADMIT" if oc_norm == "admitted" else "ABSTAIN_UNKNOWN")) or "UNKNOWN").strip().upper()
                wif_lat = _safe_num(fl.get("what_if_latency_ms"), lat_val)
                self._tables["ops_system2"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    eff_sid,
                    oc_id,
                    DECISION_IDS.get(dec_str, 0),
                    lat_val,
                    _safe_int(fl.get("mcts_simulations", fl.get("diag_mcts_simulations")), 0),
                    _safe_int(fl.get("mcts_max_depth", fl.get("diag_mcts_max_depth")), 0),
                    _safe_num(fl.get("mcts_latency_us", fl.get("diag_mcts_latency_us")), 0.0),
                    _safe_num(fl.get("expected_free_energy_G", fl.get("diag_expected_free_energy_G")), 0.0),
                    _safe_num(fl.get("hazard_cost", fl.get("diag_hazard_cost")), 0.0),
                    wif_lat,
                    _safe_num(fl.get("do_calculus_confounding_shift"), 0.0),
                    _safe_num(fl.get("do_calculus_ate"), 0.0),
                    _safe_num(fl.get("counterfactual_s3_shift"), 0.0),
                ))
            elif ev_norm in ("remember", "delete", "commit_observation"):
                src_str = str(fl.get("source") or "user_explicit").strip().lower()
                gm_lat = _safe_num(
                    fl.get("graph_mutation_latency_ms"),
                    lat_val if ev_norm == "graph_mutation" else _safe_num(sp.get("ladybug_graph"), 0.0),
                )
                smt_trig = 1 if bool(fl.get("smt_unsat_triggered", False)) else 0
                smt_core_len = max(0, min(65535, _safe_int(fl.get("smt_unsat_core_len"), 0)))
                self._tables["ops_write"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    eff_sid,
                    ev_id,
                    oc_id,
                    SOURCE_IDS.get(src_str, 0),
                    lat_val,
                    _safe_num(sp.get("nlp", sp.get("nlp_eav")), 0.0),
                    _safe_num(sp.get("arbitrate"), 0.0),
                    _safe_num(sp.get("onnx_enc"), 0.0),
                    _safe_num(sp.get("kv_wal"), 0.0),
                    _safe_num(sp.get("usearch_hnsw", sp.get("usearch_vec")), 0.0),
                    _safe_num(sp.get("ladybug_graph"), 0.0),
                    _safe_num(sp.get("cpof_rx"), 0.0),
                    _safe_num(fl.get("conf"), 1.0),
                    _safe_int(fl.get("edges", fl.get("edges_added")), 0),
                    _safe_int(fl.get("unpromoted_tokens"), 0),
                    bool(fl.get("vector_indexed", str(fl.get("vector") or "") == "indexed")),
                    bool(fl.get("kv_persisted", str(fl.get("kv") or "persisted") == "persisted")),
                    bool(fl.get("audit_verified", fl.get("audit_entry_verified", False))) and "<not-verified>" not in str(fl.get("audit", "")),
                    smt_trig,
                    smt_core_len,
                    gm_lat,
                    _safe_num(fl.get("oed_entropy_reduction"), 0.0),
                    max(0, min(65535, _safe_int(fl.get("oed_frontier_closed"), 0))),
                ))
            elif ev_norm == "sleep":
                lat_conf_cnt = max(
                    0,
                    min(65535, _safe_int(fl.get("latent_confounders_cnt", fl.get("notears_confounders")), 0)),
                )
                gmm_k = max(0, min(255, _safe_int(fl.get("gmm_k_selected"), 0)))
                recs_an = max(0, _safe_int(fl.get("records_analyzed", fl.get("records_count")), 0))
                recs_cons = max(0, _safe_int(fl.get("records_consolidated", fl.get("records_count")), 0))
                recs_pruned = max(0, _safe_int(fl.get("records_pruned", fl.get("pruned_count")), 0))
                mdl_baked = max(0, _safe_int(fl.get("mdl_schemas_baked"), 0))
                self._tables["ops_sleep"].append((
                    eff_seq,
                    eff_pid,
                    eff_eid,
                    eff_cid,
                    eff_epoch,
                    str(fl.get("trigger_source") or "sleep_cycle")[:48],
                    lat_val,
                    _safe_num(sp.get("introspection"), 0.0),
                    _safe_num(sp.get("nrem"), 0.0),
                    _safe_num(sp.get("rem1"), 0.0),
                    _safe_num(sp.get("rem2"), 0.0),
                    _safe_num(sp.get("orphan_gc"), 0.0),
                    _safe_num(sp.get("wal"), 0.0),
                    _safe_int(fl.get("replay_episodes_n"), 0),
                    _safe_num(fl.get("replay_mean_G"), 0.0),
                    _safe_num(fl.get("replay_mean_mcts_us"), 0.0),
                    _safe_int(fl.get("notears_edges", fl.get("notears_edges_discovered")), 0),
                    _safe_int(fl.get("notears_confounders", fl.get("latent_confounders_cnt")), 0),
                    _safe_num(fl.get("notears_h", fl.get("notears_acyclicity_h")), 0.0),
                    str(fl.get("notears_status") or "unknown")[:32],
                    _safe_int(fl.get("mala_iterations", fl.get("anneal_iterations")), 0),
                    bool(fl.get("mala_converged", fl.get("anneal_converged", False))),
                    _safe_num(fl.get("mala_acceptance_rate"), 0.0),
                    _safe_num(fl.get("coh_l0_l1_before"), 0.0),
                    _safe_num(fl.get("coh_l0_l1_after"), 0.0),
                    _safe_num(fl.get("coh_l1_l2_before"), 0.0),
                    _safe_num(fl.get("coh_l1_l2_after"), 0.0),
                    max(0, _safe_int(fl.get("lie_jepa_pairs"), 0)),
                    _safe_num(fl.get("lie_jepa_mean_cos"), 0.0),
                    _safe_num(fl.get("lie_jepa_delta_cos"), 0.0),
                    _safe_num(fl.get("bary_coh_l0_l1_before"), 0.0),
                    _safe_num(fl.get("bary_coh_l0_l1_after"), 0.0),
                    _safe_num(fl.get("bary_coh_l1_l2_before"), 0.0),
                    _safe_num(fl.get("bary_coh_l1_l2_after"), 0.0),
                    _safe_num(fl.get("gw_topology_drift"), 0.0),
                    _safe_int(fl.get("sops_total_active", fl.get("sops_count")), 0),
                    _safe_int(fl.get("sops_newly_baked"), 0),
                    gmm_k,
                    _safe_num(fl.get("gmm_thresh_low"), 0.0),
                    _safe_num(fl.get("gmm_thresh_high"), 0.0),
                    lat_conf_cnt,
                    recs_an,
                    recs_cons,
                    recs_pruned,
                    mdl_baked,
                    _safe_num(fl.get("mala_temp_scale"), 1.0),
                    _safe_num(fl.get("mcd_outlier_frac"), 0.0),
                    max(0, min(65535, _safe_int(fl.get("replay_top_k"), 0))),
                    _safe_num(fl.get("mdl_bits_saved"), 0.0),
                    max(0, _safe_int(fl.get("mdl_episodes_compressed"), 0)),
                ))
            return eff_seq

    def to_arrow(self, table_name: str, last_n: int | None = None) -> pa.RecordBatch:
        if table_name not in self._tables:
            raise KeyError(f"Unknown telemetry table: {table_name!r}")
        with self._lock:
            return self._tables[table_name].slice_window(last_n=last_n)

    def to_arrow_table(self, table_name: str, last_n: int | None = None) -> pa.Table:
        return pa.Table.from_batches([self.to_arrow(table_name, last_n=last_n)], schema=TABLE_SCHEMAS[table_name])

    # ------------------------------------------------------------------
    # T3/T4: Tier-1 Multi-Tier Data Bus (shm Arrow IPC + PyCapsule stream).
    # ------------------------------------------------------------------
    def as_arrow_stream(self, table_name: str, last_n: int | None = None) -> pa.Table:
        """Exports a ring window as an Arrow PyCapsule stream (zero-copy, Tier-1/2).

        The returned ``pa.Table`` exposes ``__arrow_c_stream__(requested_schema=None)``
        (an ArrowArrayStream capsule) consumable by ``pl.from_arrow`` and ``pa.table``.
        Its record batches view the ring's SoA ``np.ndarray`` buffers directly, so the
        capsule export shares memory with the ring — buffer addresses are identical
        across ``as_arrow_stream`` and ``to_arrow_table`` exports (no copy in either
        direction; ``pa.array(np_slice)`` wraps the same allocation). A bare wrapper
        object exposing only the capsule protocol would be funneled into ``pl.Series``
        by polars' ``from_arrow`` pycapsule branch (polars >= 2), hence the concrete
        ``pa.Table`` contract object (still a genuine zero-copy stream).
        """
        return self.to_arrow_table(table_name, last_n=last_n)

    def shm_segment_path(self, table_name: str, telemetry_dir: Path | str | None = None) -> Path:
        """Path of the active Tier-1 Arrow IPC segment for ``table_name``.

        Prefers the shm bus ``/dev/shm/atlas_bus_<uid>/<table>_pid<pid>.arrows``;
        when the bus is not writable or not spacious it falls back to
        ``telemetry_dir/wal`` (raising only when no fallback dir is given).
        """
        if table_name not in self._tables:
            raise KeyError(f"Unknown telemetry table: {table_name!r}")
        bus = None if self._shm_bus_disabled else shm_bus_dir()
        if bus is not None:
            return bus / _shm_segment_name(table_name)
        if telemetry_dir is None:
            raise RuntimeError("Tier-1 shm bus unavailable and no telemetry_dir fallback given")
        return Path(telemetry_dir) / "wal" / _shm_segment_name(table_name)

    def shm_segments_published(self) -> dict[str, Path]:
        """Snapshot of currently published shm segment paths (Tier-1 bus)."""
        with self._lock:
            return dict(self._shm_segments)

    def _refresh_shm_after_compaction(self, tbl_name: str) -> None:
        """Repoints (or clears) the Tier-1 shm window at the live ring after WAL loss-of-existence.

        Compaction deletes the WAL segments a published shm snapshot may have been built
        from; leaving the old file behind would expose data that no longer has a durable
        anchor, so an empty ring removes the segment and a non-empty ring republishes.
        """
        with self._lock:
            buf = self._tables[tbl_name]
            window = buf.slice_window()
            target = self._shm_segments.get(tbl_name)
        if self._shm_bus_disabled:
            return
        if window.num_rows == 0:
            if target is not None:
                with contextlib.suppress(OSError):
                    target.unlink(missing_ok=True)
                with self._lock:
                    self._shm_segments.pop(tbl_name, None)
            return
        self._publish_shm_segment(tbl_name, pa.Table.from_batches([window], schema=TABLE_SCHEMAS[tbl_name]))

    def _publish_shm_segment(self, tbl_name: str, merged: pa.Table) -> None:
        """Mirrors the flushed segment into the shm bus (best-effort; WAL is the anchor).

        Atomic write (``*.partial`` + ``os.replace``) so external ``pa.memory_map``
        readers never observe a torn segment. Any ``OSError`` (full /dev/shm,
        read-only bus, ...) downgrades the ring to WAL-only mode for its lifetime.
        """
        if self._shm_bus_disabled:
            return
        bus = shm_bus_dir()
        if bus is None:
            self._shm_bus_disabled = True
            return
        pid = os.getpid()
        tid = threading.get_ident()
        target = bus / _shm_segment_name(tbl_name)
        tmp_target = bus / f".{tbl_name}_pid{pid}_{tid}.arrows.partial"
        try:
            with tmp_target.open("wb") as fh:
                with pa_ipc.new_stream(fh, TABLE_SCHEMAS[tbl_name]) as writer:
                    writer.write_table(merged)
            os.replace(tmp_target, target)
            self._shm_published += 1
            self._shm_segments[tbl_name] = target
        except OSError as shm_exc:
            tmp_target.unlink(missing_ok=True)
            self._shm_publish_failures += 1
            self._shm_bus_disabled = True
            emit_log_event(
                "telemetry.arrow_ring",
                "WARNING",
                "Tier-1 shm publish failed for %s, keeping WAL fallback: %s",
                target,
                shm_exc,
            )

    def table_counts(self) -> dict[str, int]:
        with self._lock:
            return {k: v.total_written for k, v in self._tables.items()}

    def pending_wal_rows(self) -> int:
        """Rows present in the live rings but not yet durable in WAL segments (O(1))."""
        with self._lock:
            return int(sum(buf.total_written - buf.wal_cursor for buf in self._tables.values()))

    def live_row_count(self) -> int:
        """Rows currently resident in the bounded in-memory rings (O(1))."""
        with self._lock:
            return int(sum(min(buf.total_written, buf.capacity) for buf in self._tables.values()))

    def unflushed_counts(self) -> dict[str, int]:
        """Per-table durable backlog (total_written - wal_cursor)."""
        with self._lock:
            return {k: int(v.total_written - v.wal_cursor) for k, v in self._tables.items()}

    def _flush_wal_unlocked(self, telemetry_dir: Path | str) -> int:
        """Appends only the not-yet-durable rows as a new immutable segment per table.

        V365 rewrite: the previous implementation re-read the whole `{tbl}_pid{pid}.arrows`
        segment and re-materialized `existing + batch` on every flush, making a session
        that flushes N times cost O(N^2) bytes of read+write. Segments are now append-only,
        named by their table, pid and the ring cursor at flush time, written atomically
        (`.partial` + `os.replace`) and never touched again; `read_lakehouse_table` already
        unions every `*.arrows` file, and `compact_to_parquet` consumes them in one pass.
        """
        root = Path(telemetry_dir)
        wal_dir = root / "wal"
        wal_dir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        tid = threading.get_ident()
        total_rows = 0
        for tbl_name in TABLE_SPECS:
            with self._lock:
                buf = self._tables[tbl_name]
                if buf.total_written <= buf.wal_cursor:
                    continue
                batch = buf.slice_window(since_total=buf.wal_cursor)
                new_cursor = buf.total_written
                window = buf.slice_window()
            if batch.num_rows == 0:
                continue
            schema = TABLE_SCHEMAS[tbl_name]
            target = wal_dir / f"{tbl_name}_pid{pid}_seq{new_cursor}.arrows"
            tmp_target = wal_dir / f".{tbl_name}_pid{pid}_seq{new_cursor}_{tid}.arrows.partial"
            try:
                with tmp_target.open("wb") as fh:
                    with pa_ipc.new_stream(fh, schema) as writer:
                        writer.write_table(pa.Table.from_batches([batch], schema=schema))
                os.replace(tmp_target, target)
                with self._lock:
                    self._tables[tbl_name].wal_cursor = max(self._tables[tbl_name].wal_cursor, new_cursor)
                total_rows += batch.num_rows
                # T3 (Tier 1): publish the CURRENT RING WINDOW (memory-only, O(1) - never a
                # disk read of accumulated history) so external readers see live state.
                if not self._shm_bus_disabled:
                    self._publish_shm_segment(tbl_name, pa.Table.from_batches([window], schema=schema))
            except OSError as io_exc:
                tmp_target.unlink(missing_ok=True)
                emit_log_event("telemetry.arrow_ring", "ERROR", "Arrow WAL flush failed for %s: %s", target, io_exc)
        return total_rows

    def flush_wal(self, telemetry_dir: Path | str) -> int:
        with self._io_lock:
            return self._flush_wal_unlocked(telemetry_dir)

    def compact_to_parquet(self, telemetry_dir: Path | str) -> dict[str, int]:
        with self._io_lock:
            root = Path(telemetry_dir)
            self._flush_wal_unlocked(root)
            wal_dir = root / "wal"
            pq_root = root / "parquet"
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ts_ms = int(time.time() * 1000.0)
            pid = os.getpid()
            tid = threading.get_ident()
            compacted: dict[str, int] = {}
            for tbl_name, _schema in TABLE_SCHEMAS.items():
                wal_files = sorted(wal_dir.glob(f"{tbl_name}*.arrows")) if wal_dir.is_dir() else []
                chunks: list[pa.Table] = []
                consumed: list[Path] = []
                for wf in wal_files:
                    if not wf.is_file() or wf.stat().st_size == 0:
                        consumed.append(wf)
                        continue
                    try:
                        with pa_ipc.open_stream(wf) as reader:
                            t_part = reader.read_all()
                            if t_part.num_rows > 0:
                                chunks.append(_align_table_to_schema(t_part, tbl_name, _schema))
                        consumed.append(wf)
                    except (OSError, pa.ArrowInvalid) as exc:
                        emit_log_event("telemetry.arrow_ring", "WARNING", "Skipped unreadable WAL %s during compact: %s", wf, exc)
                if not chunks:
                    compacted[tbl_name] = 0
                    self._refresh_shm_after_compaction(tbl_name)
                    continue
                full_tbl = pa.concat_tables(chunks) if len(chunks) > 1 else chunks[0]
                out_dir = pq_root / tbl_name / f"date={date_str}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"pid={pid}_{ts_ms}.parquet"
                tmp_file = out_dir / f".pid={pid}_{ts_ms}_{tid}.parquet.partial"
                try:
                    pq.write_table(full_tbl, tmp_file, compression="zstd", use_dictionary=True)
                    os.replace(tmp_file, out_file)
                    for wf in consumed:
                        wf.unlink(missing_ok=True)
                    compacted[tbl_name] = int(full_tbl.num_rows)
                    self._refresh_shm_after_compaction(tbl_name)
                except OSError as pq_exc:
                    tmp_file.unlink(missing_ok=True)
                    emit_log_event("telemetry.arrow_ring", "ERROR", "Parquet compact failed for %s: %s", tbl_name, pq_exc)
                    compacted[tbl_name] = 0
            return compacted


def read_lakehouse_table(
    telemetry_dir: Path | str,
    table_name: str,
) -> pa.Table:
    """Reads union of Zstd Parquet partitions and active Arrow IPC WAL files with 0 JSON parsing."""
    if table_name not in TABLE_SCHEMAS:
        raise KeyError(f"Unknown telemetry table: {table_name!r}")
    root = Path(telemetry_dir)
    schema = TABLE_SCHEMAS[table_name]
    parts: list[pa.Table] = []

    pq_dir = root / "parquet" / table_name
    if pq_dir.is_dir():
        pq_files = sorted(pq_dir.rglob("*.parquet"))
        for pf in pq_files:
            try:
                t_pq = pq.read_table(pf)
                if t_pq.num_rows > 0:
                    parts.append(_align_table_to_schema(t_pq, table_name, schema))
            except (OSError, pa.ArrowInvalid) as exc:
                global _UNREADABLE_LAKEHOUSE_FILES
                with _LAKEHOUSE_IO_LOCK:
                    _UNREADABLE_LAKEHOUSE_FILES += 1
                emit_log_event("telemetry.arrow_ring", "WARNING", "Parquet read skipped %s: %s", pf, exc)

    wal_dir = root / "wal"
    if wal_dir.is_dir():
        for wf in sorted(wal_dir.glob(f"{table_name}*.arrows")):
            if not wf.is_file() or wf.stat().st_size == 0:
                continue
            try:
                with pa_ipc.open_stream(wf) as reader:
                    t_wal = reader.read_all()
                    if t_wal.num_rows > 0:
                        parts.append(_align_table_to_schema(t_wal, table_name, schema))
            except (OSError, pa.ArrowInvalid) as exc:
                with _LAKEHOUSE_IO_LOCK:
                    _UNREADABLE_LAKEHOUSE_FILES += 1
                emit_log_event("telemetry.arrow_ring", "WARNING", "Arrow WAL read skipped %s: %s", wf, exc)

    if not parts:
        return schema.empty_table()
    if len(parts) == 1:
        return parts[0]
    return pa.concat_tables(parts)


__all__ = [
    "ColumnSpec",
    "DECISION_IDS",
    "EVENT_KIND_IDS",
    "LIFECYCLE_PHASE_IDS",
    "MODULE_EVENTS_SPEC",
    "OPS_RECALL_SPEC",
    "OPS_RPC_SPEC",
    "OPS_SLEEP_SPEC",
    "OPS_SYSTEM2_SPEC",
    "OPS_WRITE_SPEC",
    "OUTCOME_IDS",
    "QUERY_TYPE_IDS",
    "REGIME_IDS",
    "SOURCE_IDS",
    "STATE_TICK_SPEC",
    "TABLE_SCHEMAS",
    "TABLE_SPECS",
    "UnifiedArrowRing",
    "VOC_REGIME_IDS",
    "build_arrow_schema",
    "get_unreadable_lakehouse_files_count",
    "read_lakehouse_table",
    "reset_lakehouse_error_counters",
]
