"""Ring 2 (substrate): PyArrow Parquet Trajectory Buffer & Atomic Zstd/JSON Checkpoints."""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as _zstd

from atlas_memory.math.dynamics import get_onnx_dense_encoder
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.spec import text as _native_json
from atlas_memory.spec.models import PredictedTransition, TrajectorySession, TrajectoryStep
from atlas_memory.spec.paths import resolve_atlas_data_root, resolve_default_pid_path
from atlas_memory.spec.paths import resolve_atlas_data_root as _resolve_root
from atlas_memory.spec.protocols import _CALL_ID
from atlas_memory.spec.protocols import bind_checkpoint_store as _bind_checkpoint_store
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import decode_json_tolerant, encode_json_str  # V220 W3: msgspec warstwa metadata

HAS_PYARROW = True

# R2-2: real-trajectory rows are trimmed to this many most-recent steps.
_REAL_TRAJECTORY_KEEP = 2048
# R2-2: LRU cap for step-signature -> vector cache (explicit trim after inserts).
_STEP_VECTOR_CACHE_MAX = 4096
_COGNITIVE_CONTROL_STATE_FILENAME = "cognitive_control_state.zst"


@contextlib.contextmanager
def _open_dir_fd(dir_path: Path) -> Iterator[int]:
    """Opens a directory descriptor for fsync and guarantees os.close() on exit."""
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        yield fd
    finally:
        os.close(fd)


class BufferCompressionStats(msgspec.Struct, gc=False, kw_only=True):
    """Statystyki kompresji kolumnowej oraz pamięci RAM bufora (zero-GC)."""

    total_records: int
    state_dim: int
    raw_estimated_ram_bytes: int
    arrow_columnar_bytes: int
    ram_efficiency_ratio: float


def _storage_only_arrow_table(table: pa.Table) -> pa.Table:
    """
    Tier 0/3: tabela z polami FST odrzuconymi do storage (fixed_size_list).

    Bufory są współdzielone z tabelą wejściową (zero-copy); metadata rozszerzenia
    znika z eksportu C-data interface, dzięki czemu Polars mapuje kolumnę na
    pl.Array(state_dim) zamiast generycznej wtyczki rozszerzenia.
    """
    fields: list[pa.Field] = []
    columns: list[pa.ChunkedArray] = []
    for field, col in zip(table.schema, table.columns, strict=False):
        storage_type = getattr(field.type, "storage_type", None)
        if storage_type is not None:
            fields.append(pa.field(field.name, storage_type, nullable=field.nullable))
            columns.append(pa.chunked_array([chunk.storage for chunk in col.chunks], type=storage_type))
        else:
            fields.append(field)
            columns.append(col)
    return pa.Table.from_arrays(columns, schema=pa.schema(fields))


class _ArrowSchemaStorageView:
    """Widok schemy: pola FST w Pythonie, eksport C-data (_export_to_c) w formie storage."""

    __module__ = "pyarrow.lib"
    __slots__ = ("_native", "_storage")

    def __init__(self, native: pa.Schema, storage: pa.Schema) -> None:
        self._native = native
        self._storage = storage

    def field(self, i: Any) -> pa.Field:
        return self._native.field(i)

    @property
    def names(self) -> list[str]:
        return self._native.names

    @property
    def types(self) -> list[pa.DataType]:
        return self._native.types

    def __len__(self) -> int:
        return len(self._native)

    def __iter__(self):
        return iter(self._native)

    def __eq__(self, other: object) -> bool:
        return self._native == other

    def __arrow_c_schema__(self):
        return self._storage.__arrow_c_schema__()

    def _export_to_c(self, addr: int) -> None:
        self._storage._export_to_c(addr)

    def get_field_index(self, name: str) -> int | None:
        return self._native.get_field_index(name)

    @property
    def metadata(self):
        return self._native.metadata


class _TensorArrowTableView:
    """
    Widok pa.Table: schema Python-visible zawiera typ FST, natomiast eksport
    (__arrow_c_stream__ / to_batches) prowadzi przez storage — konsumenci
    kapsuły (Polars) dostają zero-copy pl.Array, konsumenci pyarrow dostają
    FST przez delegację atrybutów.
    """

    __module__ = "pyarrow.lib"
    __slots__ = ("_native", "_storage_table")

    def __init__(self, native: pa.Table) -> None:
        self._native = native
        self._storage_table = _storage_only_arrow_table(native)

    @property
    def __class__(self):
        return pa.Table

    @property
    def schema(self) -> _ArrowSchemaStorageView:
        return _ArrowSchemaStorageView(self._native.schema, self._storage_table.schema)

    @property
    def num_rows(self) -> int:
        return self._native.num_rows

    @property
    def num_columns(self) -> int:
        return self._native.num_columns

    def __getitem__(self, key):
        return self._native[key]

    def __len__(self) -> int:
        return self._native.num_columns

    def __repr__(self) -> str:
        return repr(self._native)

    def to_batches(self, *args: Any, **kwargs: Any):
        return self._storage_table.to_batches(*args, **kwargs)

    def __arrow_c_stream__(self, requested_schema: Any = None):
        return self._storage_table.__arrow_c_stream__(requested_schema)

    @property
    def columns(self):
        return self._native.columns

    @property
    def column_names(self) -> list[str]:
        return self._native.column_names

    def column(self, i: Any):
        return self._native.column(i)

    def get_column(self, name: str):
        return self._native.column(name)

    def combine_chunks(self, *args: Any, **kwargs: Any):
        return _TensorArrowTableView(self._native.combine_chunks(*args, **kwargs))

    def slice(self, *args: Any, **kwargs: Any):
        return _TensorArrowTableView(self._native.slice(*args, **kwargs))

    def equals(self, other: Any) -> bool:
        native = other._native if isinstance(other, _TensorArrowTableView) else other
        return self._native.equals(native)

    def select(self, *columns: Any, **named: Any):
        return _TensorArrowTableView(self._native.select(*columns, **named))

    def drop(self, *columns: Any):
        return _TensorArrowTableView(self._native.drop(*columns))

    def rename_columns(self, *args: Any, **kwargs: Any):
        return _TensorArrowTableView(self._native.rename_columns(*args, **kwargs))


class TrajectoryBatch(msgspec.Struct, gc=False, kw_only=True):
    """Pojedyncza partia danych strumieniowanych z bufora trajektorii (zero-GC)."""

    step_ids: np.ndarray
    timestamps: np.ndarray
    latent_matrix: np.ndarray
    action_names: list[str]
    rewards: np.ndarray
    uncertainties: np.ndarray
    batch_size: int


class CognitiveControlSnapshot(msgspec.Struct, gc=False, kw_only=True):
    """Wersjonowany snapshot sterowania kognitywnego (regime / sleep / conformal / frontier).

    Ring 2: nośnikiem jest JEDNO archiwum binarne `cognitive_control_state.zst`
    (msgpack + Zstd), zero plików JSON-per-pole.
    """

    schema_version: int = 1
    regime_low: float | None = None
    regime_high: float | None = None
    sleep_cycles_completed: int = 0
    last_sleep_ts: float = 0.0
    conformal_quantile: float | None = None
    conformal_steps: int = 0
    conformal_integral: float = 0.0
    conformal_prev_err: float = 0.0
    open_frontier: list[dict[str, Any]] = msgspec.field(default_factory=list)


def _num_col(col, dtype) -> np.ndarray:
    """V365: kolumnowe ładowanie Arrow/Parquet -> np.ndarray bez materializacji list (Zero-Glue)."""
    return np.asarray(col.to_numpy(zero_copy_only=False), dtype=dtype)


class ArrowTrajectoryBuffer:
    """ """

    def __init__(self, state_dim: int = 32, capacity: int = 10000) -> None:
        self._lock = threading.RLock()
        self.state_dim = state_dim
        self._capacity = max(int(capacity), 16)
        self._n = 0
        self._latent_array: np.ndarray = np.zeros((self._capacity, self.state_dim), dtype=np.float32)
        self._session_ids, self._cids, self._action_names = [], [], []
        # R2-2: preallocated column stores; the public `_steps`-style attrs are
        # exact-length views over `[: self._n]` (same shape contract as before).
        self._steps_store = np.zeros(self._capacity, dtype=np.int64)
        self._timestamps_store = np.zeros(self._capacity, dtype=np.float64)
        self._mono_ns_store = np.zeros(self._capacity, dtype=np.int64)
        self._rewards_store = np.zeros(self._capacity, dtype=np.float64)
        self._uncertainties_store = np.zeros(self._capacity, dtype=np.float64)
        self._steps = self._steps_store[:0]
        self._timestamps = self._timestamps_store[:0]
        self._mono_ns = self._mono_ns_store[:0]
        self._rewards = self._rewards_store[:0]
        self._uncertainties = self._uncertainties_store[:0]
        self._metadata_dicts, self._step_vector_cache = [], {}
        self._cached_table: Any = None
        try:
            get_onnx_dense_encoder()
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            log_event("l1_working.trajectory_buffer", "DEBUG", "ONNX encoder warm skipped: %s", exc)

    @property
    def _metadata_jsons(self) -> list[str]:
        """V220 W3: metadata wire = msgspec.json.encode → str (kolumna SQLite TEXT, bez \\uXXXX)."""
        return [encode_json_str(m) for m in self._metadata_dicts]

    @_metadata_jsons.setter
    def _metadata_jsons(self, val: list[str]) -> None:
        self._metadata_dicts = [decode_json_tolerant(m) if m else {} for m in val]

    def _refresh_column_views(self) -> None:
        """Republishes exact-length views over the preallocated column stores."""
        n = self._n
        self._steps = self._steps_store[:n]
        self._timestamps = self._timestamps_store[:n]
        self._mono_ns = self._mono_ns_store[:n]
        self._rewards = self._rewards_store[:n]
        self._uncertainties = self._uncertainties_store[:n]

    def _ensure_capacity(self, needed: int) -> None:
        """Grows the latent matrix and every column store to hold `needed` rows.

        Called under `self._lock`. Row count `self._n` and the public views are
        refreshed so that `len(self._steps) == self._n` holds at all times.
        """
        if needed <= self._capacity:
            return
        new_cap = max(self._capacity * 2, needed + 1024)
        n = self._n
        new_arr = np.zeros((new_cap, self.state_dim), dtype=np.float32)
        if n > 0:
            new_arr[:n] = self._latent_array[:n]
        self._latent_array = new_arr
        steps = np.zeros(new_cap, dtype=np.int64)
        timestamps = np.zeros(new_cap, dtype=np.float64)
        mono_ns = np.zeros(new_cap, dtype=np.int64)
        rewards = np.zeros(new_cap, dtype=np.float64)
        uncertainties = np.zeros(new_cap, dtype=np.float64)
        if n > 0:
            steps[:n] = self._steps_store[:n]
            timestamps[:n] = self._timestamps_store[:n]
            mono_ns[:n] = self._mono_ns_store[:n]
            rewards[:n] = self._rewards_store[:n]
            uncertainties[:n] = self._uncertainties_store[:n]
        self._steps_store = steps
        self._timestamps_store = timestamps
        self._mono_ns_store = mono_ns
        self._rewards_store = rewards
        self._uncertainties_store = uncertainties
        self._capacity = new_cap
        self._refresh_column_views()

    def _trim_locked(self, keep: int) -> None:
        """Keeps the `keep` most recent rows in place (no reallocation).

        Called under `self._lock`. The latent matrix is shifted together with
        the scalar columns and its freed tail is zeroed, so stale vectors never
        survive a trim.
        """
        total = self._n
        if keep <= 0 or total <= keep:
            return
        self._latent_array[:keep] = self._latent_array[total - keep:total].copy()
        self._latent_array[keep:] = 0.0
        self._steps_store[:keep] = self._steps_store[total - keep:total].copy()
        self._timestamps_store[:keep] = self._timestamps_store[total - keep:total].copy()
        self._mono_ns_store[:keep] = self._mono_ns_store[total - keep:total].copy()
        self._rewards_store[:keep] = self._rewards_store[total - keep:total].copy()
        self._uncertainties_store[:keep] = self._uncertainties_store[total - keep:total].copy()
        self._steps_store[keep:total] = 0
        self._timestamps_store[keep:total] = 0.0
        self._mono_ns_store[keep:total] = 0
        self._rewards_store[keep:total] = 0.0
        self._uncertainties_store[keep:total] = 0.0
        self._session_ids = self._session_ids[-keep:] if keep else []
        self._cids = self._cids[-keep:] if keep else []
        self._action_names = self._action_names[-keep:] if keep else []
        self._metadata_dicts = self._metadata_dicts[-keep:] if keep else []
        self._n = keep
        self._refresh_column_views()
        self._cached_table = None

    def _trim_step_vector_cache_locked(self) -> None:
        """Caps the step-signature cache at `_STEP_VECTOR_CACHE_MAX` entries."""
        overflow = len(self._step_vector_cache) - _STEP_VECTOR_CACHE_MAX
        if overflow <= 0:
            return
        # Materialize the keys first: deleting while iterating the live dict
        # raises "dictionary changed size during iteration".
        stale_keys = list(itertools.islice(iter(self._step_vector_cache), overflow))
        for stale in stale_keys:
            self._step_vector_cache.pop(stale, None)

    @property
    def _latent_vectors(self) -> list[list[float]]:
        n = len(self._steps)
        if n == 0:
            return []
        return self._latent_array[:n].tolist()  # Boundary serialize: legacy latent vector view

    @_latent_vectors.setter
    def _latent_vectors(self, val: list[list[float]] | np.ndarray) -> None:
        if isinstance(val, np.ndarray):
            self._ensure_capacity(len(val))
            self._latent_array[: len(val)] = val
        elif isinstance(val, list):
            self._ensure_capacity(len(val))
            if val:
                self._latent_array[: len(val)] = np.asarray(val, dtype=np.float32)

    def record_real_trajectory(  # Boundary I/O: Parquet/Arrow trajectory step encoder
        self,
        steps: list[dict[str, Any]],
        session_id: str = "default_session",
    ) -> int:
        """V64: rejestruje REALNĄ trajektorię narzędzi z transcriptu agenta"""
        with self._lock:
            return self._record_real_trajectory_locked(steps, session_id=session_id)

    def _record_real_trajectory_locked(
        self,
        steps: list[dict[str, Any]],
        session_id: str = "default_session",
    ) -> int:
        base_idx = self._n
        base_step_id = int(self._steps_store[:base_idx].max()) if base_idx else 0
        now_base = time.time()
        n = len(steps)
        self._ensure_capacity(base_idx + n)
        step_strs: list[str | None] = []
        missing: list[str] = []
        seen_missing: set[str] = set()
        for step in steps:
            latent_vec = step.get("latent_vector") or step.get("vector")
            if latent_vec is not None and len(latent_vec) > 0:
                step_strs.append(None)
                continue
            name = step.get("tool_name") or step.get("action") or step.get("tool") or step.get("name") or "unknown_tool"
            success = bool(step.get("success", True))
            params = step.get("parameters") or {}
            # Caller-supplied trajectory step: `parameters` is free-form, normalize defensively.
            safe_params = sorted((str(k), str(v)) for k, v in params.items()) if hasattr(params, "items") else str(params)
            step_strs.append(step_str := f"action:{name}:success:{success}:{safe_params}")
            if step_str not in self._step_vector_cache and step_str not in seen_missing:
                seen_missing.add(step_str)
                missing.append(step_str)

        if missing:
            self._step_vector_cache.update(self._vectors_for_signatures(missing))

        # R2-2: rows go straight into the preallocated stores (zero concatenate).
        # The cache is trimmed only after this batch has consumed all signatures.
        row = base_idx
        for i, step in enumerate(steps):
            name = step.get("tool_name") or step.get("action") or step.get("tool") or step.get("name") or "unknown_tool"
            success = bool(step.get("success", True))
            self._steps_store[row] = base_step_id + i + 1
            self._timestamps_store[row] = now_base + i * 0.001
            self._session_ids.append(session_id)
            self._cids.append(_CALL_ID.get())
            self._mono_ns_store[row] = time.monotonic_ns()

            # V195 Wymiar IV: Semantyczne kodowanie akcji przez ONNX Dense Encoder + rzutowanie ortonormalne
            latent_vec = step.get("latent_vector") or step.get("vector")
            if latent_vec is not None and len(latent_vec) > 0:
                vec = project_vector_orthonormal(latent_vec, target_dim=self.state_dim)
            else:
                vec = self._step_vector_cache[step_strs[i]]

            self._latent_array[row, :] = vec.astype(np.float32)

            self._action_names.append(str(name))
            self._rewards_store[row] = 1.0 if success else -1.0
            self._uncertainties_store[row] = 0.0
            params_dict = dict(step.get("parameters") or {})
            meta_dict = {
                "origin": "real",
                "success": success,
                "parameters": params_dict,
                "error": step.get("error"),
            }
            self._metadata_dicts.append(meta_dict)
            row += 1
        self._n = row
        self._refresh_column_views()
        self._trim_step_vector_cache_locked()
        # R2-2: `total` here is the pre-trim length captured inside `_trim_locked`
        # before `_n` is rewritten to `keep`.
        if self._n > _REAL_TRAJECTORY_KEEP:
            self._trim_locked(_REAL_TRAJECTORY_KEEP)
        self._cached_table = None
        return len(steps)

    def _vectors_for_signatures(self, signatures: list[str]) -> dict[str, np.ndarray]:
        """V214 W1: wektory unikalnych sygnatur — ONNX w budżecie czasu, re"""
        out: dict[str, np.ndarray] = {}
        if not signatures:
            return out
        encoder = None
        try:
            encoder = get_onnx_dense_encoder()
            encoder._initialize()  # idempotentne: sesja ORT ładowana RAZ, poza budżetem
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l1_working.trajectory_buffer", "DEBUG", "ONNX encoder init fallback: %s", exc)
            encoder = None

        def lex(sig: str) -> np.ndarray:
            return project_vector_orthonormal(self._signature_lexical_vector(sig), target_dim=self.state_dim)

        t0, n_encoded = time.perf_counter(), 0
        budget_s = float(os.environ.get("ATLAS_TRAJ_ENCODE_BUDGET_S", "0.02"))
        for sig in signatures:
            if encoder is not None and n_encoded and (time.perf_counter() - t0) > budget_s:
                encoder = None  # budżet wyczerpany — dalej deterministycznie
            if encoder is None:
                out[sig] = lex(sig)
                continue
            try:
                raw = encoder.encode(sig)
                if raw is not None and len(raw) > 0 and not isinstance(raw[0], list):
                    out[sig] = project_vector_orthonormal(np.asarray(raw, dtype=np.float64), target_dim=self.state_dim)
                    n_encoded += 1
                    continue
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l1_working.trajectory_buffer", "DEBUG", "ONNX action encode fallback to lexical: %s", exc)
                encoder = None
            out[sig] = lex(sig)
        return out

    def _signature_lexical_vector(self, signature: str) -> list[float]:
        """V214 W1: deterministyczny wektor gęsty 512d z tokenów sygnatury (bez modelu)."""

        tokens = [t for t in signature.replace(":", " ").replace("[", " ").replace("]", " ").split() if t]
        vec = np.random.default_rng(int(hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16], 16)).standard_normal(512)
        for pos, tok in enumerate(tokens):
            th = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16], 16)
            sign = 1.0 if (th >> 24) % 2 else -1.0
            weight = sign * (1.0 + 0.5 * ((th >> 8) % 7))
            vec[th % 512] += weight
            vec[(th % 512 + pos) % 512] += weight * 0.5
        norm = float(np.linalg.norm(vec))
        return list(vec / (norm if norm > 1e-12 else 1.0))

    def append_transition(  # Boundary I/O: trajectory transition buffer metadata
        self,
        transition: PredictedTransition,
        session_id: str = "default_session",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Dodaje pojedyncze przejście stanu do bufora.

        R2-2: amortized O(1) column writes into preallocated NumPy stores grown
        geometrically by `_ensure_capacity`, with `self._n` incremented in
        place; `max_step_id` and duplicate step_id semantics unchanged.
        """
        with self._lock:
            idx = self._n
            self._ensure_capacity(idx + 1)
            prev_step_id = int(self._steps_store[idx - 1]) if idx > 0 else 0
            next_step_id = max(prev_step_id + 1, int(transition.predicted_state.step_index))
            self._steps_store[idx] = next_step_id
            self._timestamps_store[idx] = float(transition.predicted_state.timestamp)
            self._session_ids.append(session_id)
            self._cids.append(_CALL_ID.get())
            self._mono_ns_store[idx] = time.monotonic_ns()
            self._latent_array[idx, :] = transition.predicted_state.vector
            self._action_names.append(transition.action.name)
            self._rewards_store[idx] = float(transition.simulated_reward)
            self._uncertainties_store[idx] = float(transition.uncertainty)
            self._metadata_dicts.append(dict(metadata or {}))
            self._n = idx + 1
            self._refresh_column_views()
            self._cached_table = None


    def _build_native_arrow_table(self) -> Any:
        """Kompiluje dane w pamięci RAM do natywnej tabeli Apache Arrow (kolumna latent jako FST)."""
        with self._lock:
            if not HAS_PYARROW:
                return None
            n = self._n
            if n == 0:
                return None
            if self._cached_table is not None and int(self._cached_table.num_rows) == n:
                return self._cached_table

            schema = pa.schema(
                [
                    ("step_id", pa.int64()),
                    ("timestamp", pa.float64()),
                    ("session_id", pa.string()),
                    ("cid", pa.string()),
                    ("mono_ns", pa.int64()),
                    ("latent_vector", pa.fixed_shape_tensor(pa.float32(), (self.state_dim,))),
                    ("action_name", pa.string()),
                    ("reward", pa.float64()),
                    ("uncertainty", pa.float64()),
                    ("metadata", pa.string()),
                ]
            )

            flat_vals = np.ascontiguousarray(self._latent_array[:n], dtype=np.float32).ravel()
            latent_storage = pa.FixedSizeListArray.from_arrays(
                pa.array(flat_vals, type=pa.float32()),
                self.state_dim,
            )
            # Tier 0/3: natywny tensor pa.fixed_shape_tensor (metadata shape w schemacie)
            arrow_latent = pa.ExtensionArray.from_storage(
                pa.fixed_shape_tensor(pa.float32(), (self.state_dim,)),
                latent_storage,
            )

            cids = self._cids[:n] if len(self._cids) >= n else (list(self._cids) + ["00000000"] * (n - len(self._cids)))
            monos = self._mono_ns[:n] if self._mono_ns.size >= n else np.concatenate([self._mono_ns, np.zeros(n - self._mono_ns.size, dtype=np.int64)])

            data = [
                pa.array(self._steps[:n], type=pa.int64()),
                pa.array(self._timestamps[:n], type=pa.float64()),
                pa.array(self._session_ids[:n], type=pa.string()),
                pa.array(cids, type=pa.string()),
                pa.array(monos, type=pa.int64()),
                arrow_latent,
                pa.array(self._action_names[:n], type=pa.string()),
                pa.array(self._rewards[:n], type=pa.float64()),
                pa.array(self._uncertainties[:n], type=pa.float64()),
                pa.array(self._metadata_jsons[:n], type=pa.string()),
            ]

            batch = pa.RecordBatch.from_arrays(data, schema=schema)
            tbl = pa.Table.from_batches([batch], schema=schema)
            if len(self._steps) == n:
                self._cached_table = tbl
            return tbl

    def to_arrow_table(self) -> Any:
        """
        Tier 0/3: tabela z kolumną latent_vector jako pa.fixed_shape_tensor.

        Zwraca widok zgodny z pa.Table, którego eksport C-data interface idzie
        przez storage (fixed_size_list) bez metadata rozszerzenia — polars mapuje
        go na pl.Array(Float32, state_dim) dzieląc ten sam bufor (zero-copy), a
        schema Python-visible nadal raportuje typ FST (kontrakt Tier 0/3).
        """
        with self._lock:
            native = self._build_native_arrow_table()
            if native is None:
                return None
            return _TensorArrowTableView(native)

    def to_numpy_latent_matrix(self) -> np.ndarray:
        """Zwraca spójny snapshot macierzy stanów ukrytych (N x state_dim).

        R2-2: kopia pod `self._lock` — widok zwrócony poza sekcją krytyczną nie
        chroniłby konsumenta przed równoległym `append_transition`/przycięciem.
        """
        with self._lock:
            n = self._n
            if n == 0:
                return np.empty((0, self.state_dim), dtype=self._latent_array.dtype)
            return self._latent_array[:n].copy()

    def to_zero_copy_tensor(self) -> np.ndarray:
        """Zwraca bezkopiowy widok tensorowy NumPy na kolumny pamięci RAM (Zero-Copy)."""
        with self._lock:
            n = self._n
            if n == 0:
                return np.empty((0, self.state_dim), dtype=self._latent_array.dtype)
            return self._latent_array[:n]

    def dump_to_parquet(
        self,
        file_path: str | Path,
        compression: str = "zstd",
        compression_level: int | None = None,
    ) -> bool:
        """
        Zapisuje zawartość bufora do pliku Apache Parquet dla fazy L3 Sleep Consolidation.
        Obsługuje algorytmy kompresji 'zstd', 'snappy', 'gzip', 'none'.
        """
        with self._lock:
            if not HAS_PYARROW or self._n == 0:
                return False

            table = self._build_native_arrow_table()
            if table is None:
                return False
            write_kwargs: dict[str, Any] = {"compression": compression}
            if compression_level is not None:
                write_kwargs["compression_level"] = compression_level

            target = Path(file_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
            try:
                pq.write_table(table, str(tmp_path), **write_kwargs)
                with open(tmp_path, "rb") as fh:
                    os.fsync(fh.fileno())
                with _open_dir_fd(target.parent) as _dir_fd:
                    tmp_path.replace(target)
                    os.fsync(_dir_fd)
            except OSError:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
            return True


    # API:reserved (V330-C S2 / F-11 uzasadnienie): stream_from_parquet — classmethod ładowania trajektorii z parquet — API jeziora danych (surface biblioteczny)
    @classmethod
    def stream_from_parquet(  # Boundary I/O: PyArrow Parquet file reader
        cls,
        file_path: str | Path,
        batch_size: int = 256,
        state_dim: int = 32,
    ) -> Iterator[dict[str, Any]]:
        """
        Bezpośredni streaming partii z pliku Parquet bez wczytywania całego pliku do RAM.
        """
        if not HAS_PYARROW:
            return

        with pq.ParquetFile(str(file_path)) as parquet_file:
            for batch in parquet_file.iter_batches(batch_size=batch_size):
                b_steps = _num_col(batch["step_id"], np.int64)
                b_timestamps = _num_col(batch["timestamp"], np.float64)
                b_actions = batch["action_name"].to_numpy(zero_copy_only=False).tolist()  # Boundary serialize: Parquet column decode
                b_rewards = _num_col(batch["reward"], np.float64)
                b_uncertainties = _num_col(batch["uncertainty"], np.float64)
                col = batch["latent_vector"]
                if hasattr(col, "values"):
                    flat_vals = col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                elif hasattr(col, "combine_chunks"):
                    flat_vals = col.combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                else:
                    try:
                        flat_vals = col.combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        log_event("l1_working.trajectory_buffer", "DEBUG", "parquet zero-copy chunk fallback: %s", exc)
                        flat_vals = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float32).ravel()
                if flat_vals.size % state_dim != 0:
                    raise ValueError(f"Malformed latent vectors in parquet: length mismatch. Expected multiple of {state_dim}.")
                latent_mat = flat_vals.reshape(-1, state_dim)

                yield {
                    "step_ids": b_steps,
                    "timestamps": b_timestamps,
                    "latent_matrix": latent_mat,
                    "action_names": b_actions,
                    "rewards": b_rewards,
                    "uncertainties": b_uncertainties,
                    "batch_size": len(b_steps),
                }


    @classmethod
    def load_from_parquet(cls, file_path: str | Path, state_dim: int = 32) -> ArrowTrajectoryBuffer:
        """Ładuje historię epizodu z pliku Parquet z odpornością na ewolucję schematu."""
        buf = cls(state_dim=state_dim)
        if not HAS_PYARROW:
            return buf

        table = pq.read_table(str(file_path))
        col_names = set(table.column_names)

        def _fit(arr: np.ndarray, dtype: Any) -> np.ndarray:
            """Normalizuje kolumnę do `n_rows` wierszy (braki = zera)."""
            out = np.zeros(n_rows, dtype=dtype)
            m = min(int(arr.size), n_rows)
            if m > 0:
                out[:m] = arr[:m]
            return out

        steps = _num_col(table["step_id"], np.int64) if "step_id" in col_names else np.empty(0, dtype=np.int64)
        n_rows = len(steps)
        # R2-2: kolumny lądują w prealokowanych store'ach; widoki `buf._steps` itd.
        # mają długość `n_rows` (ten sam kontrakt kształtu co przed zmianą).
        buf._ensure_capacity(n_rows)
        buf._steps_store[:n_rows] = _fit(steps, np.int64)
        buf._timestamps_store[:n_rows] = _fit(_num_col(table["timestamp"], np.float64) if "timestamp" in col_names else np.empty(0, dtype=np.float64), np.float64)
        buf._mono_ns_store[:n_rows] = _fit(_num_col(table["mono_ns"], np.int64) if "mono_ns" in col_names else np.empty(0, dtype=np.int64), np.int64)
        buf._rewards_store[:n_rows] = _fit(_num_col(table["reward"], np.float64) if "reward" in col_names else np.empty(0, dtype=np.float64), np.float64)
        buf._uncertainties_store[:n_rows] = _fit(_num_col(table["uncertainty"], np.float64) if "uncertainty" in col_names else np.empty(0, dtype=np.float64), np.float64)
        buf._session_ids = table["session_id"].to_numpy(zero_copy_only=False).tolist() if "session_id" in col_names else []  # Boundary serialize: Parquet column decode
        buf._cids = table["cid"].to_numpy(zero_copy_only=False).tolist() if "cid" in col_names else ["00000000"] * n_rows  # Boundary serialize: Parquet column decode
        buf._n = n_rows
        buf._refresh_column_views()
        if "latent_vector" in col_names:
            col = table["latent_vector"]
            try:
                # Kontrakt Tier 3: akceptujemy zarówno FST extension, jak i surowy FSL storage
                arr = col.combine_chunks() if hasattr(col, "combine_chunks") else col
                if isinstance(arr, pa.ChunkedArray) and arr.num_chunks > 1:
                    arr = arr.combine_chunks()
                if not isinstance(arr.type, pa.ExtensionType):
                    arr = getattr(arr, "storage", arr)
                if isinstance(arr.type, pa.ExtensionType):
                    arr = arr.storage
                if hasattr(arr, "values"):
                    flat = arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                else:
                    flat = np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float32).ravel()
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l1_working.trajectory_buffer", "DEBUG", "parquet numpy fallback: %s", exc)
                flat = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float32).ravel()
            n = n_rows
            if flat.size == n * state_dim and n > 0:
                buf._latent_array[:n] = flat.reshape(n, state_dim)
            else:
                raw = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float32)
                if raw.ndim == 1 and state_dim > 0 and raw.size % state_dim == 0:
                    raw = raw.reshape(-1, state_dim)
                buf._latent_vectors = raw
        buf._action_names = table["action_name"].to_numpy(zero_copy_only=False).tolist() if "action_name" in col_names else []  # Boundary serialize: Parquet column decode
        meta_raw = table["metadata"].to_numpy(zero_copy_only=False).tolist() if "metadata" in col_names else []  # Boundary serialize: Parquet column decode
        # Parquet metadata parse boundary: the column stores JSON text; every cell is
        # decoded exactly once here and normalized to dict so no downstream dict-glue is needed.
        meta_dicts: list[dict[str, Any]] = []
        for m in meta_raw:
            decoded = decode_json_tolerant(m) if isinstance(m, str) and m else m
            meta_dicts.append(decoded if hasattr(decoded, "items") else {})
        buf._metadata_dicts = meta_dicts
        return buf

    def __len__(self) -> int:
        with self._lock:
            return self._n

    @property
    def count(self) -> int:
        """Liczba zarejestrowanych kroków w buforze."""
        with self._lock:
            return self._n

    @property
    def max_step_id(self) -> int:
        """V64: największy step_id w buforze (watermark cyklu snu)."""
        with self._lock:
            return int(self._steps_store[: self._n].max()) if self._n else 0

    @property
    def trajectories(self) -> list[TrajectorySession]:
        """Returns typed ``TrajectorySession`` entries for procedural ``SleepBaker`` consolidation."""
        with self._lock:
            if self._n == 0:
                return []

            session_groups: dict[str, list[tuple[int, str, float, dict[str, Any]]]] = {}
            for sid, step_id, act, rew, meta in zip(self._session_ids, self._steps, self._action_names, self._rewards, self._metadata_dicts, strict=False):
                if sid not in session_groups:
                    session_groups[sid] = []
                session_groups[sid].append((step_id, act, rew, meta))

            result: list[TrajectorySession] = []
            for sid, items in session_groups.items():
                step_ids = [int(it[0]) for it in items]
                actions = [it[1] for it in items]
                steps: list[TrajectoryStep] = []
                real_flags: list[bool] = []
                for s_id, act, _rew, meta in items:
                    meta_d = meta or {}
                    params = meta_d.get("parameters") or {}
                    err = meta_d.get("error")
                    s_ok = bool(meta_d.get("success", True)) if "success" in meta_d else True
                    step = TrajectoryStep(step_id=int(s_id), tool_name=act, parameters=params, error=err, success=s_ok)
                    steps.append(step)
                    if meta_d.get("origin") == "real" and "success" in meta_d:
                        real_flags.append(bool(meta_d["success"]))
                if len(real_flags) == len(items) and real_flags:
                    is_success = all(real_flags) or (real_flags[-1] and (sum(real_flags) / len(real_flags) >= 0.5))
                else:
                    rewards = [it[2] for it in items]
                    if not rewards:
                        is_success = True
                    else:
                        mean_rew = sum(rewards) / len(rewards)
                        total_rew = sum(rewards)
                        last_rew = rewards[-1]
                        is_success = (mean_rew >= 0.0 and last_rew >= 0.0) or total_rew > 0.0
                result.append(
                    TrajectorySession(
                        session_id=sid,
                        steps=tuple(steps),
                        actions=tuple(actions),
                        success=is_success,
                        context="general",
                        step_ids=tuple(step_ids),
                        max_step_id=int(max(step_ids)),
                    )
                )
            return result

    # API:reserved
    def get_session_trajectories(self, session_id: str) -> list[TrajectorySession]:
        """Filtruje trajektorie po identyfikatorze sesji."""
        return [t for t in self.trajectories if t.session_id == session_id]

    def clear(self) -> None:
        with self._lock:
            self._n = 0
            self._refresh_column_views()
            self._session_ids.clear()
            self._cids.clear()
            self._action_names.clear()
            self._metadata_dicts.clear()
            self._latent_array.fill(0.0)
            self._cached_table = None

    def sync_to_default_parquet(self, base_dir: Path | str | None = None) -> bool:
        """V195 (Wymiar IV): Zapisuje zawartość bufora do trwałego pliku Apache Parquet (~/.hermes/atlas/trajectories.parquet)."""
        with self._lock:
            if self._n == 0:
                return False
            if base_dir is None:
                target_path = resolve_atlas_data_root() / "trajectories.parquet"
            else:
                p = Path(base_dir)
                target_path = (p / "trajectories.parquet") if p.is_dir() or not p.suffix else p
            prod_parquet = (resolve_atlas_data_root() / "trajectories.parquet").resolve()
            if target_path.resolve() == prod_parquet:
                pid_file = resolve_default_pid_path()
                owns_prod = False
                if pid_file.exists():
                    try:
                        owns_prod = pid_file.read_text(encoding="utf-8").strip() == str(os.getpid())
                    except OSError:
                        owns_prod = False
                if not owns_prod:
                    return False
            target_path.parent.mkdir(parents=True, exist_ok=True)
            return self.dump_to_parquet(target_path)

    def hydrate_from_default_parquet(self, base_dir: Path | str | None = None) -> bool:
        """V195 (Wymiar IV): Odtwarza zawartość bufora z trwałego pliku Apache Parquet (~/.hermes/atlas/trajectories.parquet)."""
        with self._lock:
            if base_dir is None:
                target_path = resolve_atlas_data_root() / "trajectories.parquet"
            else:
                p = Path(base_dir)
                target_path = (p / "trajectories.parquet") if p.is_dir() or not p.suffix else p
            if not target_path.exists():
                return False
            try:
                loaded = self.load_from_parquet(target_path, state_dim=self.state_dim)
                if loaded and len(loaded) > 0:
                    # R2-2: hydrate kopiuje do prealokowanych store'ów, nie podmienia
                    # tablic — widoki pozostają spójne z `self._n`.
                    n = len(loaded)
                    self._ensure_capacity(n)
                    self._steps_store[:n] = loaded._steps_store[:n]
                    self._timestamps_store[:n] = loaded._timestamps_store[:n]
                    self._mono_ns_store[:n] = loaded._mono_ns_store[:n]
                    self._rewards_store[:n] = loaded._rewards_store[:n]
                    self._uncertainties_store[:n] = loaded._uncertainties_store[:n]
                    self._session_ids = list(loaded._session_ids)
                    self._cids = list(loaded._cids)
                    self._action_names = list(loaded._action_names)
                    self._metadata_dicts = list(loaded._metadata_dicts)
                    self._latent_array[:n] = loaded._latent_array[:n]
                    self._n = n
                    self._refresh_column_views()
                    self._cached_table = None
                    return True
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l1_working", "WARNING", "hydrate_from_default_parquet failed: %s", exc)
            return False





class SubstrateCheckpointStore:
    """Ring 2 POSIX-atomic `.zst` and JSON persistence implementation of `CheckpointStore`."""

    @staticmethod
    def _resolve_target(target_path_or_dir: Any, default_filename: str | None) -> Path:
        if isinstance(target_path_or_dir, (str, Path)) and str(target_path_or_dir).strip():
            p = Path(target_path_or_dir)
            if default_filename and (p.is_dir() or (not p.suffix and not str(p).endswith((".zst", ".json")))):
                return p / default_filename
            return p
        fname = default_filename or "checkpoint.zst"
        return _resolve_root() / fname

    def compress_bytes(self, raw: bytes) -> bytes:
        return _zstd.ZstdCompressor(level=3).compress(raw)

    def decompress_bytes(self, data: bytes) -> bytes:
        return _zstd.ZstdDecompressor().decompress(data)

    def write_atomic_bytes(self, target_path_or_dir: Any, default_filename: str | None, data: bytes) -> bool:
        target = self._resolve_target(target_path_or_dir, default_filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        # R2-2: tmp name unique per process+thread+random token, so parallel
        # writers of the same target can never share or clobber one tmp file.
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            with _open_dir_fd(target.parent) as dir_fd:
                tmp.replace(target)
                os.fsync(dir_fd)
            return True
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            log_event("substrate.checkpoints", "WARNING", "Atomic write failed for %s: %s", target, exc)
            return False
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    def read_bytes(self, target_path_or_dir: Any, default_filename: str | None = None) -> bytes | None:
        target = self._resolve_target(target_path_or_dir, default_filename)
        if target.is_file() and target.stat().st_size > 0:
            try:
                return target.read_bytes()
            except OSError as exc:
                log_event("substrate.checkpoints", "DEBUG", "Read failed for %s: %s", target, exc)
        return None

    def path_is_file(self, path: Any) -> bool:
        if path is None:
            return False
        return Path(path).is_file()

    def save_json_atomic(self, path: Any, payload: dict[str, Any]) -> Path:  # Boundary I/O: atomic JSON persistence
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = _native_json.dumps_str(payload, indent=2, sort_keys=True) + "\n"
        # R2-2: same unique-tmp contract as `write_atomic_bytes`; 6 concurrent
        # writers of one target cannot collide on the staging file.
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            with _open_dir_fd(target.parent) as dir_fd:
                os.replace(tmp, target)
                os.fsync(dir_fd)
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            log_event("substrate.checkpoints", "WARNING", "JSON atomic write failed for %s: %s", target, exc)
            raise
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
        return target

    def load_json_dict(self, path: Any) -> dict[str, Any] | None:  # Boundary I/O: JSON file decoder
        if path is None:
            return None
        p = Path(path)
        if not p.is_file():
            return None
        raw = _native_json.loads(p.read_text(encoding="utf-8"))
        # JSON document boundary: any top-level JSON type is legal, only objects are dicts.
        return raw if isinstance(raw, dict) else None

    def canonical_calibration_path(self) -> Path:
        # V362+ (2026-12-03): artefakt kalibracji jest produktem RUNTIMEowym (autonomiczny
        # refit z telemetrii), nie produktem wyprowadzonym z kodu repo — mieszka w data-dir
        # obok atlas.db / ladybug / qdrant, by przeżyć czyszczenie working tree i wipe repo.
        return resolve_atlas_data_root() / "calibration_artifact.json"


_DEFAULT_CHECKPOINT_STORE = SubstrateCheckpointStore()
_bind_checkpoint_store(_DEFAULT_CHECKPOINT_STORE)


def save_cognitive_control_state(base_dir: Path | str | None, snapshot: CognitiveControlSnapshot) -> bool:
    """Atomically persist one msgpack+Zstd cognitive-control archive at the base-dir root."""
    if base_dir is None or not str(base_dir).strip():
        log_event("substrate.checkpoints", "WARNING", "Cannot save cognitive control state: base_dir is empty")
        return False
    try:
        raw = msgspec.msgpack.encode(snapshot)
        blob = _DEFAULT_CHECKPOINT_STORE.compress_bytes(raw)
        if not _DEFAULT_CHECKPOINT_STORE.write_atomic_bytes(base_dir, _COGNITIVE_CONTROL_STATE_FILENAME, blob):
            log_event("substrate.checkpoints", "WARNING", "Atomic write returned false for cognitive control state")
            return False
        return True
    except Exception as exc:
        log_event("substrate.checkpoints", "WARNING", "Failed to save cognitive control state: %s", exc)
        return False


def load_cognitive_control_state(base_dir: Path | str | None) -> CognitiveControlSnapshot | None:
    """Load a cognitive-control snapshot, degrading corrupt or unsupported archives to None."""
    if base_dir is None or not str(base_dir).strip():
        log_event("substrate.checkpoints", "WARNING", "Cannot load cognitive control state: base_dir is empty")
        return None
    try:
        blob = _DEFAULT_CHECKPOINT_STORE.read_bytes(base_dir, _COGNITIVE_CONTROL_STATE_FILENAME)
        if blob is None:
            return None
        raw = _DEFAULT_CHECKPOINT_STORE.decompress_bytes(blob)
        snapshot = msgspec.msgpack.decode(raw, type=CognitiveControlSnapshot)
    except (_zstd.ZstdError, msgspec.DecodeError, ValueError, TypeError, OSError) as exc:
        log_event("substrate.checkpoints", "WARNING", "Corrupt cognitive control state archive: %s", exc)
        return None
    if snapshot.schema_version != 1:
        log_event(
            "substrate.checkpoints",
            "WARNING",
            "Unsupported cognitive control state schema_version: %s",
            snapshot.schema_version,
        )
        return None
    return snapshot


__all__ = ["CognitiveControlSnapshot", "save_cognitive_control_state", "load_cognitive_control_state"]

