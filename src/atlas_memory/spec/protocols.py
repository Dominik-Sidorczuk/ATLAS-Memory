"""Ring 0 (spec): Pure Dependency-Inversion Protocols & Telemetry/Calibration DI Bindings.

Defines all storage/provider contracts plus `TelemetrySink` and `CalibrationSource` protocols,
allowing Rings 1–3 to emit telemetry or request PAVA calibration pairs without ever importing
Ring 4 (`telemetry/`) or Ring 5 (`runtime/`).
"""
from __future__ import annotations

import contextlib
import contextvars
import time
import uuid
import zlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol, runtime_checkable

from atlas_memory.spec.bus import CausalEdge, ConfidenceUpdate, WriteCommand, WriteReceipt
from atlas_memory.spec.contracts import SourceTrustRecord
from atlas_memory.spec.events import RequestContext, make_cid
from atlas_memory.spec.paths import resolve_atlas_data_root

_CALL_ID: contextvars.ContextVar[str] = contextvars.ContextVar("atlas_call_id", default="00000000")
_SESSION_ID: contextvars.ContextVar[str] = contextvars.ContextVar("atlas_session_id", default="")
_REQUEST_CTX: contextvars.ContextVar[RequestContext | None] = contextvars.ContextVar(
    "atlas_request_context", default=None
)


def begin_call() -> contextvars.Token[str]:
    return _CALL_ID.set(uuid.uuid4().hex[:8])


def end_call(token: contextvars.Token[str]) -> None:
    _CALL_ID.reset(token)


def set_current_session_id(session_id: str | None) -> contextvars.Token[str] | None:
    val = str(session_id or "").strip()
    if not val:
        return None
    return _SESSION_ID.set(val)


def reset_current_session_id(token: contextvars.Token[str] | None) -> None:
    if token is not None:
        _SESSION_ID.reset(token)


def current_session_id() -> str:
    return _SESSION_ID.get()


def current_request_context() -> RequestContext:
    """Returns active `RequestContext` or a synthetic snapshot from current contextvars."""
    ctx = _REQUEST_CTX.get()
    if ctx is not None:
        return ctx
    return RequestContext(
        cid=_CALL_ID.get(),
        session_id=_SESSION_ID.get() or "hermes_default",
        mono_ns=0,
    )


@contextlib.contextmanager
def request_context_scope(
    session_id: str | None = None,
    cid: str | None = None,
) -> Iterator[RequestContext]:
    """Binds a fresh or explicit `RequestContext`, `_CALL_ID`, and optional `_SESSION_ID` for the scope."""
    eff_cid = str(cid or "").strip() or make_cid()
    sid_clean = str(session_id or "").strip()
    eff_sid = sid_clean or _SESSION_ID.get() or "hermes_default"
    ctx = RequestContext(cid=eff_cid, session_id=eff_sid, mono_ns=time.monotonic_ns())
    cid_tok = _CALL_ID.set(eff_cid)
    sid_tok = _SESSION_ID.set(sid_clean) if sid_clean else None
    ctx_tok = _REQUEST_CTX.set(ctx)
    try:
        yield ctx
    finally:
        _REQUEST_CTX.reset(ctx_tok)
        if sid_tok is not None:
            _SESSION_ID.reset(sid_tok)
        _CALL_ID.reset(cid_tok)


class PhaseSpanTracker:
    """Microsecond waterfall span decomposition tracker."""

    __slots__ = ("_start_ns", "_spans_ns", "_current_span", "_span_start_ns")

    def __init__(self) -> None:
        self._start_ns: int = time.monotonic_ns()
        self._spans_ns: dict[str, int] = {}
        self._current_span: str | None = None
        self._span_start_ns: int = 0

    class _SpanCtx:
        __slots__ = ("_tracker", "_name", "_start_ns")

        def __init__(self, tracker: "PhaseSpanTracker", name: str) -> None:
            self._tracker = tracker
            self._name = name
            self._start_ns = 0

        def __enter__(self) -> "PhaseSpanTracker":
            self._start_ns = time.monotonic_ns()
            return self._tracker

        def __exit__(self, *args: Any) -> None:
            elapsed = max(0, time.monotonic_ns() - self._start_ns)
            self._tracker._spans_ns[self._name] = self._tracker._spans_ns.get(self._name, 0) + elapsed

    def phase(self, name: str) -> "_SpanCtx":
        return self._SpanCtx(self, name)

    def span(self, name: str) -> "_SpanCtx":
        return self._SpanCtx(self, name)

    @property
    def total_elapsed_ms(self) -> float:
        return round(max(0, time.monotonic_ns() - self._start_ns) / 1_000_000.0, 3)

    @property
    def spans_ms(self) -> dict[str, float]:
        return {k: round(v / 1_000_000.0, 3) for k, v in self._spans_ns.items()}

    def format_bar(self) -> str:
        """Formats the microsecond waterfall span bar, e.g. [nlp=1.20|kv=0.30ms]."""
        if not self._spans_ns:
            return "[]"
        items = []
        for k, ns in self._spans_ns.items():
            ms = ns / 1_000_000.0
            val_str = f"{ms:.2f}".rstrip("0").rstrip(".") if ms >= 0.1 else f"{ms:.3f}".rstrip("0").rstrip(".")
            if not val_str:
                val_str = "0"
            items.append(f"{k}={val_str}")
        return "[" + "|".join(items) + "ms]"

    # API:reserved
    def as_ms(self) -> dict[str, float]:
        return self.spans_ms

    @property
    def total_ms(self) -> float:
        return self.total_elapsed_ms


@runtime_checkable
class TelemetrySink(Protocol):
    """Protocol implemented by Ring 4 (`telemetry/ring.py`) and injected by Ring 5 (`runtime/boot.py`)."""

    def log_event(
        self,
        subsystem: str,
        level: str,
        message: str,
        *args: Any,
        fields: dict[str, Any] | None = None,
    ) -> None: ...

    def log_recall(self, *args: Any, **kwargs: Any) -> None: ...
    def log_recall_skip(self, *args: Any, **kwargs: Any) -> None: ...
    def log_remember(self, *args: Any, **kwargs: Any) -> None: ...
    def log_cognitive_pulse(self, *args: Any, **kwargs: Any) -> None: ...
    def log_anneal_result(self, *args: Any, **kwargs: Any) -> None: ...
    def log_saga_transaction(self, *args: Any, **kwargs: Any) -> None: ...
    def log_conflict(self, *args: Any, **kwargs: Any) -> None: ...
    def log_graph_mutation(self, *args: Any, **kwargs: Any) -> None: ...
    def log_active_sensing(self, *args: Any, **kwargs: Any) -> None: ...
    def log_surprise(self, *args: Any, **kwargs: Any) -> None: ...
    def log_cortex_perceive(self, *args: Any, **kwargs: Any) -> None: ...
    def log_cortex_retrieve(self, *args: Any, **kwargs: Any) -> None: ...
    def pulse_coalescing(self, subsystem: str = "substrate.write_tx") -> Any: ...
    def record_swallow(self, module: str, key: str, exc: BaseException | None) -> None: ...
    def emit_metrics_record(self, *args: Any, **kwargs: Any) -> None: ...
    def emit_event(self, event: Any) -> None: ...
    def get_metrics_path(self) -> str: ...


@runtime_checkable
class CalibrationSource(Protocol):
    """Protocol implemented by Ring 4 (`telemetry/ring.py`) for PAVA pair collection without Ring 3 -> Ring 4 import."""

    def read_calibration_pairs(
        self,
        metrics_path: str | None = None,
        *,
        window_s: float = ...,
        tail_bytes: int = ...,
        max_records: int = ...,
    ) -> tuple[list[Any], dict[str, int]]: ...


class _NoopTelemetrySink:
    """Pure Ring 0 standby sink active only until Ring 5 binds `telemetry.ring`."""

    def log_event(self, subsystem: str, level: str, message: str, *args: Any, fields: dict[str, Any] | None = None) -> None:
        return None

    def log_recall(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_recall_skip(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_remember(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_cognitive_pulse(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_anneal_result(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_saga_transaction(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_conflict(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_graph_mutation(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_active_sensing(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_surprise(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_cortex_perceive(self, *args: Any, **kwargs: Any) -> None:
        return None

    def log_cortex_retrieve(self, *args: Any, **kwargs: Any) -> None:
        return None

    def pulse_coalescing(self, subsystem: str = "substrate.write_tx") -> Any:
        return contextlib.nullcontext()

    def record_swallow(self, module: str, key: str, exc: BaseException | None) -> None:
        return None

    def emit_metrics_record(self, *args: Any, **kwargs: Any) -> None:
        return None

    def emit_event(self, event: Any) -> None:
        return None

    def get_metrics_path(self) -> str:
        return ""


_TELEMETRY_SINK: TelemetrySink = _NoopTelemetrySink()
_CALIBRATION_SOURCE: CalibrationSource | None = None
_ACTIVE_SENSING_GETTER: Any | None = None
_ENCODER_PROVIDER: dict[str, Any] = {}


def bind_telemetry_sink(sink: TelemetrySink) -> None:
    """Binds live Ring 4 `TelemetrySink` implementation into Ring 0 DI slot."""
    global _TELEMETRY_SINK
    _TELEMETRY_SINK = sink


def get_telemetry_sink() -> TelemetrySink:
    """Returns currently bound `TelemetrySink`."""
    return _TELEMETRY_SINK


def emit_log_event(
    subsystem: str,
    level: str,
    message: str,
    *args: Any,
    fields: dict[str, Any] | None = None,
) -> None:
    """Forwards diagnostic events to the bound `TelemetrySink` without Ring 4 import."""
    _TELEMETRY_SINK.log_event(subsystem, level, message, *args, fields=fields)


def emit_typed_event(event: Any) -> None:
    """Routes a typed Ring 0 event struct through the bound `TelemetrySink`."""
    _TELEMETRY_SINK.emit_event(event)


def bind_calibration_source(source: CalibrationSource) -> None:
    """Binds live Ring 4 `CalibrationSource` implementation into Ring 0 DI slot."""
    global _CALIBRATION_SOURCE
    _CALIBRATION_SOURCE = source


def get_calibration_source() -> CalibrationSource | None:
    """Returns currently bound `CalibrationSource`, if registered."""
    return _CALIBRATION_SOURCE


def bind_active_sensing_getter(getter: Any) -> None:
    """Binds Ring 3 `get_active_sensing_engine` callable so Ring 1 never imports Ring 3."""
    global _ACTIVE_SENSING_GETTER
    _ACTIVE_SENSING_GETTER = getter


def get_active_sensing_provider() -> Any | None:
    """Returns currently active sensing engine if bound by Ring 3/5."""
    if callable(_ACTIVE_SENSING_GETTER):
        return _ACTIVE_SENSING_GETTER()
    return None


def bind_encoder_provider(
    *,
    shared_onnx: Any | None = None,
    build_encoder: Any | None = None,
    load_vector_backend: Any | None = None,
    fallback_cls: Any | None = None,
) -> None:
    """Binds Ring 2 dense/fallback encoder factories so Ring 1 never imports Ring 2."""
    if shared_onnx is not None:
        _ENCODER_PROVIDER["shared_onnx"] = shared_onnx
    if build_encoder is not None:
        _ENCODER_PROVIDER["build_encoder"] = build_encoder
    if load_vector_backend is not None:
        _ENCODER_PROVIDER["load_vector_backend"] = load_vector_backend
    if fallback_cls is not None:
        _ENCODER_PROVIDER["fallback_cls"] = fallback_cls


def get_encoder_provider() -> dict[str, Any]:
    """Returns bound encoder factories from Ring 2 (`substrate/vector_index.py`)."""
    return _ENCODER_PROVIDER


@runtime_checkable
class CheckpointStore(Protocol):
    """Protocol implemented by Ring 2 (`substrate/checkpoints.py`) for atomic `.zst`/JSON persistence."""

    def compress_bytes(self, raw: bytes) -> bytes: ...
    def decompress_bytes(self, data: bytes) -> bytes: ...
    def write_atomic_bytes(self, target_path_or_dir: Any, default_filename: str | None, data: bytes) -> bool: ...
    def read_bytes(self, target_path_or_dir: Any, default_filename: str | None = None) -> bytes | None: ...
    def path_is_file(self, path: Any) -> bool: ...
    def save_json_atomic(self, path: Any, payload: dict[str, Any]) -> Any: ...
    def load_json_dict(self, path: Any) -> dict[str, Any] | None: ...
    def canonical_calibration_path(self) -> Any: ...


class _StdlibCompressionFallback:
    """In-memory zlib codec used only if Ring 2 CheckpointStore has not yet been bound (zero disk I/O)."""

    def compress_bytes(self, raw: bytes) -> bytes:
        return zlib.compress(raw, level=3)

    def decompress_bytes(self, data: bytes) -> bytes:
        return zlib.decompress(data)

    def write_atomic_bytes(self, target_path_or_dir: Any, default_filename: str | None, data: bytes) -> bool:
        return False

    def read_bytes(self, target_path_or_dir: Any, default_filename: str | None = None) -> bytes | None:
        return None

    def path_is_file(self, path: Any) -> bool:
        return False

    def save_json_atomic(self, path: Any, payload: dict[str, Any]) -> Any:
        raise RuntimeError("CheckpointStore not bound — Ring 2 substrate/checkpoints.py required for disk writes")

    def load_json_dict(self, path: Any) -> dict[str, Any] | None:
        return None

    def canonical_calibration_path(self) -> Any:
        return str(resolve_atlas_data_root() / "calibration_artifact.json")


_CHECKPOINT_STORE: CheckpointStore = _StdlibCompressionFallback()


def bind_checkpoint_store(store: CheckpointStore) -> None:
    """Binds live Ring 2 `CheckpointStore` so Ring 1 stays free of os/pathlib/zstd."""
    global _CHECKPOINT_STORE
    _CHECKPOINT_STORE = store


def get_checkpoint_store() -> CheckpointStore:
    """Returns active `CheckpointStore` (Ring 2 live store or in-memory fallback codec)."""
    return _CHECKPOINT_STORE


_WRITE_HOOKS: dict[str, Any] = {}


def bind_write_hooks(
    *,
    conflict_arbiter_cls: Any | None = None,
    arbitrate_epistemic_conflict: Any | None = None,
    populate_epistemic_envelope: Any | None = None,
    validate_and_normalize_eav: Any | None = None,
) -> None:
    """Binds Ring 3 arbitration/envelope handlers for `substrate/write_path.py` (0 Ring 2 -> Ring 3 import)."""
    if conflict_arbiter_cls is not None:
        _WRITE_HOOKS["conflict_arbiter_cls"] = conflict_arbiter_cls
    if arbitrate_epistemic_conflict is not None:
        _WRITE_HOOKS["arbitrate_epistemic_conflict"] = arbitrate_epistemic_conflict
    if populate_epistemic_envelope is not None:
        _WRITE_HOOKS["populate_epistemic_envelope"] = populate_epistemic_envelope
    if validate_and_normalize_eav is not None:
        _WRITE_HOOKS["validate_and_normalize_eav"] = validate_and_normalize_eav


def get_write_hooks() -> dict[str, Any]:
    """Returns bound Ring 3 write arbitration/envelope callbacks."""
    return _WRITE_HOOKS


_TELEMETRY_PROBES: dict[str, Any] = {}


_CAUSAL_EDGE_TABLE_BUILDER: Any = None
_CAUSAL_EDGE_TABLE_DECODER: Any = None


def bind_causal_edge_arrow_codec(
    *,
    builder: Callable[[Any], Any],
    decoder: Callable[[Any], tuple[CausalEdge, ...]],
) -> None:
    """Binds Ring 2 Arrow codec for ``CausalEdge`` tables without Ring 0/1 importing pyarrow."""
    global _CAUSAL_EDGE_TABLE_BUILDER, _CAUSAL_EDGE_TABLE_DECODER
    _CAUSAL_EDGE_TABLE_BUILDER = builder
    _CAUSAL_EDGE_TABLE_DECODER = decoder


def build_causal_edge_table(edges: Sequence[CausalEdge]) -> Any:
    """Builds a ``CAUSAL_EDGE_ARROW_SCHEMA`` Arrow table via the bound Ring 2 codec."""
    if _CAUSAL_EDGE_TABLE_BUILDER is None:
        raise RuntimeError(
            "causal edge Arrow codec not bound — import atlas_memory.substrate.arrow_causal first"
        )
    return _CAUSAL_EDGE_TABLE_BUILDER(edges)


def decode_causal_edge_table(table: Any) -> tuple[CausalEdge, ...]:
    """Decodes a ``CAUSAL_EDGE_ARROW_SCHEMA`` Arrow table via the bound Ring 2 codec."""
    if _CAUSAL_EDGE_TABLE_DECODER is None:
        raise RuntimeError(
            "causal edge Arrow codec not bound — import atlas_memory.substrate.arrow_causal first"
        )
    return _CAUSAL_EDGE_TABLE_DECODER(table)


def bind_telemetry_probes(**probes: Any) -> None:
    """Binds Ring 1/2/3 stats/boot probes so Ring 4 `telemetry/verifier.py` stays DAG-pure."""
    for key, val in probes.items():
        if val is not None:
            _TELEMETRY_PROBES[key] = val


def get_telemetry_probes() -> dict[str, Any]:
    """Returns bound telemetry & boot-validation probe callables."""
    return _TELEMETRY_PROBES


_ARROW_RING_PROVIDER: Callable[[], Any] | None = None


def bind_arrow_ring_provider(getter: Callable[[], Any] | None) -> None:
    """Binds live `UnifiedArrowRing` provider from Ring 4 for Ring 2/3 zero-copy reads."""
    global _ARROW_RING_PROVIDER
    _ARROW_RING_PROVIDER = getter


def get_arrow_ring() -> Any:
    """Returns bound `UnifiedArrowRing` instance or None before Ring 4 initializes."""
    if _ARROW_RING_PROVIDER is None:
        return None
    return _ARROW_RING_PROVIDER()


@runtime_checkable
class KVStoreProtocol(Protocol):
    """Kontrakt magazynu KV (zgodny z sygnaturami VerifiedKVStore)."""

    def get_sync(self, key: str) -> dict[str, Any] | None: ...
    def set_sync(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "sync_update",
    ) -> str: ...
    def delete_sync(self, key: str) -> bool: ...
    def get_source_trust_sync(self, source_id: str) -> SourceTrustRecord: ...
    async def get_states(self, keys: list[str]) -> dict[str, dict[str, Any]]: ...
    async def filter_existing_keys(self, keys: list[str]) -> set[str]: ...
    def search_candidates_sync(
        self,
        query: str = "",
        limit: int = 100,
        words: list[str] | None = None,
        stems: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]: ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Kontrakt magazynu wektorowego (USearchVectorStore)."""

    async def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.1,
        query_filter: Any | None = None,
        query_vector: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]: ...
    def insert_sync(self, record: Any, upsert_key: str | None = None) -> str: ...


@runtime_checkable
class GraphStoreProtocol(Protocol):
    """Kontrakt grafu przyczynowego (LadybugGraphStore)."""

    async def get_node_relations(self, node_name: str, max_depth: int = 1) -> list[dict[str, Any]]: ...


@runtime_checkable
class DualNodeGraphStoreProtocol(GraphStoreProtocol, Protocol):
    """Kontrakt grafu Dual-Node HippoRAG 2 (Passage + CONTAINS + SYNONYM + rollback)."""

    nx_graph: Any

    def add_passage(self, passage_id: str, source_key: str, text: str, ingest_at: str | None = None) -> None: ...
    def create_entity(self, name: str, entity_type: str = "entity") -> None: ...
    def add_contains(self, passage_id: str, entity_name: str, weight: float = 1.0, persist_to_ladybug: bool = True) -> None: ...
    def add_synonym(self, entity_a: str, entity_b: str, sim: float) -> None: ...
    def rollback_dual_node_record(self, passage_id: str, created_entities: list[str] | None = None) -> None: ...
    def has_passage(self, passage_id: str) -> bool: ...
    def index_dual_node_passage(
        self,
        source_key: str,
        text: str,
        ingest_at: str | None = None,
        gist: str | None = None,
        explicit_entities: list[str] | None = None,
        explicit_synonyms: list[tuple[str, str, float]] | None = None,
        speech_act: str | None = None,
    ) -> int: ...
    def get_dual_node_coverage(self) -> float: ...


@runtime_checkable
class CausalGraphProvider(Protocol):
    """Kontrakt: dostawca przyczynowy eksponujacy widok `graph` (RetroCausalEngine, mocki)."""

    graph: Any


@runtime_checkable
class CausalLatentProvider(Protocol):
    """Kontrakt: dostawca przyczynowy eksponujacy bufor `latent` (RetroCausalEngine, mocki)."""

    latent: Any


@runtime_checkable
class RelationWriterProtocol(Protocol):
    """Kontrakt: graf z choke-pointem `add_relation` (LadybugGraphStore)."""

    def add_relation(
        self,
        subject: str,
        predicate: str,
        obj_val: str = "",
        confidence: float = 1.0,
        **kwargs: Any,
    ) -> Any: ...


@runtime_checkable
class CriticalPathCounterProtocol(Protocol):
    """Kontrakt: magazyn grafu liczacy sciezki krytyczne (LadybugGraphStore)."""

    def count_critical_paths(self) -> int: ...


@runtime_checkable
class GraphRevisionSourceProtocol(Protocol):
    """Kontrakt: magazyn grafu eksponujacy licznik rewizji `_graph_revision` (LadybugGraphStore)."""

    _graph_revision: int


@runtime_checkable
class HotBufferProtocol(Protocol):
    """Kontrakt bufora pamięci roboczej L1."""

    def get_active(self, session_id: str | None = None) -> list[Any]: ...
    def update(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        source_type: str = "user_explicit",
    ) -> Any: ...


@runtime_checkable
class EngineDelegateProtocol(Protocol):
    """Kontrakt delegatow rdzenia (HybridMemoryEngine) dla R3/R5.

    Kazdy czlon istnieje na `cognition/engine.py`: vector_store:134, graph:135, kv:136,
    latent:137, ttt:138, trajectory_buffer:143, write_path:147, hot_buffer:153,
    auditor:154, precision_tensor:161, active_sensing:162, causal_engine:179,
    base_dir:216, procedural_store:232, current_epistemic_regime property:397.
    Zastepuje getattr(engine, "...") w cognition/ i runtime/ (read_pipeline, active_sensing,
    ingest, rpc_sleep, boot).
    """

    kv: Any
    vector_store: Any
    graph: Any
    latent: Any
    ttt: Any
    trajectory_buffer: Any
    write_path: Any
    hot_buffer: Any
    auditor: Any
    precision_tensor: Any
    active_sensing: Any
    causal_engine: Any
    base_dir: Any
    procedural_store: Any
    current_epistemic_regime: str


@runtime_checkable
class DaemonDelegateProtocol(Protocol):
    """Kontrakt delegatow demona UDS (AtlasDaemon) dla R5 sleep/handlers.

    Kazdy czlon istnieje na `runtime/daemon.py`: socket_path:898, engine:900,
    calibration_engine:914, graph_client:915, orchestrator:917, _serving:922,
    hot_buffer:934, causal_engine:990, active_sensing:1003, prefetch_engine:1046,
    write_path:1070, sensing_ctrl:1104, _handlers:1131; dispatch:1842, start:1384,
    stop:1592.
    """

    socket_path: Any
    engine: Any
    calibration_engine: Any
    graph_client: Any
    orchestrator: Any
    _serving: bool
    hot_buffer: Any
    causal_engine: Any
    active_sensing: Any
    prefetch_engine: Any
    write_path: Any
    sensing_ctrl: Any
    _handlers: Any

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def dispatch(self, req_raw: Any) -> Any: ...


@runtime_checkable
class WritePathDelegateProtocol(Protocol):
    """Kontrakt sciezki zapisu (EpistemicWritePath) dla delegatow R3/R5.

    Kazdy czlon istnieje na `substrate/write_path.py`: kv_store:205, graph_store:206,
    hot_buffer:207, conflict_arbiter:209, vector_store:210, causal_engine:213, engine:214;
    set_internal_metadata_sync:341, persist_internal_metadata:573, write:907,
    write_async:1444.
    """

    kv_store: Any
    graph_store: Any
    hot_buffer: Any
    conflict_arbiter: Any
    vector_store: Any
    causal_engine: Any
    engine: Any

    def set_internal_metadata_sync(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "internal_meta",
    ) -> str: ...
    def persist_internal_metadata(
        self,
        key: str,
        value: Any,
        *,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        reason: str = "internal_meta",
    ) -> str | None: ...
    def write_command(
        self,
        command: WriteCommand,
        *,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
    ) -> WriteReceipt: ...
    async def write_command_async(
        self,
        command: WriteCommand,
        *,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
    ) -> WriteReceipt: ...
    def apply_confidence_update(self, update: ConfidenceUpdate) -> WriteReceipt: ...
    async def apply_confidence_update_async(self, update: ConfidenceUpdate) -> WriteReceipt: ...
    def write(
        self,
        key: Any,
        value: Any = None,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        source_type: str | None = None,
        reason: str = "write_path",
        session_id: str | None = None,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
        task_success_boost: float | None = None,
    ) -> WriteReceipt: ...
    async def write_async(
        self,
        key: Any,
        value: Any = None,
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        source_type: str | None = None,
        reason: str = "write_path",
        session_id: str | None = None,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
        task_success_boost: float | None = None,
    ) -> WriteReceipt: ...



class HermesMemoryProviderBase:
    """Klasa bazowa dla providerów pamięci Hermes."""

    def prefetch(self, query: str, session_id: str | None = None, **kwargs: Any) -> Any:
        return {}

    def remember(self, key: str, value: Any, **kwargs: Any) -> Any:
        return {}

    def recall(self, query: str, **kwargs: Any) -> Any:
        return []

    def forget(self, key: str, **kwargs: Any) -> Any:
        return {}

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def handle_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        return "{}"

    def sync(self, **kwargs: Any) -> Any:
        return {}

    def close(self) -> None:
        return None


