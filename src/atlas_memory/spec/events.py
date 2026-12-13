"""Ring 0 (spec): Pure Typed Telemetry Event Contracts & Canonical SoA Table Specs.

Contains ONLY pure stdlib (`uuid`, `typing`) + `msgspec` structs, enum maps,
and canonical Arrow column specifications. Zero I/O, zero logging, zero NumPy/Arrow.
"""
from __future__ import annotations

import uuid
from typing import Any, TypeAlias

import msgspec

ColumnSpec: TypeAlias = tuple[str, str, Any]

LIFECYCLE_PHASE_IDS: dict[str, int] = {"BOOT": 0, "RUNTIME": 1, "SLEEP": 2}
REGIME_IDS: dict[str, int] = {
    "COLD_IDLE": 0,
    "CRYSTALLIZED": 1,
    "EXPLORING": 2,
    "CRITICAL_PLASTICITY": 3,
}
EVENT_KIND_IDS: dict[str, int] = {
    "unknown": 0,
    "recall": 1,
    "remember": 2,
    "sleep": 3,
    "cognitive_pulse": 4,
    "what_if": 5,
    "graph_mutation": 6,
    "delete": 7,
    "subsystem_boot": 8,
    "swallow": 9,
    "error": 10,
    "trajectory_ingest": 11,
    "commit_observation": 12,
}
OUTCOME_IDS: dict[str, int] = {
    "unknown": 0,
    "ok": 1,
    "admitted": 2,
    "skipped": 3,
    "persisted": 4,
    "blocked": 5,
    "consolidated": 6,
    "invalid": 7,
    "error": 8,
    "failed": 9,
    "swallowed": 10,
}
DECISION_IDS: dict[str, int] = {
    "UNKNOWN": 0,
    "ADMIT": 1,
    "ABSTAIN_UNKNOWN": 2,
    "CONFLICT_ESCALATE": 3,
    "DEFER": 4,
}
QUERY_TYPE_IDS: dict[str, int] = {"unknown": 0, "prose": 1, "symbolic": 2}
VOC_REGIME_IDS: dict[str, int] = {
    "unknown": 0,
    "SYSTEM_1": 1,
    "SYSTEM_2": 2,
    "ABSTAIN": 3,
    "ROUTINE_FAST": 1,
    "MODERATE_SEARCH": 2,
    "DEEP_COUNTERFACTUAL": 3,
}
SOURCE_IDS: dict[str, int] = {
    "unknown": 0,
    "user_explicit": 1,
    "agent_inference": 2,
    "shadow_inference": 3,
    "mnemosyne_ingest": 4,
    "sleep_baking": 5,
    "system": 6,
}


def _invert_enum_map(mapping: dict[str, int]) -> dict[int, str]:
    out: dict[int, str] = {}
    for key, val in mapping.items():
        out.setdefault(val, key)
    return out


# T2 (Native Columnar Vectorization): deterministic closed-set log-level codes.
# Index == u8 code stored in module_events.level; names lowercase, no gaps.
LEVEL_NAMES: tuple[str, ...] = ("debug", "info", "warning", "error", "critical")
LEVEL_CODES: dict[str, int] = {name: code for code, name in enumerate(LEVEL_NAMES)}
LEVEL_FALLBACK_CODE: int = LEVEL_CODES["info"]

# T2: closed-set RPC status codes for ops_rpc.status (ok/error dominate; u8).
RPC_STATUS_NAMES: tuple[str, ...] = ("ok", "error", "timeout", "unknown")
RPC_STATUS_CODES: dict[str, int] = {name: code for code, name in enumerate(RPC_STATUS_NAMES)}
RPC_STATUS_FALLBACK_CODE: int = RPC_STATUS_CODES["unknown"]

LIFECYCLE_PHASE_NAMES: dict[int, str] = _invert_enum_map(LIFECYCLE_PHASE_IDS)
REGIME_NAMES: dict[int, str] = _invert_enum_map(REGIME_IDS)
EVENT_KIND_NAMES: dict[int, str] = _invert_enum_map(EVENT_KIND_IDS)
OUTCOME_NAMES: dict[int, str] = _invert_enum_map(OUTCOME_IDS)
DECISION_NAMES: dict[int, str] = _invert_enum_map(DECISION_IDS)
QUERY_TYPE_NAMES: dict[int, str] = _invert_enum_map(QUERY_TYPE_IDS)
VOC_REGIME_NAMES: dict[int, str] = _invert_enum_map(VOC_REGIME_IDS)
SOURCE_NAMES: dict[int, str] = _invert_enum_map(SOURCE_IDS)


def make_eid() -> str:
    """Returns a fresh 8-hex-character event ID."""
    return uuid.uuid4().hex[:8]


def make_cid() -> str:
    """Returns a fresh 8-hex-character correlation ID."""
    return uuid.uuid4().hex[:8]


class RequestContext(msgspec.Struct, frozen=True, gc=False):
    """Per-request correlation context propagated across rings via contextvars."""

    cid: str = "00000000"
    session_id: str = "hermes_default"
    mono_ns: int = 0


class WriteSpans(msgspec.Struct, frozen=True, gc=False):
    """Sub-millisecond span decomposition for write transactions."""

    span_nlp_ms: float = 0.0
    span_arbitrate_ms: float = 0.0
    span_onnx_enc_ms: float = 0.0
    span_kv_wal_ms: float = 0.0
    span_usearch_ms: float = 0.0
    span_ladybug_ms: float = 0.0
    span_cpof_ms: float = 0.0


class RecallSpans(msgspec.Struct, frozen=True, gc=False):
    """Sub-millisecond span decomposition for retrieval transactions."""

    span_onnx_q_ms: float = 0.0
    span_gather_ms: float = 0.0
    span_bm25_ms: float = 0.0
    span_fuse_ms: float = 0.0
    span_gate_ms: float = 0.0
    span_mcts_ms: float = 0.0
    span_knapsack_ms: float = 0.0


class SleepSpans(msgspec.Struct, frozen=True, gc=False):
    """Sub-millisecond span decomposition for sleep consolidation cycles."""

    span_introspection_ms: float = 0.0
    span_nrem_ms: float = 0.0
    span_rem1_ms: float = 0.0
    span_rem2_ms: float = 0.0
    span_orphan_gc_ms: float = 0.0
    span_wal_ms: float = 0.0


class WriteEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for write/remember/delete/graph-mutation ops."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "cognition.write_pipeline"
    event_kind: str = "remember"
    outcome: str = "persisted"
    source: str = "user_explicit"
    key: str = ""
    subject: str = ""
    predicate: str = "state_value"
    object_preview: str = ""
    action: str = "persisted"
    conf: float = 1.0
    revision: int = 1
    edges_added: int = 0
    unpromoted_tokens: int = 0
    vector_indexed: bool = False
    kv_persisted: bool = True
    audit_verified: bool = False
    audit_hash: str = ""
    blocked_reason: str = ""
    smt_unsat_triggered: int = 0
    smt_unsat_core_len: int = 0
    graph_mutation_latency_ms: float = 0.0
    oed_entropy_reduction: float = 0.0
    oed_frontier_closed: int = 0
    latency_ms: float = 0.0
    spans: WriteSpans = WriteSpans()
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "ops_write"


class RecallEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for retrieval/prefetch/recall ops."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "cognition.read_pipeline"
    outcome: str = "admitted"
    decision: str = "ADMIT"
    mode: str = "PROSE"
    latency_ms: float = 0.0
    spans: RecallSpans = RecallSpans()
    ch_kv: int = 0
    ch_vec: int = 0
    ch_graph: int = 0
    ch_hot: int = 0
    gate_threshold: float = 0.0
    gate_top_score: float = -1.0
    tokens_used: int = 0
    token_budget: int = 1500
    tokens_pruned: int = 0
    winners_cnt: int = 0
    winners_preview: str = ""
    onnx_q_cache_hit: bool = False
    shannon_entropy_bits: float = 0.0
    snr_ratio: float = 0.0
    lemma_coverage: float = 0.0
    coherence_score: float = 0.0
    mcts_simulations: int = 0
    mcts_max_depth: int = 0
    mcts_latency_us: float = 0.0
    expected_free_energy_G: float = 0.0
    hazard_cost: float = 0.0
    voc_regime: str = "unknown"
    query_type: str = "unknown"
    gate_reason: str = ""
    attrib_dense: float = 0.0
    attrib_bm25: float = 0.0
    attrib_ppr: float = 0.0
    attrib_jepa: float = 0.0
    attrib_ttt: float = 0.0
    attrib_cpof_penalty: float = 0.0
    attrib_synergy: float = 0.0
    what_if_latency_ms: float = 0.0
    do_calculus_confounding_shift: float = 0.0
    do_calculus_ate: float = 0.0
    counterfactual_s3_shift: float = 0.0
    cpof_severity_prob: float | None = None
    u_alea_nats: float | None = None
    u_epist_nats: float | None = None
    u_contra_nats: float | None = None
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "ops_recall"


class System2Event(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for System-2 counterfactual what-if planning ops."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "runtime.rpc_handlers"
    outcome: str = "admitted"
    decision: str = "ADMIT"
    entity: str = ""
    action: str = ""
    engine: str = "RAM"
    paths_count: int = 0
    top_outcome: str = ""
    latency_ms: float = 0.0
    mcts_simulations: int = 0
    mcts_max_depth: int = 0
    mcts_latency_us: float = 0.0
    expected_free_energy_G: float = 0.0
    hazard_cost: float = 0.0
    what_if_latency_ms: float = 0.0
    do_calculus_confounding_shift: float = 0.0
    do_calculus_ate: float = 0.0
    counterfactual_s3_shift: float = 0.0
    cpof_severity_prob: float | None = None
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "ops_system2"


class SleepEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for offline sleep consolidation cycles."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "cognition.sleep_pipeline"
    outcome: str = "consolidated"
    trigger_source: str = "sleep_cycle"
    latency_ms: float = 0.0
    spans: SleepSpans = SleepSpans()
    replay_episodes_n: int = 0
    replay_mean_G: float = 0.0
    replay_mean_mcts_us: float = 0.0
    notears_edges: int = 0
    notears_confounders: int = 0
    notears_h: float = 0.0
    notears_status: str = "unknown"
    mala_iterations: int = 0
    mala_converged: bool = False
    mala_acceptance_rate: float = 0.0
    coh_l0_l1_before: float = 0.0
    coh_l0_l1_after: float = 0.0
    coh_l1_l2_before: float = 0.0
    coh_l1_l2_after: float = 0.0
    lie_jepa_pairs: int = 0
    lie_jepa_mean_cos: float = 0.0
    lie_jepa_delta_cos: float = 0.0
    bary_coh_l0_l1_before: float = 0.0
    bary_coh_l0_l1_after: float = 0.0
    bary_coh_l1_l2_before: float = 0.0
    bary_coh_l1_l2_after: float = 0.0
    gw_topology_drift: float = 0.0
    sops_total_active: int = 0
    sops_newly_baked: int = 0
    gmm_k_selected: int = 0
    gmm_thresh_low: float = 0.0
    gmm_thresh_high: float = 0.0
    latent_confounders_cnt: int = 0
    records_analyzed: int = 0
    records_consolidated: int = 0
    records_pruned: int = 0
    mdl_schemas_baked: int = 0
    mala_temp_scale: float = 1.0
    mcd_outlier_frac: float = 0.0
    replay_top_k: int = 0
    mdl_bits_saved: float = 0.0
    mdl_episodes_compressed: int = 0
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "ops_sleep"


class StateTickEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for cognitive dynamical state pulses."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "cognition"
    lifecycle_phase: str = "RUNTIME"
    event_kind: str = "cognitive_pulse"
    regime: str = "COLD_IDLE"
    ttt_step: int = 0
    ttt_step_energy: float = 0.0
    ttt_lifetime_energy: float = 0.0
    jepa_cosine_dist: float = 0.0
    jepa_divergence: float = 0.0
    query_novelty_dist: float = 0.0
    f_hier_nats: float = 0.0
    vicreg_loss: float = 0.0
    hopfield_energy: float = 0.0
    effective_rank: float = 1.0
    free_energy_nats: float = 0.0
    cpof_count: int = 0
    cpof_severity_prob: float = 0.0
    stiefel_ortho_err: float = 0.0
    stiefel_evr_gain: float = 0.0
    coh_l0_l1: float = 0.0
    coh_l1_l2: float = 0.0
    tau0_delta: float = 0.0
    tau1_delta: float = 0.0
    tau2_delta: float = 0.0
    tau0_chord: float = 0.0
    tau1_chord: float = 0.0
    tau2_chord: float = 0.0
    u_alea_nats: float = 0.0
    u_epist_nats: float = 0.0
    u_contra_nats: float = 0.0
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "state_ticks"


class DiagnosticNote(msgspec.Struct, frozen=True, gc=False):
    """Structured Ring 0/1 diagnostic note replacing warnings.warn in pure math modules."""

    code: str
    severity: str = "warning"
    detail: str = ""


class RpcEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for UDS/JSON-RPC dispatch ops."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "runtime.rpc"
    method: str = ""
    status: str = "ok"
    outcome: str = "ok"
    latency_ms: float = 0.0
    sig: str = ""
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "ops_rpc"


class ModuleEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for module-level operational milestones."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "cognition"
    level: str = "info"
    tag: str = "COG:EVENT"
    event_kind: str = "module_event"
    outcome: str = "ok"
    detail: str = ""
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "module_events"


class DiagnosticEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for structured math/substrate diagnostic warnings."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "hermes_default"
    subsystem: str = "math"
    code: str = ""
    severity: str = "warning"
    outcome: str = "warning"
    detail: str = ""
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "module_events"


class LifecycleEvent(msgspec.Struct, frozen=True, gc=False):
    """Typed single-source event for runtime boot/shutdown lifecycle milestones."""

    eid: str
    cid: str
    pid: int = 0
    session_id: str = "boot"
    subsystem: str = "runtime.boot_dag"
    level: str = "info"
    component: str = ""
    tier: str = ""
    status: str = "READY"
    outcome: str = "ok"
    duration_ms: float = 0.0
    detail: str = ""
    error: str = ""
    mono_ns: int = 0
    epoch_s: float = 0.0
    table_name: str = "module_events"


EventStruct: TypeAlias = (
    WriteEvent
    | RecallEvent
    | System2Event
    | SleepEvent
    | StateTickEvent
    | LifecycleEvent
    | RpcEvent
    | ModuleEvent
    | DiagnosticEvent
)


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    if fv == fv and (fv - fv) == 0.0:
        return fv
    return default


def _pick_span(spans_ms: dict[str, float] | None, *keys: str) -> float:
    if not spans_ms:
        return 0.0
    for key in keys:
        if key in spans_ms:
            return _finite_float(spans_ms[key], 0.0)
    return 0.0


def write_spans_from_dict(spans_ms: dict[str, float] | None) -> WriteSpans:
    """Converts a PhaseSpanTracker or flat spans dictionary into `WriteSpans`."""
    return WriteSpans(
        span_nlp_ms=_pick_span(spans_ms, "span_nlp_ms", "nlp", "nlp_eav"),
        span_arbitrate_ms=_pick_span(spans_ms, "span_arbitrate_ms", "arbitrate"),
        span_onnx_enc_ms=_pick_span(spans_ms, "span_onnx_enc_ms", "onnx_enc"),
        span_kv_wal_ms=_pick_span(spans_ms, "span_kv_wal_ms", "kv_wal"),
        span_usearch_ms=_pick_span(spans_ms, "span_usearch_ms", "usearch_hnsw", "usearch_vec"),
        span_ladybug_ms=_pick_span(spans_ms, "span_ladybug_ms", "ladybug_graph"),
        span_cpof_ms=_pick_span(spans_ms, "span_cpof_ms", "cpof_rx"),
    )


def recall_spans_from_dict(spans_ms: dict[str, float] | None) -> RecallSpans:
    """Converts a PhaseSpanTracker or flat spans dictionary into `RecallSpans`."""
    return RecallSpans(
        span_onnx_q_ms=_pick_span(spans_ms, "span_onnx_q_ms", "onnx_q"),
        span_gather_ms=_pick_span(spans_ms, "span_gather_ms", "gather_candidates"),
        span_bm25_ms=_pick_span(spans_ms, "span_bm25_ms", "score_bm25"),
        span_fuse_ms=_pick_span(spans_ms, "span_fuse_ms", "tensor_fuse_cpp23", "fuse"),
        span_gate_ms=_pick_span(spans_ms, "span_gate_ms", "gate_diag", "gate"),
        span_mcts_ms=_pick_span(spans_ms, "span_mcts_ms", "mcts_plan", "mcts"),
        span_knapsack_ms=_pick_span(
            spans_ms, "span_knapsack_ms", "knapsack", "knapsack_render", "assemble_select"
        ),
    )


def sleep_spans_from_dict(spans_ms: dict[str, float] | None) -> SleepSpans:
    """Converts a PhaseSpanTracker or flat spans dictionary into `SleepSpans`."""
    if spans_ms is not None and "span_rem2_ms" in spans_ms and spans_ms["span_rem2_ms"] is not None:
        rem2_ms = _pick_span(spans_ms, "span_rem2_ms")
    else:
        rem2_ms = (
            _pick_span(spans_ms, "rem2_procedural")
            + _pick_span(spans_ms, "rem2_anchor")
            + _pick_span(spans_ms, "rem2")
        )
    return SleepSpans(
        span_introspection_ms=_pick_span(spans_ms, "span_introspection_ms", "introspection"),
        span_nrem_ms=_pick_span(spans_ms, "span_nrem_ms", "nrem"),
        span_rem1_ms=_pick_span(spans_ms, "span_rem1_ms", "rem1"),
        span_rem2_ms=rem2_ms,
        span_orphan_gc_ms=_pick_span(spans_ms, "span_orphan_gc_ms", "orphan_gc"),
        span_wal_ms=_pick_span(spans_ms, "span_wal_ms", "wal"),
    )


STATE_TICK_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("cid", "u64", 0),
    ("eid", "str", ""),
    ("cid_hex", "str", "00000000"),
    ("mono_ns", "i64", 0),
    ("epoch_s", "f64", 0.0),
    ("lifecycle_phase", "u8", 1),
    ("event_kind", "u8", 0),
    ("regime_id", "u8", 0),
    ("ttt_step", "i32", 0),
    ("ttt_step_energy", "f32", 0.0),
    ("ttt_lifetime_energy", "f32", 0.0),
    ("jepa_cosine_dist", "f32", 0.0),
    ("jepa_divergence", "f32", 0.0),
    ("query_novelty_dist", "f32", 0.0),
    ("f_hier_nats", "f32", 0.0),
    ("vicreg_loss", "f32", 0.0),
    ("hopfield_energy", "f32", 0.0),
    ("effective_rank", "f32", 1.0),
    ("free_energy_nats", "f32", 0.0),
    ("cpof_count", "i32", 0),
    ("cpof_severity_prob", "f32", 0.0),
    ("stiefel_ortho_err", "f64", 0.0),
    ("stiefel_evr_gain", "f32", 0.0),
    ("coh_l0_l1", "f32", 0.0),
    ("coh_l1_l2", "f32", 0.0),
    ("tau0_delta", "f32", 0.0),
    ("tau1_delta", "f32", 0.0),
    ("tau2_delta", "f32", 0.0),
    ("tau0_chord", "f32", 0.0),
    ("tau1_chord", "f32", 0.0),
    ("tau2_chord", "f32", 0.0),
    ("u_alea_nats", "f32", 0.0),
    ("u_epist_nats", "f32", 0.0),
    ("u_contra_nats", "f32", 0.0),
)

OPS_RECALL_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("eid", "str", ""),
    ("cid", "str", "00000000"),
    ("epoch_s", "f64", 0.0),
    ("session_id", "dict_str", "hermes_default"),
    ("outcome", "u8", 0),
    ("decision", "u8", 0),
    ("latency_ms", "f32", 0.0),
    ("span_onnx_q_ms", "f32", 0.0),
    ("span_gather_ms", "f32", 0.0),
    ("span_bm25_ms", "f32", 0.0),
    ("span_fuse_ms", "f32", 0.0),
    ("span_gate_ms", "f32", 0.0),
    ("span_mcts_ms", "f32", 0.0),
    ("span_knapsack_ms", "f32", 0.0),
    ("ch_kv", "i32", 0),
    ("ch_vec", "i32", 0),
    ("ch_graph", "i32", 0),
    ("ch_hot", "i32", 0),
    ("gate_threshold", "f32", 0.0),
    ("gate_top_score", "f32", -1.0),
    ("tokens_used", "i32", 0),
    ("token_budget", "i32", 1500),
    ("tokens_pruned", "i32", 0),
    ("winners_cnt", "i32", 0),
    ("onnx_q_cache_hit", "bool", False),
    ("shannon_entropy_bits", "f32", 0.0),
    ("snr_ratio", "f32", 0.0),
    ("lemma_coverage", "f32", 0.0),
    ("coherence_score", "f32", 0.0),
    ("mcts_simulations", "i32", 0),
    ("mcts_max_depth", "i32", 0),
    ("mcts_latency_us", "f32", 0.0),
    ("expected_free_energy_G", "f32", 0.0),
    ("hazard_cost", "f32", 0.0),
    ("voc_regime", "u8", 0),
    ("query_type", "u8", 0),
    ("gate_reason", "dict_str", ""),
    ("attrib_dense", "f32", 0.0),
    ("attrib_bm25", "f32", 0.0),
    ("attrib_ppr", "f32", 0.0),
    ("attrib_jepa", "f32", 0.0),
    ("attrib_ttt", "f32", 0.0),
    ("attrib_cpof_penalty", "f32", 0.0),
    ("attrib_synergy", "f32", 0.0),
    ("what_if_latency_ms", "f32", 0.0),
    ("do_calculus_confounding_shift", "f32", 0.0),
    ("do_calculus_ate", "f32", 0.0),
    ("counterfactual_s3_shift", "f32", 0.0),
)

OPS_WRITE_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("eid", "str", ""),
    ("cid", "str", "00000000"),
    ("epoch_s", "f64", 0.0),
    ("session_id", "dict_str", "hermes_default"),
    ("event_kind", "u8", 2),
    ("outcome", "u8", 0),
    ("source", "u8", 1),
    ("latency_ms", "f32", 0.0),
    ("span_nlp_ms", "f32", 0.0),
    ("span_arbitrate_ms", "f32", 0.0),
    ("span_onnx_enc_ms", "f32", 0.0),
    ("span_kv_wal_ms", "f32", 0.0),
    ("span_usearch_ms", "f32", 0.0),
    ("span_ladybug_ms", "f32", 0.0),
    ("span_cpof_ms", "f32", 0.0),
    ("conf", "f32", 1.0),
    ("edges_added", "i32", 0),
    ("unpromoted_tokens", "i32", 0),
    ("vector_indexed", "bool", False),
    ("kv_persisted", "bool", True),
    ("audit_verified", "bool", False),
    ("smt_unsat_triggered", "u8", 0),
    ("smt_unsat_core_len", "u16", 0),
    ("graph_mutation_latency_ms", "f32", 0.0),
    ("oed_entropy_reduction", "f32", 0.0),
    ("oed_frontier_closed", "u16", 0),
)

OPS_SLEEP_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("eid", "str", ""),
    ("cid", "str", "00000000"),
    ("epoch_s", "f64", 0.0),
    ("trigger_source", "dict_str", "manual"),
    ("latency_ms", "f32", 0.0),
    ("span_introspection_ms", "f32", 0.0),
    ("span_nrem_ms", "f32", 0.0),
    ("span_rem1_ms", "f32", 0.0),
    ("span_rem2_ms", "f32", 0.0),
    ("span_orphan_gc_ms", "f32", 0.0),
    ("span_wal_ms", "f32", 0.0),
    ("replay_episodes_n", "i32", 0),
    ("replay_mean_G", "f32", 0.0),
    ("replay_mean_mcts_us", "f32", 0.0),
    ("notears_edges", "i32", 0),
    ("notears_confounders", "i32", 0),
    ("notears_h", "f64", 0.0),
    ("notears_status", "dict_str", "unknown"),
    ("mala_iterations", "i32", 0),
    ("mala_converged", "bool", False),
    ("mala_acceptance_rate", "f32", 0.0),
    ("coh_l0_l1_before", "f32", 0.0),
    ("coh_l0_l1_after", "f32", 0.0),
    ("coh_l1_l2_before", "f32", 0.0),
    ("coh_l1_l2_after", "f32", 0.0),
    ("lie_jepa_pairs", "i32", 0),
    ("lie_jepa_mean_cos", "f32", 0.0),
    ("lie_jepa_delta_cos", "f32", 0.0),
    ("bary_coh_l0_l1_before", "f32", 0.0),
    ("bary_coh_l0_l1_after", "f32", 0.0),
    ("bary_coh_l1_l2_before", "f32", 0.0),
    ("bary_coh_l1_l2_after", "f32", 0.0),
    ("gw_topology_drift", "f32", 0.0),
    ("sops_total_active", "i32", 0),
    ("sops_newly_baked", "i32", 0),
    ("gmm_k_selected", "u8", 0),
    ("gmm_thresh_low", "f32", 0.0),
    ("gmm_thresh_high", "f32", 0.0),
    ("latent_confounders_cnt", "u16", 0),
    ("records_analyzed", "u32", 0),
    ("records_consolidated", "u32", 0),
    ("records_pruned", "u32", 0),
    ("mdl_schemas_baked", "u32", 0),
    ("mala_temp_scale", "f32", 1.0),
    ("mcd_outlier_frac", "f32", 0.0),
    ("replay_top_k", "u16", 0),
    ("mdl_bits_saved", "f32", 0.0),
    ("mdl_episodes_compressed", "u32", 0),
)

OPS_SYSTEM2_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("eid", "str", ""),
    ("cid", "str", "00000000"),
    ("epoch_s", "f64", 0.0),
    ("session_id", "dict_str", "hermes_default"),
    ("outcome", "u8", 0),
    ("decision", "u8", 0),
    ("latency_ms", "f32", 0.0),
    ("mcts_simulations", "i32", 0),
    ("mcts_max_depth", "i32", 0),
    ("mcts_latency_us", "f32", 0.0),
    ("expected_free_energy_G", "f32", 0.0),
    ("hazard_cost", "f32", 0.0),
    ("what_if_latency_ms", "f32", 0.0),
    ("do_calculus_confounding_shift", "f32", 0.0),
    ("do_calculus_ate", "f32", 0.0),
    ("counterfactual_s3_shift", "f32", 0.0),
)

OPS_RPC_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("eid", "utf8", ""),
    ("cid", "utf8", "00000000"),
    ("mono_ns", "i64", 0),
    ("epoch_s", "f64", 0.0),
    ("session_id", "utf8", "hermes_default"),
    ("subsystem", "u16", 0),
    ("method", "u16", 0),
    ("status", "u8", RPC_STATUS_CODES["ok"]),
    ("outcome", "u8", 1),
    ("latency_ms", "f32", 0.0),
    ("sig", "utf8", ""),
)

MODULE_EVENTS_SPEC: tuple[ColumnSpec, ...] = (
    ("seq_id", "i64", 0),
    ("pid", "i32", 0),
    ("eid", "utf8", ""),
    ("cid", "utf8", "00000000"),
    ("mono_ns", "i64", 0),
    ("epoch_s", "f64", 0.0),
    ("session_id", "utf8", "hermes_default"),
    ("subsystem", "u16", 0),
    ("level", "u8", LEVEL_CODES["info"]),
    ("tag", "u16", 0),
    ("event_kind", "u16", 0),
    ("outcome", "u8", 1),
    ("duration_ms", "f32", 0.0),
    ("detail", "utf8", ""),
)

TABLE_SPECS: dict[str, tuple[ColumnSpec, ...]] = {
    "state_ticks": STATE_TICK_SPEC,
    "ops_recall": OPS_RECALL_SPEC,
    "ops_system2": OPS_SYSTEM2_SPEC,
    "ops_write": OPS_WRITE_SPEC,
    "ops_sleep": OPS_SLEEP_SPEC,
    "ops_rpc": OPS_RPC_SPEC,
    "module_events": MODULE_EVENTS_SPEC,
}
