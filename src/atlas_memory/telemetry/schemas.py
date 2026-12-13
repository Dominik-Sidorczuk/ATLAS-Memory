"""Ring 4 (telemetry): Frozen Zero-GC msgspec Telemetry Schemas & Canonical Ownership."""
from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Any

import msgspec

from atlas_memory.spec.constants import CONTROL_SIGNAL_CONSUMERS, OBSERVATIONAL_TELEMETRY_FIELDS
from atlas_memory.spec.models import CognitiveStateSnapshot, TelemetryEventEnvelope

StateSnapshot = CognitiveStateSnapshot


class EventKind(StrEnum):
    RECALL = "recall"
    REMEMBER = "remember"
    WHAT_IF = "what_if"
    SLEEP = "sleep"
    COGNITIVE_PULSE = "cognitive_pulse"
    GRAPH_MUTATION = "graph_mutation"
    TRAJECTORY_INGEST = "trajectory_ingest"
    DELETE = "delete"
    SUBSYSTEM_BOOT = "subsystem_boot"
    SWALLOW = "swallow"
    ERROR = "error"


class OutcomeKind(StrEnum):
    OK = "ok"
    ADMITTED = "admitted"
    SKIPPED = "skipped"
    PERSISTED = "persisted"
    BLOCKED = "blocked"
    CONSOLIDATED = "consolidated"
    INVALID = "invalid"
    ERROR = "error"
    FAILED = "failed"
    SWALLOWED = "swallowed"


class TelemetryRecord(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    """Compact machine record serialized directly to UTF-8 JSONL bytes without str intermediate."""

    kind: str = "agent_metric"
    ts: str = ""
    epoch_s: float = 0.0
    mono_ns: int = 0
    pid: int = 0
    seq_id: int = 0
    cid: str = "root"
    event_id: str = ""
    lifecycle_phase: str = "RUNTIME"
    event: str = ""
    subsystem: str = ""
    outcome: str = ""
    session_id: str = "hermes_default"
    latency_ms: float | None = None
    spans_ms: dict[str, float] | None = None
    state: CognitiveStateSnapshot = msgspec.field(default_factory=CognitiveStateSnapshot)
    fields: dict[str, Any] | None = None


class RecallMetrics(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    query_type: str = ""
    mode: str = "PROSE"
    gate_reason: str = "admitted"
    gate_threshold: float = 0.0
    gate_top_score: float | None = None
    tokens_used: int = 0
    token_budget: int = 1500
    tokens_pruned: int = 0
    knapsack_efficiency: float = 0.0
    winners_cnt: int = 0
    winner_keys: list[str] | None = None
    channel_distribution: dict[str, int] | None = None
    onnx_q_cache_hit: bool = False


class RememberMetrics(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    key: str = ""
    action: str = "persisted"
    conf: float = 1.0
    rev: int = 1
    edges: int = 0
    vector: str = "skipped"
    kv: str = "persisted"
    source: str = "user_explicit"
    blocked_reason: str | None = None


class WhatIfMetrics(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    entity: str = ""
    action: str | None = None
    paths_count: int = 0
    engine: str = "RAM"


class SleepMetrics(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    session_id: str = "hermes_default"
    records_count: int = 0
    pruned_count: int = 0
    sops_count: int = 0


class PulseMetrics(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    epistemic_regime: str = "CRYSTALLIZED"
    epistemic_regime_id: int = 0
    rejected_keys: str | None = None
    n_fields: int | None = None


class SwallowMetrics(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    event: str = "swallow"
    module: str = ""
    key: str = ""
    exc_type: str = "Unknown"
    exc_msg: str = ""
    ts: float = 0.0


class StatsPayload(msgspec.Struct, frozen=True, gc=False, omit_defaults=True, kw_only=True):
    status: str = "ok"
    pid: int = 0
    socket: str = ""
    event_loop_backend: str = "asyncio"
    serving: bool = False
    kv_records: int = 0
    kv_active: int = 0
    free_energy_F: float = 0.0
    epistemic_regime: str = "CRYSTALLIZED"


class CalibrationFieldsRow(msgspec.Struct, gc=False, kw_only=True):
    """Fixed-slot field extractor for `CalibrationScanRow` (zero per-row dict allocation)."""

    gate_threshold: Any = None
    diag_gate_threshold: Any = None
    gate_reason: str | None = None
    gate_top_score: Any = None
    diag_gate_top_score: Any = None
    max_score: Any = None
    query_type: str | None = None
    diag_query_type: str | None = None
    mode: str | None = None


class CalibrationScanRow(msgspec.Struct, gc=False, kw_only=True):
    """Partial zero-copy decode schema for UnifiedArrowRing calibration extraction."""

    event: str = ""
    epoch_s: float = 0.0
    outcome: str = ""
    fields: CalibrationFieldsRow | None = None


class TelemetryScanRow(msgspec.Struct, gc=False, kw_only=True):
    """Partial msgspec schema for streaming window scans when reading external JSONL files."""

    event: str = ""
    outcome: str = ""
    ts: str = ""
    epoch_s: float = 0.0
    session_id: str = ""
    pid: int | str = 0
    latency_ms: float | None = None
    spans_ms: dict[str, float] | None = None
    state: dict[str, Any] | None = None
    fields: dict[str, Any] | None = None


JSON_ENCODER = msgspec.json.Encoder()
CALIBRATION_DECODER = msgspec.json.Decoder(CalibrationScanRow)
TELEMETRY_ROW_DECODER = msgspec.json.Decoder(TelemetryScanRow)
STATS_DICT_DECODER = msgspec.json.Decoder(dict[str, Any])

STATE_NUMERIC_OWNERSHIP_FIELDS: tuple[str, ...] = (
    "ttt_step",
    "ttt_step_energy",
    "ttt_lifetime_energy",
    "jepa_energy",
    "jepa_energy_cosine_dist",
    "jepa_divergence",
    "query_novelty_cosine_dist",
    "f_hier_nats",
    "vicreg_loss",
    "hopfield_energy",
    "effective_rank",
    "free_energy_F",
    "free_energy_nats",
    "cpof_count",
    "cpof_total_cumulative",
    "cpof_cycle_count",
    "cpof_severity",
    "cpof_severity_prob",
    "stiefel_ortho_err",
    "stiefel_evr_gain",
    "hierarchy_coherence_l0_l1",
    "hierarchy_coherence_l1_l2",
    "tau0_delta",
    "tau1_delta",
    "tau2_delta",
    "tau0_norm",
    "tau1_norm",
    "tau2_norm",
    "tau0_sphere_norm",
    "tau1_sphere_norm",
    "tau2_sphere_norm",
    "tau0_barycentric_chord_norm",
    "tau1_barycentric_chord_norm",
    "tau2_barycentric_chord_norm",
    "u_alea_nats",
    "u_epist_nats",
    "u_contra_nats",
)

STATE_METADATA_FIELDS: frozenset[str] = frozenset({
    "epistemic_regime",
    "ttt_step_hash",
    "telemetry_provenance",
})

STATE_TENSOR_FIELDS: frozenset[str] = frozenset(STATE_NUMERIC_OWNERSHIP_FIELDS) | STATE_METADATA_FIELDS

PULSE_KEY_ALIASES: dict[str, str] = {
    "ttt_steps": "ttt_step",
    "step_energy_ewma": "ttt_step_energy",
    "jepa_delta": "jepa_divergence",
}

# V365: canonical span-name bijection with `pipeline.emit_event` (recall/sleep/remember).
# `knapsack_render` was a stale emitter alias - the persisted span is `knapsack`; the four
# missing budgets (onnx_enc, score_bm25, gate, mcts) made real hot-path spans unmeasurable.
SLA_BUDGETS_MS: dict[str, float] = {
    "nlp": 5.0,
    "arbitrate": 15.0,
    "kv_wal": 10.0,
    "usearch_hnsw": 15.0,
    "ladybug_graph": 20.0,
    "cpof_rx": 15.0,
    "query_core": 5.0,
    "onnx_q": 35.0,
    "onnx_enc": 35.0,
    "gather_candidates": 15.0,
    "score_bm25": 8.0,
    "tensor_fuse_cpp23": 5.0,
    "gate": 5.0,
    "mcts": 30.0,
    "knapsack": 10.0,
    "introspection": 100.0,
    "orphan_gc": 50.0,
    "nrem": 500.0,
    "rem1": 500.0,
    "rem2": 500.0,
    "wal": 200.0,
}

NON_DECISION_REASONS: frozenset[str] = frozenset({
    "system_notification",
    "casual_greeting",
    "empty_query",
    "empty_query_hot",
    "continuation_prompt",
    "policy_skip",
    "structural_skip",
    "empty_pool",
})

ADVERSE_OUTCOMES: frozenset[str] = frozenset({
    "blocked",
    "error",
    "invalid",
    "swallowed",
    "rpc_error",
    "rpc_blocked",
    "framing_error",
    "framing_violation",
    "invalid_params",
    "method_not_found",
    "parse_error",
    "validation_error",
    "invalid_request",
    "internal_error",
})

BENIGN_OUTCOMES: frozenset[str] = frozenset({"persisted", "ok", "admitted", "rpc_ok"})


def validate_telemetry_schema_ownership(field_names: Iterable[str]) -> None:
    """Enforces disjoint closed-loop partition of every numeric telemetry field."""
    overlap = set(CONTROL_SIGNAL_CONSUMERS.keys()) & OBSERVATIONAL_TELEMETRY_FIELDS
    if overlap:
        raise ValueError(f"Telemetry ownership overlap between control and observational: {sorted(overlap)}")
    known = set(CONTROL_SIGNAL_CONSUMERS.keys()) | OBSERVATIONAL_TELEMETRY_FIELDS
    unknown = sorted(set(field_names) - known)
    if unknown:
        raise ValueError(f"Unclassified numeric telemetry fields without ownership: {unknown}")


_validate_telemetry_schema_ownership = validate_telemetry_schema_ownership

validate_telemetry_schema_ownership(STATE_NUMERIC_OWNERSHIP_FIELDS)

__all__ = [
    "ADVERSE_OUTCOMES",
    "BENIGN_OUTCOMES",
    "CALIBRATION_DECODER",
    "CalibrationFieldsRow",
    "CalibrationScanRow",
    "CognitiveStateSnapshot",
    "EventKind",
    "JSON_ENCODER",
    "NON_DECISION_REASONS",
    "OutcomeKind",
    "PULSE_KEY_ALIASES",
    "PulseMetrics",
    "RecallMetrics",
    "RememberMetrics",
    "SLA_BUDGETS_MS",
    "STATS_DICT_DECODER",
    "STATE_METADATA_FIELDS",
    "STATE_NUMERIC_OWNERSHIP_FIELDS",
    "STATE_TENSOR_FIELDS",
    "SleepMetrics",
    "StateSnapshot",
    "StatsPayload",
    "SwallowMetrics",
    "TELEMETRY_ROW_DECODER",
    "TelemetryEventEnvelope",
    "TelemetryRecord",
    "TelemetryScanRow",
    "WhatIfMetrics",
    "_validate_telemetry_schema_ownership",
    "validate_telemetry_schema_ownership",
]
