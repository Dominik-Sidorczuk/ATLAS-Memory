"""Ring 0 (spec): Canonical Data Models, Telemetry Snapshots, Retrieval SoA & RPC Wire Schemas.

Zero I/O, zero logging handlers, zero upward imports into Rings 1–5.
"""
from __future__ import annotations

import enum
import math
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Any

import msgspec
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, PlainValidator

from atlas_memory.spec.bus import (
    CausalEdge,
    EpistemicStatus,
    ProvenanceGrade,
    as_float32_vector,
    resolve_epistemic_status,
    resolve_provenance_grade,
)
from atlas_memory.spec.constants import UNIT_SPHERE_NORM_TOL
from atlas_memory.spec.paths import resolve_default_pid_path, resolve_default_socket_path
from atlas_memory.spec.protocols import emit_log_event
from atlas_memory.spec.text import (
    EMAIL_PATTERN,
    POLISH_DIACRITICS_TRANS,
    STRICT_EAV_REGEX,
    EAVValidationError,
    check_discourse_garbage_subject,
    decode_json_tolerant,
    is_pii_entity,
    normalize_eav_key,
    sanitize_epistemic_text,
    validate_eav_key_strict,
)


def _validate_causal_edge(value: Any) -> CausalEdge:
    if isinstance(value, CausalEdge):
        return value
    try:
        return msgspec.convert(value, type=CausalEdge)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot build CausalEdge from {type(value).__name__}") from exc


CausalEdgeModel = Annotated[
    CausalEdge,
    PlainValidator(_validate_causal_edge),
    PlainSerializer(msgspec.to_builtins, return_type=dict),
]


def _struct_dump(inst: Any, *, exclude: Any = None, **kwargs: Any) -> dict[str, Any]:
    if hasattr(inst, "__struct_fields__"):
        d: dict[str, Any] = {}
        for f in inst.__struct_fields__:
            val = getattr(inst, f)
            d[f] = [float(x) for x in val.reshape(-1)] if isinstance(val, np.ndarray) else val
    else:
        d = msgspec.to_builtins(inst)
    if exclude:
        for k in exclude:
            d.pop(k, None)
    return d


_dump = _struct_dump


# ==============================================================================
# Epistemic Telemetry Snapshots & Event Envelopes
# ==============================================================================
def _sync_snapshot_alias(primary: float, alias: float, label: str) -> tuple[float, float]:
    if not (math.isfinite(primary) and math.isfinite(alias)):
        raise ValueError(f"Non-finite {label}: primary={primary!r}, alias={alias!r}")
    if primary != 0.0 and alias == 0.0:
        return primary, primary
    if alias != 0.0 and primary == 0.0:
        return alias, alias
    if abs(primary - alias) > 1e-6:
        raise ValueError(f"Conflicting {label}: primary={primary!r} vs alias={alias!r}")
    return primary, alias


class CognitiveStateSnapshot(msgspec.Struct, gc=False, kw_only=True):
    """Kanoniczny, typowo-wymiarowy wektor stanu kognitywnego Heksady AGI."""

    ttt_step: int = 0
    ttt_step_energy: float = 0.0
    ttt_lifetime_energy: float = 0.0
    jepa_energy: float = 0.0
    jepa_energy_cosine_dist: float = 0.0
    jepa_divergence: float = 0.0
    query_novelty_cosine_dist: float = 0.0
    f_hier_nats: float = 0.0
    vicreg_loss: float = 0.0
    hopfield_energy: float = 0.0
    effective_rank: float = 1.0
    free_energy_F: float = 0.0
    free_energy_nats: float = 0.0
    epistemic_regime: str = "CRYSTALLIZED"
    cpof_count: int = 0
    cpof_total_cumulative: int = 0
    cpof_cycle_count: int = 0
    cpof_severity: float = 0.0
    cpof_severity_prob: float = 0.0
    stiefel_ortho_err: float = 0.0
    stiefel_evr_gain: float = 0.0
    hierarchy_coherence_l0_l1: float = 0.0
    hierarchy_coherence_l1_l2: float = 0.0
    tau0_delta: float = 0.0
    tau1_delta: float = 0.0
    tau2_delta: float = 0.0
    tau0_norm: float = 0.0
    tau1_norm: float = 0.0
    tau2_norm: float = 0.0
    tau0_sphere_norm: float = 0.0
    tau1_sphere_norm: float = 0.0
    tau2_sphere_norm: float = 0.0
    tau0_barycentric_chord_norm: float = 0.0
    tau1_barycentric_chord_norm: float = 0.0
    tau2_barycentric_chord_norm: float = 0.0
    u_alea_nats: float = 0.0
    u_epist_nats: float = 0.0
    u_contra_nats: float = 0.0
    ttt_step_hash: str = ""
    telemetry_provenance: str = "uninitialized"

    def __post_init__(self) -> None:
        for fname, val in (
            ("ttt_step", self.ttt_step),
            ("ttt_step_energy", self.ttt_step_energy),
            ("ttt_lifetime_energy", self.ttt_lifetime_energy),
            ("jepa_energy", self.jepa_energy),
            ("jepa_energy_cosine_dist", self.jepa_energy_cosine_dist),
            ("jepa_divergence", self.jepa_divergence),
            ("query_novelty_cosine_dist", self.query_novelty_cosine_dist),
            ("f_hier_nats", self.f_hier_nats),
            ("vicreg_loss", self.vicreg_loss),
            ("hopfield_energy", self.hopfield_energy),
            ("effective_rank", self.effective_rank),
            ("free_energy_F", self.free_energy_F),
            ("free_energy_nats", self.free_energy_nats),
            ("cpof_count", self.cpof_count),
            ("cpof_total_cumulative", self.cpof_total_cumulative),
            ("cpof_cycle_count", self.cpof_cycle_count),
            ("cpof_severity", self.cpof_severity),
            ("cpof_severity_prob", self.cpof_severity_prob),
            ("stiefel_ortho_err", self.stiefel_ortho_err),
            ("stiefel_evr_gain", self.stiefel_evr_gain),
            ("hierarchy_coherence_l0_l1", self.hierarchy_coherence_l0_l1),
            ("hierarchy_coherence_l1_l2", self.hierarchy_coherence_l1_l2),
            ("tau0_delta", self.tau0_delta),
            ("tau1_delta", self.tau1_delta),
            ("tau2_delta", self.tau2_delta),
            ("tau0_norm", self.tau0_norm),
            ("tau1_norm", self.tau1_norm),
            ("tau2_norm", self.tau2_norm),
            ("tau0_sphere_norm", self.tau0_sphere_norm),
            ("tau1_sphere_norm", self.tau1_sphere_norm),
            ("tau2_sphere_norm", self.tau2_sphere_norm),
            ("tau0_barycentric_chord_norm", self.tau0_barycentric_chord_norm),
            ("tau1_barycentric_chord_norm", self.tau1_barycentric_chord_norm),
            ("tau2_barycentric_chord_norm", self.tau2_barycentric_chord_norm),
            ("u_alea_nats", self.u_alea_nats),
            ("u_epist_nats", self.u_epist_nats),
            ("u_contra_nats", self.u_contra_nats),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"CognitiveStateSnapshot.{fname} must be finite numeric, got {val!r}")
        self.jepa_energy, self.jepa_energy_cosine_dist = _sync_snapshot_alias(
            float(self.jepa_energy), float(self.jepa_energy_cosine_dist), "jepa_energy_cosine_dist"
        )
        self.free_energy_F, self.free_energy_nats = _sync_snapshot_alias(
            float(self.free_energy_F), float(self.free_energy_nats), "free_energy_nats"
        )
        self.cpof_severity, self.cpof_severity_prob = _sync_snapshot_alias(
            float(self.cpof_severity), float(self.cpof_severity_prob), "cpof_severity_prob"
        )
        if not (0.0 <= float(self.jepa_energy_cosine_dist) <= 2.0):
            raise ValueError(f"jepa_energy_cosine_dist out of [0, 2]: {self.jepa_energy_cosine_dist!r}")
        if not (0.0 <= float(self.query_novelty_cosine_dist) <= 2.0):
            raise ValueError(f"query_novelty_cosine_dist out of [0, 2]: {self.query_novelty_cosine_dist!r}")
        for chord_name, chord_val in (
            ("tau0_barycentric_chord_norm", self.tau0_barycentric_chord_norm),
            ("tau1_barycentric_chord_norm", self.tau1_barycentric_chord_norm),
            ("tau2_barycentric_chord_norm", self.tau2_barycentric_chord_norm),
        ):
            if not (0.0 <= float(chord_val) <= 1.0):
                raise ValueError(f"{chord_name} out of [0, 1]: {chord_val!r}")
        if float(self.f_hier_nats) < 0.0:
            raise ValueError(f"f_hier_nats must be >= 0.0: {self.f_hier_nats!r}")
        if float(self.vicreg_loss) < 0.0:
            raise ValueError(f"vicreg_loss must be >= 0.0: {self.vicreg_loss!r}")
        if float(self.free_energy_nats) < 0.0:
            raise ValueError(f"free_energy_nats must be >= 0.0: {self.free_energy_nats!r}")
        if not (0.0 <= float(self.cpof_severity_prob) <= 1.0):
            raise ValueError(f"cpof_severity_prob out of [0, 1]: {self.cpof_severity_prob!r}")
        if float(self.ttt_step_energy) < 0.0 or float(self.ttt_lifetime_energy) < 0.0 or float(self.stiefel_ortho_err) < 0.0:
            raise ValueError("Non-negative energy/orthogonality constraint violated on CognitiveStateSnapshot")
        if float(self.u_alea_nats) < 0.0 or float(self.u_epist_nats) < 0.0 or float(self.u_contra_nats) < 0.0:
            raise ValueError("Uncertainty nats must be non-negative on CognitiveStateSnapshot")

    model_dump = _struct_dump

    @classmethod
    def model_validate(cls, data: Any) -> "CognitiveStateSnapshot":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


EpistemicTelemetrySnapshot = CognitiveStateSnapshot


class TelemetryEventEnvelope(msgspec.Struct, gc=False, kw_only=True):
    """Kanoniczny schemat rekordu Telemetry Lakehouse w UnifiedArrowRing."""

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

    model_dump = _struct_dump


# ==============================================================================
# Core Domain Models (Latent, Memory, Consolidation, Procedures)
# ==============================================================================
class TrajectoryStep(msgspec.Struct, gc=False, kw_only=True):
    tool_name: str = "unknown_tool"
    parameters: dict[str, Any] = msgspec.field(default_factory=dict)
    success: bool = True
    error: str | None = None
    step_id: int | None = None

    @property
    def params_pattern(self) -> dict[str, Any]:
        return self.parameters

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "TrajectoryStep":
        if isinstance(data, cls):
            return data
        d = dict(msgspec.to_builtins(data))
        for k in ("tool", "action", "name"):
            if k in d and "tool_name" not in d:
                d["tool_name"] = d.pop(k)
        for k in ("params", "params_pattern"):
            if k in d and "parameters" not in d:
                d["parameters"] = d.pop(k)
        return msgspec.convert(d, type=cls)


class TrajectorySession(msgspec.Struct, frozen=True, gc=False, kw_only=True):
    """Typed trajectory session summary consumed by procedural SleepBaker & counterfactual replay."""

    session_id: str = "default"
    steps: tuple[TrajectoryStep, ...] = ()
    actions: tuple[str, ...] = ()
    success: bool = True
    context: str = "general"
    step_ids: tuple[int, ...] = ()
    max_step_id: int = 0


class SurpriseEpisode(msgspec.Struct, frozen=True, gc=False, kw_only=True):
    """Typed counterfactual surprise episode selected for DREAM MCTS replay."""

    action: str = "inspect"
    entity: str = ""
    reward: float = 0.0
    uncertainty: float = 0.0
    actual_cost: float = 0.0
    prediction_error: float = 0.0
    pain_score: float = 0.0
    success: bool = True


class LatentState(msgspec.Struct, gc=False, kw_only=True):
    """Latent cognitive state carrying a C-contiguous float32 ``np.ndarray`` vector."""

    vector: Any
    dimension: int
    step_index: int = 0
    timestamp: float = msgspec.field(default_factory=time.time)
    energy_score: float = 0.0
    energy_cosine_dist: float = 0.0
    f_hier_nats: float = 0.0
    vicreg_loss: float = 0.0
    enforce_unit_sphere: bool = False
    context_tags: list[str] = msgspec.field(default_factory=list)

    def __post_init__(self) -> None:
        ts_val = float(self.timestamp)
        if not math.isfinite(ts_val) or ts_val < 0.0:
            raise ValueError(f"LatentState.timestamp must be finite >= 0.0s, got {self.timestamp!r}")
        e_score = float(self.energy_score)
        e_cos = float(self.energy_cosine_dist)
        if not (math.isfinite(e_score) and math.isfinite(e_cos)):
            raise ValueError(f"LatentState energy must be finite, got score={e_score!r}, cosine_dist={e_cos!r}")
        if e_score != 0.0 and e_cos == 0.0:
            self.energy_cosine_dist = e_score
        elif e_cos != 0.0 and e_score == 0.0:
            self.energy_score = e_cos
        elif abs(e_score - e_cos) > 1e-6:
            raise ValueError(f"Conflicting energy_score={e_score} and energy_cosine_dist={e_cos}")
        if not (0.0 <= float(self.energy_cosine_dist) <= 2.0):
            raise ValueError(f"LatentState.energy_cosine_dist out of [0, 2]: {self.energy_cosine_dist!r}")
        f_nats = float(self.f_hier_nats)
        v_loss = float(self.vicreg_loss)
        if not math.isfinite(f_nats) or f_nats < 0.0:
            raise ValueError(f"LatentState.f_hier_nats must be finite >= 0.0, got {self.f_hier_nats!r}")
        if not math.isfinite(v_loss) or v_loss < 0.0:
            raise ValueError(f"LatentState.vicreg_loss must be finite >= 0.0, got {self.vicreg_loss!r}")
        vec = as_float32_vector([] if self.vector is None else self.vector).reshape(-1)
        if self.dimension > 0 and vec.shape[0] != int(self.dimension):
            raise ValueError(f"LatentState vector length {vec.shape[0]} != dimension {self.dimension}")
        if vec.size and not bool(np.all(np.isfinite(vec))):
            raise ValueError("Non-finite element in LatentState.vector")
        if self.enforce_unit_sphere:
            if vec.size == 0:
                raise ValueError("LatentState.vector cannot be empty when enforce_unit_sphere=True")
            norm = float(np.linalg.norm(vec.astype(np.float64)))
            if not math.isfinite(norm) or abs(norm - 1.0) > UNIT_SPHERE_NORM_TOL:
                raise ValueError(
                    f"LatentState.vector violates unit hypersphere norm 1 +/- {UNIT_SPHERE_NORM_TOL}: {norm}"
                )
        self.vector = vec

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "LatentState":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class ActionPlan(msgspec.Struct, gc=False, kw_only=True):
    name: str
    action_type: str | None = None
    parameters: dict[str, Any] = msgspec.field(default_factory=dict)
    latent_projection: list[float] | None = None
    action_encoding: str | None = None

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "ActionPlan":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class PredictedTransition(msgspec.Struct, gc=False, kw_only=True):
    previous_state: LatentState
    action: ActionPlan
    predicted_state: LatentState
    simulated_reward: float = 0.0
    uncertainty: float = 0.0

    def __post_init__(self) -> None:
        rew = float(self.simulated_reward)
        unc = float(self.uncertainty)
        if not math.isfinite(rew):
            raise ValueError(f"PredictedTransition.simulated_reward must be finite, got {self.simulated_reward!r}")
        if not math.isfinite(unc) or unc < 0.0 or unc > 1.0:
            raise ValueError(f"PredictedTransition.uncertainty must be in [0, 1], got {self.uncertainty!r}")

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "PredictedTransition":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class ConsolidationStats(msgspec.Struct, gc=False, kw_only=True):
    records_analyzed: int = 0
    duplicates_merged: int = 0
    conflicts_resolved: int = 0
    orphaned_nodes_gc: int = 0
    decayed_pruned_records: int = 0
    pruned_stale_facts: int = 0
    compacted_episodes: int = 0
    baked_procedures: int = 0
    proposed_skills: list[str] = msgspec.field(default_factory=list)
    duration_ms: float = 0.0
    status: str = "ok"
    consolidated_records: int = 0
    facts_superseded: int = 0
    candidates_scanned: int = 0
    pairs_found: int = 0
    clusters: int = 0
    gc_pruned: int = 0
    garbage_tombstoned: int = 0
    roots_blocked: int = 0
    orthogonal_slots_blocked: int = 0
    edges_wired: int = 0
    skipped_no_vectors: int = 0
    truncated_by_batch_cap: bool = False
    notes: list[str] = msgspec.field(default_factory=list)
    declarative_pairs_found: int = 0
    declarative_clusters: int = 0
    declarative_roots_blocked: int = 0
    declarative_orthogonal_slots_blocked: int = 0
    declarative_edges_wired: int = 0
    declarative_gc_pruned: int = 0
    anneal_status: str = "skipped"
    anneal_target: str = "Root"
    counterfactual_lessons_count: int = 0
    mdl_bits_saved: float = 0.0
    anneal_iterations: int = 0
    anneal_updated_edges: int = 0
    anneal_converged: bool = False
    anneal_duration_ms: float = 0.0
    mdl_consolidated: int = 0
    mdl_pruned: int = 0
    mdl_compression_ratio: float = 0.0
    mdl_schemas_baked: int = 0
    mdl_episodes_compressed: int = 0

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "ConsolidationStats":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


DeclarativeConsolidationStats = ConsolidationStats


class HotBufferEntry(msgspec.Struct, gc=False, kw_only=True):
    key: str
    value: Any
    confidence: float = 1.0
    source_type: str = "user_explicit"
    timestamp: float = msgspec.field(default_factory=time.time)
    is_superseded: bool = False
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "HotBufferEntry":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class VectorHit(msgspec.Struct, gc=False, kw_only=True):
    """Typed boundary record returned by vector index searches (zero-glue Parse-at-Boundary)."""

    id: str = ""
    key: str = ""
    kv_key: str = ""
    upsert_key: str = ""
    text: str = ""
    score: float = 0.0
    confidence: float = 1.0
    timestamp: float = 0.0
    session_id: str = ""
    epistemic_status: str = "active"
    is_superseded: bool = False
    vector_tombstone_pending: bool = False
    source_type: str = "user_explicit"
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    vector: Any = None
    via_dense: bool = True
    via_sparse: bool = False
    sparse_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return msgspec.structs.asdict(self)


class KVStateRow(msgspec.Struct, gc=False, kw_only=True):
    """Typed `state_variables` row for the JSON-RPC serialization boundary only.

    Field provenance: `substrate/state_repo.py::row_to_state_dict` (state_repo.py:923-1036)
    builds exactly these keys from the column set of the canonical SELECT
    (state_repo.py:1143: key, value, confidence, timestamp, metadata, value_hash, falsifier,
    reach, derivation_envelope, epistemic_status). `is_superseded` / `tampered` are derived
    flags set at state_repo.py:993-1026; the trailing optional fields are metadata payload
    keys promoted by state_repo.py:1028-1035 (session_id is written into metadata at
    state_repo.py:1013-1015, never as a top-level store key). `updated_at` is NOT part of a
    KV row - it belongs to SourceTrustRecord / L0 counters (state_repo.py:823, 1497).
    """

    key: str
    value: Any = None
    confidence: float = 1.0
    timestamp: float = 0.0
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    value_hash: str | None = None
    tampered: bool = False
    falsifier: str | None = None
    reach: str | None = None
    derivation_envelope: dict[str, Any] | None = None
    epistemic_status: str = "active"
    is_superseded: bool = False
    # Metadata-promoted payload keys (state_repo.py:1028-1035).
    importance_score: float | None = None
    access_count: int | None = None
    last_accessed: float | None = None
    speech_act: str | None = None
    canonical_entity_id: str | None = None
    source_type: str | None = None
    is_state_variable: bool | None = None
    source_session_id: str | None = None
    session_id: str | None = None
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    claim_source: str | None = None
    raw_confidence: float | None = None
    calibrated_confidence: float | None = None
    provenance_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain dict only at the JSON-RPC serialization boundary."""
        return msgspec.structs.asdict(self)

    @classmethod
    def from_state_dict(cls, data: Any) -> "KVStateRow":
        """Parse a repository state dict into the typed row (boundary parse, one direction)."""
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class GraphHit(msgspec.Struct, gc=False, kw_only=True):
    """Typed boundary record returned by graph/PPR retrieval channels."""

    key: str = ""
    subject: str = ""
    predicate: str = "related_to"
    object: str = ""
    score: float = 0.0
    confidence: float = 1.0
    timestamp: float = 0.0
    session_id: str = ""
    epistemic_status: str = "active"
    source_type: str = "graph"
    cpof_severity: float = 0.0
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return msgspec.structs.asdict(self)


class _CounterMetric:
    def __init__(self, name: str, on_inc: Any = None) -> None:
        self.name = name
        self.value: int = 0
        self._on_inc = on_inc
        self._lock = threading.Lock()

    def inc(self, amount: int = 1) -> int:
        with self._lock:
            self.value += int(amount)
            val = self.value
        if self._on_inc is not None:
            self._on_inc(self.name, int(amount))
        return val


class _MetricsRegistry:
    def __init__(self) -> None:
        self._counters: dict[str, _CounterMetric] = {}
        self.on_inc_hook: Any = None
        self._lock = threading.Lock()

    def counter(self, name: str) -> _CounterMetric:
        with self._lock:
            c = self._counters.get(name)
            if c is None:
                c = _CounterMetric(name, on_inc=lambda n, a: self.on_inc_hook(n, a) if self.on_inc_hook else None)
                self._counters[name] = c
            return c

    def get(self, name: str) -> int:
        with self._lock:
            c = self._counters.get(name)
            return c.value if c is not None else 0

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()


metrics = _MetricsRegistry()


class RetrievalRecord(msgspec.Struct, gc=False, kw_only=True):
    subject: str
    predicate: str = "state"
    object: str = ""
    confidence: float = 1.0
    source_type: str = "user_explicit"
    score: float = 1.0
    is_state_variable: bool = False
    is_superseded: bool = False
    timestamp: float = msgspec.field(default_factory=time.time)
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "RetrievalRecord":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class RetrievalContext(msgspec.Struct, gc=False, kw_only=True):
    query: str
    session_id: str | None = None
    records: list[RetrievalRecord] = msgspec.field(default_factory=list)
    count: int = 0
    skipped: bool = False
    latency_ms: float = 0.0
    cache_hit: bool = False
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "RetrievalContext":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class MCTSPlanResult(msgspec.Struct, gc=False, kw_only=True):
    optimal_policy_actions: list[str] = msgspec.field(default_factory=list)
    expected_free_energy_G: float = 0.0
    pragmatic_risk: float = 0.0
    hazard_cost: float = 0.0
    epistemic_info_gain: float = 0.0
    root_action_distribution: list[float] = msgspec.field(default_factory=list)
    tree_simulations: int = 0
    tree_max_depth: int = 0
    mcts_latency_us: float = 0.0
    epistemic_foraging_target: str | None = None
    action_hazard_map: dict[str, float] = msgspec.field(default_factory=dict)
    lie_rollout_used: bool = False

    model_dump = _dump

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimal_policy_actions": list(self.optimal_policy_actions),
            "expected_free_energy_G": float(self.expected_free_energy_G),
            "pragmatic_risk": float(self.pragmatic_risk),
            "hazard_cost": float(self.hazard_cost),
            "epistemic_info_gain": float(self.epistemic_info_gain),
            "root_action_distribution": [float(x) for x in self.root_action_distribution],
            "tree_simulations": int(self.tree_simulations),
            "tree_max_depth": int(self.tree_max_depth),
            "mcts_latency_us": float(self.mcts_latency_us),
            "epistemic_foraging_target": self.epistemic_foraging_target,
            "action_hazard_map": dict(self.action_hazard_map),
            "lie_rollout_used": bool(self.lie_rollout_used),
        }

    @classmethod
    def model_validate(cls, data: Any) -> "MCTSPlanResult":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


HERMES_DEFAULT_SESSION: str = "hermes_default"
HERMES_GLOBAL_SESSION: str = "global"


class SpeechAct(str, enum.Enum):
    CONVERSATIONAL_TURN = "conversational_turn"
    EPISTEMIC_ASSERTION = "epistemic_assertion"


SHADOW_PROMOTION_ACTIONS: tuple[str, ...] = ("promote", "accept_conflict")
SHADOW_PROMOTION_PENDING: str = "pending_arbitration"
SHADOW_PROMOTION_ARBITRATED: str = "arbitration_promoted"

_DECLARATIVE_NAMESPACE_PREFIXES: tuple[str, ...] = (
    "hermes:memory_md:",
    "hermes:user_md:",
    "hermes:stated_memory:",
    "memory_md:",
    "user_md:",
    "stated_memory:",
    "episode:",
)


def _is_declarative_namespace(raw_subject: str) -> bool:
    if not raw_subject:
        return False
    s = str(raw_subject).strip().lower()
    return any(s.startswith(prefix) for prefix in _DECLARATIVE_NAMESPACE_PREFIXES)


def classify_speech_act(subject: Any, predicate: Any, object_value: Any) -> SpeechAct:
    if _is_declarative_namespace(str(subject or "")):
        return SpeechAct.EPISTEMIC_ASSERTION
    raw = str(subject or "").strip()
    if raw:
        try:
            if check_discourse_garbage_subject(raw):
                return SpeechAct.CONVERSATIONAL_TURN
        except (KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            emit_log_event("spec.models", "DEBUG", "[SWALLOW:discourse-barrier-probe-failed] %r", exc)
    return SpeechAct.EPISTEMIC_ASSERTION


def state_variable_authority(record: "MemoryRecord") -> bool:
    try:
        if not record.is_state_variable:
            return False
        st_src = record.source_type
        st_val = st_src.value if isinstance(st_src, EpistemicSource) else str(st_src or "")
        if st_val == EpistemicSource.SHADOW_INFERENCE.value:
            promo = str((record.metadata or {}).get("shadow_promotion", ""))
            return promo == SHADOW_PROMOTION_ARBITRATED
        return True
    except (AttributeError, TypeError, ValueError, KeyError) as exc:
        emit_log_event("spec.models", "DEBUG", "state_variable_authority check fallback: %s", exc)
        return False


def clamp_conf(val: Any, *, allow_out_of_range: bool = False) -> float:
    """Validate and clamp an epistemic confidence in [0.0, 1.0].

    Rejects None, booleans, non-numeric values, and non-finite floats (NaN/Inf).
    Out-of-range values fail loud unless ``allow_out_of_range=True`` (which emits
    an audit warning log for internal arithmetic updates before clamping).
    """
    if val is None or isinstance(val, bool):
        raise ValueError(f"confidence must be a finite number in [0.0, 1.0], got {val!r}")
    try:
        raw = float(val)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"confidence must be numeric, got {val!r}") from exc
    if not math.isfinite(raw):
        raise ValueError(f"confidence must be finite, got {val!r}")
    if raw < 0.0 or raw > 1.0:
        if not allow_out_of_range:
            raise ValueError(f"confidence out of [0.0, 1.0] range: {raw!r}")
        emit_log_event(
            "spec.models",
            "WARNING",
            "audit_confidence_clamped: out-of-range value %r clamped to [0.0, 1.0]",
            raw,
        )
        return max(0.0, min(1.0, raw))
    return raw


def first_non_none(*vals: Any) -> Any:
    """Return the first value that is not None (preserving 0.0 and False)."""
    for v in vals:
        if v is not None:
            return v
    return None


MISSING_CONFIDENCE_DEFAULT: float = 0.5
MISSING_SOP_SUCCESS_RATE: float = 0.5
VERACITY_CONFIDENCE_MAP: dict[str, float] = {
    "unknown": 0.35,
    "inferred": 0.55,
    "stated": 0.70,
    "tool": 0.85,
    "observed": 0.90,
    "verified": 0.95,
    "user_explicit": 0.85,
}


def resolve_confidence(val: Any, *, default: float = MISSING_CONFIDENCE_DEFAULT) -> float:
    """Resolve an optional confidence strictly: None -> default, 0.0 preserved, bad input fails loud."""
    if val is None:
        return clamp_conf(default)
    return clamp_conf(val)


def resolve_veracity_confidence(val: Any, *, default: float = MISSING_CONFIDENCE_DEFAULT) -> float:
    """Resolve numeric confidence or canonical veracity label strictly; unknown non-numeric strings fail loud."""
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in VERACITY_CONFIDENCE_MAP:
            return VERACITY_CONFIDENCE_MAP[norm]
        return resolve_confidence(norm, default=default)
    return resolve_confidence(val, default=default)


def resolve_score(val: Any, *, default: float = 0.5, unit_interval: bool = False) -> float:
    """Resolve an optional numeric score/weight strictly: None -> default, 0.0 preserved."""
    if unit_interval:
        return resolve_confidence(val, default=default)
    if val is None:
        return float(default)
    if isinstance(val, bool):
        raise ValueError(f"score must be finite numeric, got bool {val!r}")
    try:
        out = float(val)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"score must be numeric, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"score must be finite, got {val!r}")
    return out


def contradiction_falsifier(subject: str, predicate: str, confidence: float) -> str:
    conf = clamp_conf(confidence)
    op = ">=" if float(f"{conf:.2f}") >= 1.0 else ">"
    return f"contradictory_observation({subject}, {predicate}) with conf {op} {conf:.2f}"


class EpistemicSource(str, enum.Enum):
    USER_EXPLICIT = "user_explicit"
    TOOL_OUTPUT = "tool_output"
    AGENT_INFERENCE = "agent_inference"
    MNEMOSYNE_INGEST = "mnemosyne_ingest"
    SHADOW_INFERENCE = "shadow_inference"
    EXTERNAL_DOC = "external_doc"
    SENSOR_OBSERVATION = "sensor_observation"
    CRDT_SYNC = "crdt_sync"
    HOT_BUFFER = "hot_buffer"


_TRUST_TOKEN_SPLIT = ("_", "-", ":", ".", "/", " ")


def _trust_tokens(raw: str) -> set[str]:
    norm = raw
    for sep in _TRUST_TOKEN_SPLIT:
        norm = norm.replace(sep, " ")
    return {tok for tok in norm.split() if tok}


class TrustTier(str, enum.Enum):
    USER = "user"
    VERIFIED = "verified"
    TOOL = "tool"
    AGENT = "agent"
    EXTERNAL = "external"
    UNKNOWN = "unknown"

    @classmethod
    def classify(cls, trust_raw: Any, source_raw: Any = None) -> "TrustTier":
        t = str(trust_raw or "").strip().lower()
        s = str(source_raw or "").strip().lower()
        t_toks = _trust_tokens(t)
        s_toks = _trust_tokens(s)
        if "tool" in t or "tool" in s or bool((t_toks | s_toks) & {"mcp", "bash", "shell", "plugin", "function"}):
            return cls.TOOL
        if (
            any(m in t or m in s for m in ("external", "untrusted", "web", "crawl", "scrape", "http"))
            or bool((t_toks | s_toks) & {"doc", "document", "file", "third_party"})
        ):
            return cls.EXTERNAL
        if (
            any(m in t or m in s for m in ("agent", "infer", "llm", "shadow", "assistant", "system"))
            or "model" in (t_toks | s_toks)
        ):
            return cls.AGENT
        if t in {"verified", "verified_user", "user_verified"}:
            return cls.VERIFIED
        if t in {"user", "user_explicit", "human", "manual", "explicit_user"}:
            return cls.USER
        if s in {"user", "user_explicit", "human", "manual", "explicit_user"} and t in {"", "unknown", "none", "default"}:
            return cls.USER
        return cls.UNKNOWN

    def to_epistemic_source(self) -> EpistemicSource:
        if self in (TrustTier.USER, TrustTier.VERIFIED):
            return EpistemicSource.USER_EXPLICIT
        if self is TrustTier.TOOL:
            return EpistemicSource.TOOL_OUTPUT
        if self is TrustTier.AGENT:
            return EpistemicSource.AGENT_INFERENCE
        return EpistemicSource.EXTERNAL_DOC


class ActionRiskClass(str, enum.Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    CRITICAL = "CRITICAL"


class MemoryRecord(msgspec.Struct, gc=False, kw_only=True):
    subject: str
    predicate: str
    object: str = ""
    value: str = ""
    confidence: float = 1.0
    timestamp: float = msgspec.field(default_factory=time.time)
    is_state_variable: bool = False
    speech_act: SpeechAct = SpeechAct.EPISTEMIC_ASSERTION
    source_type: str = "user_explicit"
    importance_score: float = 0.5
    access_count: int = 0
    last_accessed: float = msgspec.field(default_factory=time.time)
    canonical_entity_id: str | None = None
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    vector: Any = None
    source_session_id: str | None = None
    falsifier: str | None = None
    reach: str | None = None
    derivation_envelope: dict[str, Any] | None = None
    epistemic_status: str = "active"
    claim_source: str | None = None
    raw_confidence: float | None = None
    key: str | None = None

    def __post_init__(self) -> None:
        if not self.object and self.value:
            self.object = self.value
        elif not self.value and self.object:
            self.value = self.object
        if not self.key:
            self.key = self.triple_key
        if self.subject:
            self.subject = sanitize_epistemic_text(self.subject)
        if self.predicate:
            self.predicate = sanitize_epistemic_text(self.predicate)
        if self.object:
            self.object = sanitize_epistemic_text(self.object)
        if self.value:
            self.value = self.object

    @classmethod
    def model_validate(cls, data: Any) -> "MemoryRecord":
        if isinstance(data, cls):
            return data
        d = dict(msgspec.to_builtins(data))
        if "object" not in d:
            for k in ("value", "content", "val", "target"):
                if k in d:
                    d["object"] = d[k]
                    break
        return msgspec.convert(d, type=cls)

    model_dump = _struct_dump

    @property
    def effective_subject(self) -> str:
        return self.canonical_entity_id or self.subject

    @property
    def triple_key(self) -> str:
        return f"{self.effective_subject}:{self.predicate}"

    @property
    def full_key(self) -> str:
        return f"{self.effective_subject}:{self.predicate}:{self.object}"

    @staticmethod
    def _extract_row_spo(row: dict[str, Any], meta: dict[str, Any]) -> tuple[str, str, str, str]:
        key = str(row.get("key") or "")
        subject = row.get("subject") or meta.get("subject")
        predicate = row.get("predicate") or meta.get("predicate")
        obj = row.get("object") if row.get("object") is not None else meta.get("object")
        if obj is None and "value" in row:
            obj = row["value"]
        if not subject:
            if ":" in key:
                parts = key.split(":", 1)
                subject, predicate = parts[0], (predicate or parts[1])
            else:
                subject = key or "unknown"
        return key, str(subject), str(predicate or "state_value"), str(obj or "")

    @classmethod
    def from_kv_row(cls, row: dict[str, Any]) -> "MemoryRecord":
        raw_meta = row.get("metadata") or {}
        if isinstance(raw_meta, str):
            try:
                meta = decode_json_tolerant(raw_meta)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                emit_log_event("spec.models", "DEBUG", "from_kv_row metadata parse failed: %s", exc)
                meta = {}
        else:
            meta = dict(raw_meta)
        key, subject, predicate, obj = cls._extract_row_spo(row, meta)
        confidence = float(row["confidence"] if row.get("confidence") is not None else meta.get("confidence", 1.0))
        timestamp = float(row["timestamp"] if row.get("timestamp") is not None else meta.get("timestamp", time.time()))
        is_state_var = bool(row["is_state_variable"] if "is_state_variable" in row else meta.get("is_state_variable", False))
        speech_act = row.get("speech_act") or meta.get("speech_act") or SpeechAct.EPISTEMIC_ASSERTION
        if isinstance(speech_act, str):
            try:
                speech_act = SpeechAct(speech_act)
            except ValueError:
                speech_act = SpeechAct.EPISTEMIC_ASSERTION
        source_type = row.get("source_type") or meta.get("source_type") or EpistemicSource.USER_EXPLICIT
        if isinstance(source_type, str):
            try:
                source_type = EpistemicSource(source_type)
            except ValueError:
                source_type = EpistemicSource.USER_EXPLICIT
        importance_score = float(row["importance_score"] if row.get("importance_score") is not None else meta.get("importance_score", 0.5))
        access_count = int(row["access_count"] if row.get("access_count") is not None else meta.get("access_count", 0))
        last_accessed = float(row["last_accessed"] if row.get("last_accessed") is not None else meta.get("last_accessed", timestamp))
        canonical_id = row.get("canonical_entity_id") or meta.get("canonical_entity_id")
        vector = row.get("vector") or meta.get("vector")
        source_sess = row.get("source_session_id") or meta.get("source_session_id") or meta.get("session_id")
        falsifier = row.get("falsifier") or meta.get("falsifier")
        reach = row.get("reach") or meta.get("reach")
        deriv_env = row.get("derivation_envelope") or meta.get("derivation_envelope")
        if isinstance(deriv_env, str):
            try:
                deriv_env = decode_json_tolerant(deriv_env)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                emit_log_event("spec.models", "DEBUG", "from_kv_row derivation_envelope parse failed: %s", exc)
                deriv_env = None
        epistemic_status = row.get("epistemic_status") or meta.get("epistemic_status") or "active"
        if epistemic_status not in ("active", "suspended", "superseded"):
            epistemic_status = "active"
        clean_meta = {
            k: v for k, v in meta.items()
            if k not in (
                "subject", "predicate", "object", "confidence", "timestamp",
                "is_state_variable", "speech_act", "source_type", "importance_score",
                "access_count", "last_accessed", "canonical_entity_id", "vector",
                "source_session_id", "session_id", "falsifier", "reach",
                "derivation_envelope", "epistemic_status", "value_hash",
            )
        }
        return cls(
            key=key if key else None, subject=str(subject), predicate=str(predicate), object=str(obj),
            confidence=confidence, timestamp=timestamp, is_state_variable=is_state_var,
            speech_act=speech_act, source_type=source_type, importance_score=importance_score,
            access_count=access_count, last_accessed=last_accessed, canonical_entity_id=canonical_id,
            metadata=clean_meta, vector=vector, source_session_id=source_sess,
            falsifier=falsifier, reach=reach, derivation_envelope=deriv_env, epistemic_status=epistemic_status,
        )

    @classmethod
    def from_beam_row(cls, item: dict[str, Any], fallback_query: str = "") -> "MemoryRecord":
        content = str(item.get("content") or "").strip()
        try:
            importance = float(item.get("importance") if item.get("importance") is not None else 0.5)
        except (TypeError, ValueError):
            importance = 0.5
        try:
            score = float(item.get("score") if item.get("score") is not None else importance)
        except (TypeError, ValueError):
            score = importance
        src = str(item.get("source") or "conversation")
        trust = str(item.get("trust_tier") or item.get("trust") or "unknown")
        ts_val = item.get("timestamp")
        if isinstance(ts_val, (int, float)):
            timestamp = float(ts_val)
        elif isinstance(ts_val, str) and ts_val:
            try:
                timestamp = datetime.fromisoformat(ts_val.replace("Z", "+00:00")).timestamp()
            except (ValueError, TypeError, OSError) as exc:
                emit_log_event("spec.models", "DEBUG", "from_beam_row timestamp parse failed: %s", exc)
                timestamp = time.time()
        else:
            timestamp = time.time()
        source_type = TrustTier.classify(trust, src).to_epistemic_source()
        subj = f"mnemosyne:{src}" if src else "mnemosyne:context"
        return cls(
            subject=subj, predicate="context", object=content if content else fallback_query,
            source_type=source_type, importance_score=max(0.0, min(1.0, importance)),
            confidence=max(0.0, min(1.0, score)), metadata=dict(item), timestamp=timestamp,
        )


class RetrievalHit(msgspec.Struct, gc=False, kw_only=True):
    key: str = ""
    subject: str = ""
    predicate: str = "state_value"
    object: str = ""
    value: str = ""
    content: str = ""
    score: float = 0.0
    dense_score: float = 0.0
    sparse_score: float = 0.0
    graph_score: float = 0.0
    confidence: float = 1.0
    raw_confidence: float | None = None
    epistemic_status: str = "active"
    claim_source: str | None = None
    source: str = "retrieval"
    cpof_severity: float = 0.0
    channel_contributions: dict[str, float] | None = None
    timestamp: float = msgspec.field(default_factory=time.time)
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.object:
            if self.content:
                self.object = self.content
            elif self.value:
                self.object = self.value
            elif "object" in self.metadata:
                self.object = str(self.metadata["object"])
            elif "value" in self.metadata:
                self.object = str(self.metadata["value"])
            elif "content" in self.metadata:
                self.object = str(self.metadata["content"])
        if not self.content:
            self.content = self.object
        if not self.value:
            self.value = self.object
        if not self.key:
            if self.subject:
                self.key = f"{self.subject}:{self.predicate}"
            elif "key" in self.metadata:
                self.key = str(self.metadata["key"])
        if not self.subject:
            self.subject = self.key.split(":", 1)[0] if ":" in self.key else self.key
        if not self.claim_source:
            cs = self.metadata.get("claim_source") or self.metadata.get("source_type")
            if cs:
                self.claim_source = str(cs)
        if self.raw_confidence is None and "raw_confidence" in self.metadata:
            try:
                self.raw_confidence = float(self.metadata["raw_confidence"])
            except (TypeError, ValueError):
                self.raw_confidence = None
        if not self.score:
            self.score = max(
                float(self.metadata.get("score", 0.0) or 0.0),
                float(self.dense_score or 0.0),
                float(self.sparse_score or 0.0),
                float(self.graph_score or 0.0),
            )

    @property
    def similarity(self) -> float:
        return self.score

    @property
    def jepa_bonus(self) -> float:
        return float(self.metadata.get("jepa_bonus", self.metadata.get("jepa_trajectory_bonus", 0.0)))

    @property
    def ttt_resonance(self) -> float:
        return float(self.metadata.get("ttt_resonance", 0.0))

    @classmethod
    def model_validate(cls, data: Any) -> "RetrievalHit":
        if isinstance(data, cls):
            return data
        d = msgspec.to_builtins(data)
        meta = d.get("metadata") or {}
        if not d.get("key"):
            s = d.get("subject", "")
            p = d.get("predicate", "state_value")
            d["key"] = meta.get("key") or (f"{s}:{p}" if s else "")
        if not d.get("subject"):
            k = d.get("key", "")
            d["subject"] = meta.get("subject") or (k.split(":", 1)[0] if ":" in k else k)
        if not d.get("predicate"):
            k = d.get("key", "")
            d["predicate"] = meta.get("predicate") or (k.split(":", 1)[1] if ":" in k else "state_value")
        if not d.get("object"):
            for k in ("value", "content", "val", "target"):
                if k in d:
                    d["object"] = d[k]
                    break
            if not d.get("object"):
                d["object"] = meta.get("object", "")
        if not d.get("dense_score") and meta.get("dense_score"):
            d["dense_score"] = meta["dense_score"]
        if not d.get("sparse_score") and meta.get("sparse_score"):
            d["sparse_score"] = meta["sparse_score"]
        if not d.get("graph_score") and meta.get("graph_score"):
            d["graph_score"] = meta["graph_score"]
        if not d.get("score"):
            d["score"] = max(
                float(meta.get("score", 0.0) or 0.0),
                float(d.get("dense_score", 0.0) or 0.0),
                float(d.get("sparse_score", 0.0) or 0.0),
                float(d.get("graph_score", 0.0) or 0.0),
            )
        if "source" not in d and "source" in meta:
            d["source"] = meta["source"]
        cc = meta.get("channel_contributions")
        if d.get("channel_contributions") is None and cc:
            d["channel_contributions"] = dict(cc)
        if not d.get("cpof_severity") and meta.get("cpof_severity_prob") is not None:
            d["cpof_severity"] = float(meta.get("cpof_severity_prob") or 0.0)
        return msgspec.convert(d, type=cls)

    model_dump = _struct_dump


class ConflictReport(msgspec.Struct, gc=False, kw_only=True):
    conflict_type: str
    existing_record: MemoryRecord
    incoming_record: MemoryRecord
    resolution_strategy: str
    resolved_record: MemoryRecord | None = None
    resolved_at: float = msgspec.field(default_factory=time.time)

    model_dump = _struct_dump

    @classmethod
    def model_validate(cls, data: Any) -> "ConflictReport":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class ProcedureStep(msgspec.Struct, gc=False, kw_only=True):
    tool_name: str = "unknown_tool"
    parameters: dict[str, Any] = msgspec.field(default_factory=dict)
    params_pattern: dict[str, Any] = msgspec.field(default_factory=dict)
    expected_outcome: str | None = None
    distribution_space: dict[str, Any] = msgspec.field(default_factory=dict)
    thermal_damping: float = 0.85
    adaptation_vector: list[float] | None = None
    success: bool = True
    error: str | None = None
    step_id: int | None = None

    def __post_init__(self) -> None:
        if not self.parameters and self.params_pattern:
            self.parameters = self.params_pattern
        elif not self.params_pattern and self.parameters:
            self.params_pattern = self.parameters

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "ProcedureStep":
        if isinstance(data, cls):
            return data
        d = dict(msgspec.to_builtins(data))
        for k in ("tool", "action", "name"):
            if k in d and "tool_name" not in d:
                d["tool_name"] = d.pop(k)
        for k in ("params", "params_pattern"):
            if k in d and "parameters" not in d:
                d["parameters"] = d.pop(k)
        return msgspec.convert(d, type=cls)


class StandardProcedure(msgspec.Struct, gc=False, kw_only=True):
    procedure_id: str = ""
    sop_id: str = ""
    name: str = ""
    description: str = ""
    trigger_pattern: str = ""
    steps: list[Any] = msgspec.field(default_factory=list)
    tool_sequence: list[str] = msgspec.field(default_factory=list)
    confidence: float = 0.85
    frequency: int = 1
    success_rate: float = 1.0
    invocations_count: int = 1
    signature: str | None = None
    source_session: str | None = None
    source_sessions: list[str] = msgspec.field(default_factory=list)
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    created_at: float = msgspec.field(default_factory=time.time)
    precondition_predicates: list[str] = msgspec.field(default_factory=list)
    postcondition_predicates: list[str] = msgspec.field(default_factory=list)
    latent_action_vector: list[float] = msgspec.field(default_factory=list)
    mean_free_energy_delta: float = 0.0
    popper_falsification_count: int = 0
    epistemic_status: EpistemicStatus = EpistemicStatus.ACTIVE
    provenance_grade: ProvenanceGrade = ProvenanceGrade.HYPOTHESIS
    beta_alpha: float = 2.0
    beta_beta: float = 1.0
    beta_trials: int = 0

    def __post_init__(self) -> None:
        if not self.procedure_id and self.sop_id:
            self.procedure_id = self.sop_id
        elif not self.sop_id and self.procedure_id:
            self.sop_id = self.procedure_id
        if self.source_session and self.source_session not in self.source_sessions:
            self.source_sessions.append(self.source_session)
        if not isinstance(self.epistemic_status, EpistemicStatus):
            raw_ep = str(self.epistemic_status or "").strip()
            low_ep = raw_ep.lower()
            if low_ep in ("corroborated", "corroborated_fact", "hypothesis", "verified", "source_claim", "disputed_claim", "procedural_baked"):
                if self.provenance_grade is ProvenanceGrade.HYPOTHESIS:
                    self.provenance_grade = ProvenanceGrade.CORROBORATED_FACT if low_ep in ("corroborated", "corroborated_fact", "verified") else resolve_provenance_grade(low_ep)
                self.epistemic_status = EpistemicStatus.ACTIVE
            else:
                self.epistemic_status = resolve_epistemic_status(raw_ep)
        if not isinstance(self.provenance_grade, ProvenanceGrade):
            self.provenance_grade = resolve_provenance_grade(self.provenance_grade)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "StandardProcedure":
        if isinstance(data, cls):
            return data
        d = dict(msgspec.to_builtins(data))
        if "sop_id" in d and "procedure_id" not in d:
            d["procedure_id"] = d.pop("sop_id")
        raw_ep = d.get("epistemic_status")
        if raw_ep is not None and not isinstance(raw_ep, EpistemicStatus):
            low_ep = str(raw_ep).strip().lower()
            if low_ep in ("corroborated", "corroborated_fact", "hypothesis", "verified", "source_claim", "disputed_claim", "procedural_baked"):
                if "provenance_grade" not in d or d["provenance_grade"] is None:
                    d["provenance_grade"] = ProvenanceGrade.CORROBORATED_FACT if low_ep in ("corroborated", "corroborated_fact", "verified") else resolve_provenance_grade(low_ep)
                d["epistemic_status"] = EpistemicStatus.ACTIVE
            else:
                d["epistemic_status"] = resolve_epistemic_status(raw_ep)
        if "provenance_grade" in d and d["provenance_grade"] is not None:
            d["provenance_grade"] = resolve_provenance_grade(d["provenance_grade"])
        return msgspec.convert(d, type=cls)


# ==============================================================================
# Causal & Arbitration Models
# ==============================================================================
# CausalEdge is the typed bus contract (atlas_memory.spec.bus) -- ONE class for Ring 0..5.
# The former pydantic duplicate (confidence/impact_type/metadata) is gone: weight/polarity are
# the bus fields, origin carries the discovery kind and source_type the precision class. The
# pydantic view of that msgspec struct is `CausalEdgeModel` above: it validates through the
# struct's own __post_init__ and serializes to a plain dict, so no adapter method is needed
# on the Ring-0 contract itself.


class CausalPath(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    source_entity: str = Field(min_length=1)
    simulated_action: str = Field(min_length=1)
    steps: list[CausalEdgeModel]
    affected_target: str = Field(min_length=1)
    cumulative_confidence: float = Field(ge=0.0, le=1.0)
    risk_level: str = Field(default="MODERATE")
    jepa_latent_divergence: float | None = None
    description: str = ""
    effect_polarity: str = Field(default="AMPLIFYING")
    signed_polarity: int = Field(default=1)


class WhatIfResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    source_entity: str = Field(min_length=1)
    simulated_action: str = Field(min_length=1)
    paths: list[CausalPath] = Field(default_factory=list)
    highest_risk_target: str | None = None
    overall_safety_score: float = Field(default=1.0, ge=0.0, le=1.0)
    simulated_at: float = Field(default_factory=time.time)
    jepa_extrapolation_used: bool = False
    causal_interference_detected: bool = Field(default=False)
    net_target_effects: dict[str, float] = Field(default_factory=dict)


class DiffusionNode(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    node_id: str = Field(min_length=1)
    impact_score: float = Field(default=0.0, ge=0.0)
    path_length: int = Field(default=1, ge=0)
    cumulative_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DiffusionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    nodes: list[DiffusionNode] = Field(default_factory=list)
    edges: list[CausalEdgeModel] = Field(default_factory=list)
    total_impact: float = Field(default=0.0, ge=0.0)
    max_depth_reached: int = Field(default=0, ge=0)


class CPoFNode(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    node_id: str = Field(min_length=1)
    severity: float = Field(ge=0.0, le=1.0)
    affected_nodes: list[str] = Field(default_factory=list)
    description: str = Field(default="")


type ArbitrationAction = str


class ArbitrationCandidate(msgspec.Struct, gc=False, kw_only=True):
    key: str
    reason: str
    score: float = 0.0
    conflict_type: str | None = None
    conflicting_fact: Any | None = None
    incoming_claim: Any | None = None
    overlapping_terms: list[str] = msgspec.field(default_factory=list)
    message: str | None = None
    confidence: float = 1.0
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "ArbitrationCandidate":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class ArbitrationResult(msgspec.Struct, gc=False, kw_only=True):
    is_conflict: bool = False
    is_belief_revision: bool = False
    action: str = "accept"
    superseded_key: str | None = None
    conflicting_key: str | None = None
    reason: str | None = None
    message: str | None = None
    warning: str | None = None
    conflict_details: dict[str, Any] | None = None
    candidates: list[ArbitrationCandidate] = msgspec.field(default_factory=list)
    best_candidate: ArbitrationCandidate | None = None
    best_score: float = 0.0
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "ArbitrationResult":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class PredictionVerdict(msgspec.Struct, gc=False, kw_only=True):
    verdict_id: str
    target_entity: str
    expected_value: Any
    observed_value: Any
    status: str = "ok"
    has_error: bool = False
    severity: str = "LOW"
    discrepancy_score: float = 0.0
    tolerance: float | None = None
    anneal_triggered: bool = False
    world_model_updated: bool = False
    timestamp: float = msgspec.field(default_factory=time.time)
    message: str | None = None
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "PredictionVerdict":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


class PredictionDiscrepancy(msgspec.Struct, gc=False, kw_only=True):
    discrepancy_id: str
    target_entity: str
    predicate: str = "state"
    expected_value: str = ""
    observed_value: str = ""
    score: float = 0.0
    relative_difference: float | None = None
    severity: str = "WARNING"
    timestamp: float = msgspec.field(default_factory=time.time)
    context: dict[str, Any] = msgspec.field(default_factory=dict)

    model_dump = _dump

    @classmethod
    def model_validate(cls, data: Any) -> "PredictionDiscrepancy":
        if isinstance(data, cls):
            return data
        return msgspec.convert(data, type=cls)


# ==============================================================================
# Retrieval SoA Models
# ==============================================================================
BIT_KV: int = 1
BIT_VEC: int = 2
BIT_GRAPH: int = 4
BIT_HOT: int = 8


def _extract_mask(c: Any, raw_dense: float, raw_ppr: float) -> int:
    is_d = hasattr(c, "get")
    get = c.get if is_d else (lambda k, d=None, _c=c: getattr(_c, k, d))
    ch = get("channels") or set()
    src = str(get("source") or get("source_type") or "")
    return (
        (BIT_KV if ("kv" in ch or "kv" in src or get("is_state_variable")) else 0)
        | (BIT_VEC if ("vector" in ch or "dense" in ch or get("vector") is not None or "dense" in src or raw_dense > 0.0) else 0)
        | (BIT_GRAPH if ("graph" in ch or "ppr" in ch or "graph" in src or raw_ppr > 0.0) else 0)
        | (BIT_HOT if ("hot_buffer" in ch or "hot_buffer" in src or get("source") == "hot_buffer") else 0)
    )


class CandidateSoABatch(msgspec.Struct, gc=False, kw_only=True):
    keys: list[str]
    vectors: np.ndarray
    raw_dense: np.ndarray
    raw_bm25: np.ndarray
    raw_ppr: np.ndarray
    confidences: np.ndarray
    timestamps: np.ndarray
    cpof_severities: np.ndarray
    token_counts: np.ndarray
    channel_mask: np.ndarray
    subjects: list[str] = msgspec.field(default_factory=list)
    predicates: list[str] = msgspec.field(default_factory=list)
    objects: list[str] = msgspec.field(default_factory=list)
    sources: list[str] = msgspec.field(default_factory=list)
    source_types: list[str] = msgspec.field(default_factory=list)
    epistemic_statuses: list[str] = msgspec.field(default_factory=list)
    metadata_list: list[dict[str, Any]] = msgspec.field(default_factory=list)
    fused_scores: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    platt_dense: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    b_jepa: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    b_ttt: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    cpof_pen: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    delta_syn: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    winner_indices: np.ndarray = msgspec.field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    records: list[Any] = msgspec.field(default_factory=list)
    pool_diagnostics: dict[str, Any] = msgspec.field(default_factory=dict)

    def __iter__(self):
        return iter(self.to_candidates())

    @classmethod
    def empty(cls) -> "CandidateSoABatch":
        z0 = np.zeros(0, dtype=np.float32)
        return cls(
            keys=[], vectors=np.zeros((0, 0), dtype=np.float32),
            raw_dense=z0, raw_bm25=z0, raw_ppr=z0, confidences=z0,
            timestamps=np.zeros(0, dtype=np.float64), cpof_severities=z0,
            token_counts=np.zeros(0, dtype=np.int32), channel_mask=np.zeros(0, dtype=np.uint8),
            subjects=[], predicates=[], objects=[], sources=[], source_types=[],
            epistemic_statuses=[], metadata_list=[], fused_scores=z0, platt_dense=z0,
            b_jepa=z0, b_ttt=z0, cpof_pen=z0, delta_syn=z0, winner_indices=np.zeros(0, dtype=np.int32), records=[],
        )

    @classmethod
    def from_candidates(cls, candidates: Sequence[Any]) -> "CandidateSoABatch":
        n = len(candidates)
        if n == 0:
            return cls.empty()
        now = time.time()
        raw_dense, raw_bm25, raw_ppr = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32)
        fused_scores = np.empty(n, dtype=np.float32)
        confidences, timestamps = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float64)
        cpof_severities, token_counts = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.int32)
        channel_mask = np.zeros(n, dtype=np.uint8)
        keys, subjects, predicates, objects, sources, source_types, statuses, metadata_list, vecs = (
            [""] * n, [""] * n, ["stated_memory"] * n, [""] * n, ["retrieval"] * n, ["user_explicit"] * n, ["active"] * n, [{}] * n, [None] * n
        )
        dim = 0
        for i, c in enumerate(candidates):
            is_d = hasattr(c, "get")
            get = c.get if is_d else (lambda k, d=None, _c=c: getattr(_c, k, d))
            k = str(get("key") or get("subject") or "")
            keys[i] = k
            subjects[i] = str(get("subject") or k)
            predicates[i] = str(get("predicate") or "stated_memory")
            content = get("object") or get("content") or get("value") or get("text") or ""
            objects[i] = str(content)
            src = str(get("source") or get("source_type") or "retrieval")
            sources[i] = src
            statuses[i] = str(get("epistemic_status") or "active")
            meta = get("metadata") or {}
            metadata_list[i] = dict(meta)
            source_types[i] = str(get("source_type") or metadata_list[i].get("source_type") or src or "user_explicit")
            v = get("vector")
            if v is None:
                v = metadata_list[i].get("vector")
            vecs[i] = v
            if v is not None and dim == 0 and hasattr(v, "__len__"):
                dim = len(v)
            raw_vec = get("_vec_score") or get("vector_score") or get("dense_score") or (get("score") if v is not None else 0.0)
            raw_dense[i] = float(raw_vec or 0.0)
            raw_bm25[i] = float(get("sparse_score") or get("bm25_score") or 0.0)
            raw_ppr[i] = float(get("graph_score") or 0.0)
            fused_scores[i] = resolve_score(get("score"), default=0.0)
            raw_conf = get("confidence")
            if raw_conf is None:
                metadata_list[i]["missing_confidence_provenance"] = True
            confidences[i] = resolve_confidence(raw_conf, default=MISSING_CONFIDENCE_DEFAULT)
            timestamps[i] = float(get("timestamp") or now)
            sev = (
                meta.get("cpof_severity_prob")
                if meta.get("cpof_severity_prob") is not None
                else (
                    get("cpof_severity_prob")
                    if get("cpof_severity_prob") is not None
                    else (meta.get("cpof_severity") if meta.get("cpof_severity") is not None else get("cpof_severity"))
                )
            )
            cpof_severities[i] = max(0.0, min(1.0, float(sev or 0.0)))
            token_counts[i] = max(1, (len(str(content)) + len(k)) >> 2)
            channel_mask[i] = _extract_mask(c, raw_dense[i], raw_ppr[i])
        vectors = (
            np.array([v if v is not None and len(v) == dim else np.zeros(dim, dtype=np.float32) for v in vecs], dtype=np.float32)
            if dim > 0 else np.zeros((0, 0), dtype=np.float32)
        )
        return cls(
            keys=keys, vectors=vectors, raw_dense=raw_dense, raw_bm25=raw_bm25, raw_ppr=raw_ppr,
            confidences=confidences, timestamps=timestamps, cpof_severities=cpof_severities,
            token_counts=token_counts, channel_mask=channel_mask, subjects=subjects, predicates=predicates,
            objects=objects, sources=sources, source_types=source_types, epistemic_statuses=statuses,
            metadata_list=metadata_list, fused_scores=fused_scores,
            platt_dense=np.zeros(n, dtype=np.float32), b_jepa=np.zeros(n, dtype=np.float32),
            b_ttt=np.zeros(n, dtype=np.float32), cpof_pen=np.zeros(n, dtype=np.float32),
            delta_syn=np.zeros(n, dtype=np.float32), winner_indices=np.zeros(0, dtype=np.int32), records=list(candidates),
        )

    def materialize_dict(self, idx: int) -> dict[str, Any]:
        if self.records and idx < len(self.records) and hasattr(self.records[idx], "get"):
            c = dict(self.records[idx])
        else:
            meta = dict(self.metadata_list[idx]) if idx < len(self.metadata_list) else {}
            c = {
                "key": self.keys[idx],
                "subject": self.subjects[idx] if idx < len(self.subjects) else self.keys[idx],
                "predicate": self.predicates[idx] if idx < len(self.predicates) else "stated_memory",
                "object": self.objects[idx] if idx < len(self.objects) else "",
                "content": self.objects[idx] if idx < len(self.objects) else "",
                "source": self.sources[idx] if idx < len(self.sources) else "retrieval",
                "confidence": float(self.confidences[idx]),
                "timestamp": float(self.timestamps[idx]),
                "epistemic_status": self.epistemic_statuses[idx] if idx < len(self.epistemic_statuses) else "active",
                "cpof_severity": float(self.cpof_severities[idx]),
                "cpof_severity_prob": float(self.cpof_severities[idx]),
                "metadata": meta,
            }
        mask = int(self.channel_mask[idx]) if idx < len(self.channel_mask) else 0
        ch = set()
        if mask & BIT_KV:
            ch.add("kv")
        if mask & BIT_VEC:
            ch.add("vec")
        if mask & BIT_GRAPH:
            ch.add("graph")
        if mask & BIT_HOT:
            ch.add("hot_buffer")
        if ch and "channels" not in c:
            c["channels"] = ch
        final_sc = round(float(self.fused_scores[idx]), 4) if len(self.fused_scores) > idx else 0.0
        platt_d = round(max(float(self.platt_dense[idx]) if len(self.platt_dense) > idx else 0.0, float(self.raw_dense[idx])), 4)
        bm25_s = round(float(self.raw_bm25[idx]), 4)
        ppr_s = round(float(self.raw_ppr[idx]), 4)
        c["score"] = final_sc
        c["dense_score"] = platt_d
        c["sparse_score"] = bm25_s
        c["graph_score"] = ppr_s
        b_j = round(float(self.b_jepa[idx]), 4) if len(self.b_jepa) > idx else 0.0
        b_t = round(float(self.b_ttt[idx]), 4) if len(self.b_ttt) > idx else 0.0
        c_pen = round(float(self.cpof_pen[idx]), 4) if len(self.cpof_pen) > idx else 0.0
        d_syn = round(float(self.delta_syn[idx]), 4) if len(self.delta_syn) > idx else 0.0
        contrib = {"dense": platt_d, "bm25": bm25_s, "ppr": ppr_s, "jepa": b_j, "ttt": b_t, "cpof_penalty": c_pen, "synergy": d_syn}
        c["channel_contributions"] = contrib
        m_c = c.setdefault("metadata", {})
        if m_c is not None:
            m_c["score"] = m_c["fused_utility"] = final_sc
            m_c["channel_contributions"] = contrib
            if self.pool_diagnostics:
                m_c["pool_diagnostics"] = dict(self.pool_diagnostics)
            if len(self.b_jepa) > idx and self.b_jepa[idx] > 0.0:
                m_c["jepa_bonus"] = m_c["jepa_trajectory_bonus"] = round(float(self.b_jepa[idx]), 4)
            if len(self.cpof_pen) > idx and self.cpof_pen[idx] > 0.0:
                m_c["cpof_penalty"] = round(float(self.cpof_pen[idx]), 4)
            if len(self.b_ttt) > idx and self.b_ttt[idx] > 0.0:
                m_c["ttt_resonance"] = round(float(self.b_ttt[idx]), 4)
        return c

    def __len__(self) -> int:
        return len(self.keys)

    def to_candidates(self) -> list[Any]:
        if self.records:
            return list(self.records)
        return [self.materialize_dict(i) for i in range(len(self.keys))]


class CandidateEntity(msgspec.Struct, gc=False, kw_only=True):
    key: str
    value: Any = ""
    subject: str = ""
    predicate: str | None = None
    object: Any = ""
    confidence: float = 1.0
    source: str = "user_explicit"
    source_type: str = "user_explicit"
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    raw_scores: dict[str, float] = msgspec.field(default_factory=dict)
    vector: list[float] | None = None

    def __post_init__(self) -> None:
        self.confidence = max(0.0, min(1.0, float(self.confidence)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateEntity":
        raw_key = str(data.get("key") or data.get("subject") or data.get("source_key") or "").strip()
        val = data.get("value") if "value" in data else data.get("object", "")
        raw_sc = {k: float(data[k]) for k in ("vector_score", "dense_score", "sparse_score", "graph_score", "similarity") if k in data and isinstance(data[k], (int, float))}
        actual_channel = str(data.get("source") or data.get("source_type") or "user_explicit")
        actual_origin = str(data.get("source_type") or "user_explicit")
        return cls(
            key=raw_key, value=val, subject=str(data.get("subject") or raw_key).strip(),
            predicate=data.get("predicate"), object=data.get("object", val),
            confidence=float(data.get("confidence", 1.0)), source=actual_channel,
            source_type=actual_origin, metadata=dict(data.get("metadata") or {}),
            raw_scores=raw_sc, vector=data.get("vector"),
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "key": self.key, "subject": self.subject or self.key,
            "value": self.value, "object": self.object or self.value,
            "confidence": self.confidence, "source": self.source,
            "source_type": self.source_type, "metadata": dict(self.metadata),
        }
        if self.predicate:
            d["predicate"] = self.predicate
        if self.vector is not None:
            d["vector"] = self.vector
        d.update(self.raw_scores)
        return d


class CandidateFeatures(msgspec.Struct, gc=False, kw_only=True):
    vector_score: float = 0.0
    dense_score: float = 0.0
    bm25_score: float = 0.0
    lexical_score: float = 0.0
    graph_score: float = 0.0
    raw_bm25: float = 0.0
    doc_tokens: set[str] = msgspec.field(default_factory=set)
    is_graph_candidate: bool = False
    is_trusted: bool = False
    rank_vector: int = 0
    rank_lexical: int = 0
    tiebreak: float = 0.0
    ttl_factor: float = 1.0


class ScoredCandidate(msgspec.Struct, gc=False, kw_only=True):
    candidate: CandidateEntity | None = None
    key: str = ""
    subject: str = ""
    value: Any = ""
    object: Any = ""
    predicate: str | None = None
    dense_score: float = 0.0
    bm25_score: float = 0.0
    graph_score: float = 0.0
    final_score: float = 0.0
    score: float = 0.0
    rank: int = 0
    features: CandidateFeatures = msgspec.field(default_factory=CandidateFeatures)
    source: str | None = None
    source_type: str = "user_explicit"
    confidence: float = 1.0
    timestamp: float = msgspec.field(default_factory=time.time)
    relevance_reason: str = ""
    is_superseded: bool = False
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    def __post_init__(self) -> None:
        sc = self.final_score if (self.final_score != 0.0 and self.score == 0.0) else self.score
        k = self.key or self.subject
        v = self.value if self.value != "" else self.object
        self.score = sc
        self.final_score = sc
        self.key = k
        self.subject = k
        self.value = v
        self.object = v

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoredCandidate":
        d = dict(data)
        cand_key = str(d.get("key") or d.get("subject") or d.get("source_key") or "")
        cand_val = d.get("value") if "value" in d else d.get("object", "")
        dense_sc = float(d.get("dense_score", d.get("vector_score", 0.0)))
        bm25_sc = float(d.get("bm25_score", d.get("lexical_score", d.get("_bm25", 0.0))))
        graph_sc = float(d.get("graph_score", 0.0))
        final_sc = float(d.get("final_score", d.get("score", 0.0)))
        feats_data = d.get("features")
        feats = feats_data if isinstance(feats_data, CandidateFeatures) else (
            CandidateFeatures(**feats_data) if feats_data is not None else
            CandidateFeatures(vector_score=dense_sc, dense_score=dense_sc, bm25_score=bm25_sc, graph_score=graph_sc)
        )
        return cls(
            candidate=CandidateEntity.from_dict(d), key=cand_key, value=cand_val, predicate=d.get("predicate"),
            dense_score=dense_sc, bm25_score=bm25_sc, graph_score=graph_sc, score=final_sc,
            rank=int(d.get("rank", 0)), features=feats, source=d.get("source"),
            source_type=str(d.get("source_type") or "user_explicit"), confidence=float(d.get("confidence", 1.0)),
            timestamp=float(d.get("timestamp", time.time())), relevance_reason=str(d.get("relevance_reason", "")),
            is_superseded=bool(d.get("is_superseded", False)), metadata=d.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key, "subject": self.subject or self.key,
            "value": self.value, "object": self.object or self.value,
            "predicate": self.predicate, "score": self.final_score,
            "final_score": self.final_score, "dense_score": self.dense_score,
            "vector_score": self.dense_score, "bm25_score": self.bm25_score,
            "graph_score": self.graph_score, "rank": self.rank,
            "source": self.source, "source_type": self.source_type,
            "confidence": self.confidence, "timestamp": self.timestamp,
            "relevance_reason": self.relevance_reason, "is_superseded": self.is_superseded,
            "metadata": dict(self.metadata),
        }


# ==============================================================================
# JSON-RPC 2.0 Wire Models
# ==============================================================================
DEFAULT_SOCKET_PATH = resolve_default_socket_path()
DEFAULT_PID_PATH = resolve_default_pid_path()

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
ENGINE_UNAVAILABLE = -32001
SESSION_ERROR = -32003


class JSONRPCError(msgspec.Struct, gc=False, kw_only=True):
    code: int
    message: str
    data: Any | None = None

    @classmethod
    def parse_error(cls, message: str, data: Any | None = None) -> "JSONRPCError":
        return cls(code=PARSE_ERROR, message=f"Parse error: {message}", data=data)

    @classmethod
    def invalid_request(cls, message: str, data: Any | None = None) -> "JSONRPCError":
        return cls(code=INVALID_REQUEST, message=f"Invalid Request: {message}", data=data)

    @classmethod
    def method_not_found(cls, method: str) -> "JSONRPCError":
        return cls(code=METHOD_NOT_FOUND, message=f"Method not found: {method}")

    @classmethod
    def invalid_params(cls, message: str, data: Any | None = None) -> "JSONRPCError":
        return cls(code=INVALID_PARAMS, message=f"Invalid params: {message}", data=data)

    @classmethod
    def internal_error(cls, message: str, data: Any | None = None) -> "JSONRPCError":
        return cls(code=INTERNAL_ERROR, message=f"Internal error: {message}", data=data)

    # API:reserved
    @classmethod
    def engine_unavailable(cls, message: str = "Engine not available") -> "JSONRPCError":
        return cls(code=ENGINE_UNAVAILABLE, message=message)

    def model_dump(self) -> dict[str, Any]:
        return msgspec.to_builtins(self)

    def model_dump_json(self) -> str:
        return msgspec.json.encode(self).decode("utf-8")


class JSONRPCRequest(msgspec.Struct, gc=False, kw_only=True):
    method: str
    jsonrpc: str = "2.0"
    params: dict[str, Any] | None = None
    id: int | str | None = None

    @classmethod
    def model_validate_json(cls, data: bytes | str) -> "JSONRPCRequest":
        return msgspec.json.decode(data, type=cls)

    @classmethod
    def model_validate(cls, data: Any) -> "JSONRPCRequest":
        return msgspec.convert(data, type=cls)

    def model_dump(self) -> dict[str, Any]:
        return msgspec.to_builtins(self)

    def model_dump_json(self) -> str:
        return msgspec.json.encode(self).decode("utf-8")


class JSONRPCResponse(msgspec.Struct, gc=False, kw_only=True):
    jsonrpc: str = "2.0"
    result: Any | None = None
    error: JSONRPCError | None = None
    id: int | str | None = None

    @classmethod
    def model_validate(cls, data: Any) -> "JSONRPCResponse":
        return msgspec.convert(data, type=cls)

    @classmethod
    def model_validate_json(cls, data: bytes | str) -> "JSONRPCResponse":
        return msgspec.json.decode(data, type=cls)

    def model_dump(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            payload["error"] = msgspec.to_builtins(self.error)
        else:
            payload["result"] = msgspec.to_builtins(self.result) if self.result is not None else None
        return payload

    def model_dump_json(self) -> str:
        return msgspec.json.encode(self.model_dump()).decode("utf-8")


class RpcTaggedBase(msgspec.Struct, tag_field="method", gc=False, kw_only=True):
    id: int | str | None = None
    jsonrpc: str = "2.0"
    params: dict[str, Any] | None = None


class RememberReq(RpcTaggedBase, tag="remember"):
    pass


class RecallReq(RpcTaggedBase, tag="recall"):
    pass


class WhatIfReq(RpcTaggedBase, tag="what_if"):
    pass


class PingReq(RpcTaggedBase, tag="ping"):
    pass


RpcCommand = RememberReq | RecallReq | WhatIfReq | PingReq

_RPC_DECODER = msgspec.json.Decoder(JSONRPCRequest)
_RPC_ENCODER = msgspec.json.Encoder()
_TAGGED_RPC_DECODER = msgspec.json.Decoder(RpcCommand)

__all__ = [
    "ActionPlan", "ActionRiskClass", "ArbitrationAction", "ArbitrationCandidate", "ArbitrationResult",
    "BIT_GRAPH", "BIT_HOT", "BIT_KV", "BIT_VEC", "CandidateEntity", "CandidateFeatures", "CandidateSoABatch",
    "CausalEdge", "CausalPath", "CognitiveStateSnapshot", "ConflictReport", "ConsolidationStats",
    "CPoFNode", "DEFAULT_PID_PATH", "DEFAULT_SOCKET_PATH", "DeclarativeConsolidationStats",
    "DiffusionNode", "DiffusionResult", "EAVValidationError", "EMAIL_PATTERN", "ENGINE_UNAVAILABLE",
    "EpistemicSource", "EpistemicTelemetrySnapshot", "GraphHit", "HERMES_DEFAULT_SESSION", "HERMES_GLOBAL_SESSION",
    "HotBufferEntry", "INTERNAL_ERROR", "INVALID_PARAMS", "INVALID_REQUEST", "JSONRPCError",
    "JSONRPCRequest", "JSONRPCResponse", "LatentState", "MCTSPlanResult", "METHOD_NOT_FOUND",
    "MemoryRecord", "MISSING_CONFIDENCE_DEFAULT", "MISSING_SOP_SUCCESS_RATE", "PARSE_ERROR", "POLISH_DIACRITICS_TRANS", "PingReq", "PredictedTransition",
    "PredictionDiscrepancy", "PredictionVerdict", "ProcedureStep", "RecallReq", "RememberReq",
    "RetrievalContext", "RetrievalHit", "RetrievalRecord", "RpcCommand", "RpcTaggedBase",
    "SESSION_ERROR", "SHADOW_PROMOTION_ARBITRATED", "SHADOW_PROMOTION_PENDING",
    "STRICT_EAV_REGEX", "ScoredCandidate", "SpeechAct", "StandardProcedure", "SurpriseEpisode",
    "TelemetryEventEnvelope", "TrajectorySession", "TrajectoryStep", "TrustTier", "VERACITY_CONFIDENCE_MAP", "VectorHit", "WhatIfReq", "WhatIfResult",
    "clamp_conf", "classify_speech_act", "contradiction_falsifier", "first_non_none", "is_pii_entity",
    "metrics", "normalize_eav_key", "resolve_confidence", "resolve_score", "resolve_veracity_confidence",
    "sanitize_epistemic_text", "state_variable_authority", "validate_eav_key_strict",
]
