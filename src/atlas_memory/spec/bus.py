"""Ring 0 (spec): canonical typed data bus for ATLAS (SOTA 2028).

One source of truth for the contracts that cross module boundaries:

* ``EpistemicStatus``          -- the ONLY status vocabulary; four old string readers
  (write_path / vector_index / arbiter / symbolic) collapse into
  ``resolve_epistemic_status`` + ``is_active_status``.
* Arrow layer               -- the columnar representation of ``CausalEdge`` lives one ring
  up in ``substrate.arrow_causal`` (Ring 0 stays free of Arrow).
* msgspec envelopes           -- frozen single-event structs
  (``WriteCommand`` / ``WriteReceipt`` / ``CausalQueryResult`` / ``OedObservationResult`` / ``SmtClaim``).

Zone rule: JSON/dict stops at ``runtime/rpc.py`` (``from_wire()`` / ``to_wire()``).
Vectors are ``np.ndarray`` with ``dtype=np.float32`` -- never ``list[float]`` in hot paths.
"""
from __future__ import annotations

import enum
import math
from typing import Any, Final

import msgspec
import numpy as np
from msgspec.structs import force_setattr

# --------------------------------------------------------------------------
# Epistemic status -- single canonical vocabulary
# --------------------------------------------------------------------------


class EpistemicStatus(str, enum.Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    SUPERSEDED = "superseded"
    FALSIFIED = "falsified"
    NEEDS_REVERIFICATION = "NEEDS_REVERIFICATION"


#: Statuses that must never participate in conflicts, Z3 claims or recall.
INACTIVE_STATUSES: Final[frozenset[EpistemicStatus]] = frozenset(
    {EpistemicStatus.SUSPENDED, EpistemicStatus.SUPERSEDED, EpistemicStatus.FALSIFIED}
)


class ProvenanceGrade(str, enum.Enum):
    """Disjoint evidentiary grade axis (never mixed into EpistemicStatus lifecycle)."""

    HYPOTHESIS = "HYPOTHESIS"
    SOURCE_CLAIM = "SOURCE_CLAIM"
    DISPUTED_CLAIM = "DISPUTED_CLAIM"
    CORROBORATED_FACT = "CORROBORATED_FACT"
    PROCEDURAL_BAKED = "PROCEDURAL_BAKED"


_PROVENANCE_ALIASES: Final[dict[str, ProvenanceGrade]] = {
    "": ProvenanceGrade.SOURCE_CLAIM,
    "hypothesis": ProvenanceGrade.HYPOTHESIS,
    "source_claim": ProvenanceGrade.SOURCE_CLAIM,
    "disputed_claim": ProvenanceGrade.DISPUTED_CLAIM,
    "disputed": ProvenanceGrade.DISPUTED_CLAIM,
    "corroborated": ProvenanceGrade.CORROBORATED_FACT,
    "corroborated_fact": ProvenanceGrade.CORROBORATED_FACT,
    "procedural_baked": ProvenanceGrade.PROCEDURAL_BAKED,
    "baked": ProvenanceGrade.PROCEDURAL_BAKED,
}


def resolve_provenance_grade(
    raw: Any,
    default: ProvenanceGrade = ProvenanceGrade.SOURCE_CLAIM,
) -> ProvenanceGrade:
    """Resolve evidentiary grade cleanly without polluting EpistemicStatus."""
    if raw is None:
        return default
    if isinstance(raw, ProvenanceGrade):
        return raw
    token = str(raw or "").strip().lower()
    resolved = _PROVENANCE_ALIASES.get(token)
    if resolved is not None:
        return resolved
    raise ValueError(f"unknown provenance grade: {raw!r}")


_STATUS_ALIASES: Final[dict[str, EpistemicStatus]] = {
    "": EpistemicStatus.ACTIVE,
    "active": EpistemicStatus.ACTIVE,
    "ok": EpistemicStatus.ACTIVE,
    "sealed": EpistemicStatus.SUSPENDED,
    "suspended": EpistemicStatus.SUSPENDED,
    "epoche_conflict": EpistemicStatus.SUSPENDED,
    "superseded": EpistemicStatus.SUPERSEDED,
    "tombstone": EpistemicStatus.SUPERSEDED,
    "obsolete": EpistemicStatus.SUPERSEDED,
    "deprecated": EpistemicStatus.SUPERSEDED,
    "replaced": EpistemicStatus.SUPERSEDED,
    "falsified": EpistemicStatus.FALSIFIED,
    "cascade_falsified": EpistemicStatus.FALSIFIED,
    "false": EpistemicStatus.FALSIFIED,
    "retracted": EpistemicStatus.FALSIFIED,
    "needs_reverification": EpistemicStatus.NEEDS_REVERIFICATION,
    "needs-reverification": EpistemicStatus.NEEDS_REVERIFICATION,
    "needs_revalidation": EpistemicStatus.NEEDS_REVERIFICATION,
    "stale": EpistemicStatus.NEEDS_REVERIFICATION,
    "reverify": EpistemicStatus.NEEDS_REVERIFICATION,
}

_STATUS_FIELD: Final[str] = "epistemic_status"
_SUPERSEDED_FLAG_FIELD: Final[str] = "is_superseded"
EPISTEMIC_STATUS_FIELD: Final[str] = _STATUS_FIELD
SUPERSEDED_FLAG_FIELD: Final[str] = _SUPERSEDED_FLAG_FIELD
_LEGACY_TOMBSTONE_FIELDS: Final[tuple[str, ...]] = ("is_superseded", "superseded", "tombstone")


def _status_from_raw(raw: Any) -> EpistemicStatus:
    """Boundary parse: a status is a bare string only at wire/legacy edges."""
    if isinstance(raw, EpistemicStatus):
        return raw
    text = str(raw or "").strip().lower()
    resolved = _STATUS_ALIASES.get(text)
    if resolved is not None:
        return resolved
    raise ValueError(f"unknown epistemic status: {raw!r}")


def resolve_epistemic_status(record_or_struct: Any, *, default: EpistemicStatus | None = None) -> EpistemicStatus:
    """Resolve the canonical status from a typed carrier (struct attribute or bare status).

    JSON/dict payloads stop at the wire shell (``runtime/rpc.py``) and are converted into
    ``EpistemicStatus`` before they reach Ring 0; probing loose mappings here is exactly the
    dict-glue this bus exists to remove. A missing status is ACTIVE by contract, an unknown
    one is a loud ``ValueError`` unless caller supplies an explicit ``default``.
    """
    if record_or_struct is None:
        return EpistemicStatus.ACTIVE
    if isinstance(record_or_struct, EpistemicStatus):
        return record_or_struct
    try:
        if isinstance(record_or_struct, str):
            return _status_from_raw(record_or_struct)
        raw = getattr(record_or_struct, _STATUS_FIELD, None)
        return _status_from_raw(raw if raw is not None else "")
    except ValueError:
        if default is not None:
            return default
        raise


def is_active_status(status_or_record: Any) -> bool:
    return resolve_epistemic_status(status_or_record) is EpistemicStatus.ACTIVE


def record_epistemic_status(record_or_struct: Any) -> EpistemicStatus:
    """Single bus adapter lifting a KV row dict or struct into ``EpistemicStatus``."""
    if record_or_struct is None:
        return EpistemicStatus.ACTIVE
    if isinstance(record_or_struct, EpistemicStatus):
        return record_or_struct
    if isinstance(record_or_struct, dict):  # Boundary parse: SQLite/hot-buffer row mapping
        meta = record_or_struct.get("metadata")
        meta_d = meta if isinstance(meta, dict) else {}  # Boundary parse: nested metadata
        for flag in _LEGACY_TOMBSTONE_FIELDS:
            if record_or_struct.get(flag) or meta_d.get(flag):
                return EpistemicStatus.SUPERSEDED
        raw = record_or_struct.get(_STATUS_FIELD) or meta_d.get(_STATUS_FIELD) or ""
        return _status_from_raw(raw)
    meta = getattr(record_or_struct, "metadata", None)
    meta_d = meta if isinstance(meta, dict) else {}  # Boundary parse: struct metadata mapping
    for flag in _LEGACY_TOMBSTONE_FIELDS:
        if getattr(record_or_struct, flag, False) or meta_d.get(flag):
            return EpistemicStatus.SUPERSEDED
    raw = getattr(record_or_struct, _STATUS_FIELD, None) or meta_d.get(_STATUS_FIELD) or ""
    return _status_from_raw(raw)


def is_record_active(record_or_struct: Any, *, allow_reverification: bool = False) -> bool:
    """True only when a record is not suspended/superseded/falsified."""
    if record_or_struct is None:
        return False
    if isinstance(record_or_struct, dict):  # Boundary parse: SQLite/hot-buffer row mapping
        meta = record_or_struct.get("metadata")
        meta_d = meta if isinstance(meta, dict) else {}  # Boundary parse: nested metadata
        if record_or_struct.get("vector_tombstone_pending") or meta_d.get("vector_tombstone_pending"):
            return False
    status = record_epistemic_status(record_or_struct)
    if status in INACTIVE_STATUSES:
        return False
    if status is EpistemicStatus.NEEDS_REVERIFICATION:
        return allow_reverification
    return status is EpistemicStatus.ACTIVE


# Boundary I/O: stamps SQLite/KV metadata row dict with canonical EpistemicStatus
def stamp_epistemic_status(
    meta: dict[str, Any],
    status: EpistemicStatus,
    *,
    clear_superseded: bool = True,
) -> dict[str, Any]:
    """Single mutator writing ``epistemic_status`` (and synchronized superseded flag) on a row metadata map."""
    meta[_STATUS_FIELD] = status.value
    if status is EpistemicStatus.SUPERSEDED:
        meta[_SUPERSEDED_FLAG_FIELD] = True
    elif clear_superseded:
        meta[_SUPERSEDED_FLAG_FIELD] = False
    return meta


# --------------------------------------------------------------------------
# Causal polarity & SSOT topology -- one predicate vocabulary, explicit sign
# --------------------------------------------------------------------------

POSITIVE_PREDICATES: Final[frozenset[str]] = frozenset(
    {"CAUSES", "TRIGGERS", "DEPENDS_ON", "ENABLES", "PROMOTES", "DERIVES"}
)
INHIBITING_PREDICATES: Final[frozenset[str]] = frozenset(
    {"INHIBITS", "MITIGATES", "SUPPRESSES", "DECREASES", "PREVENTS", "BLOCKS"}
)


class BusTopology(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Frozen SSOT geometry, scalar bounds, and causal predicate polarity sets."""

    EMBED_DIM: int = 512
    STIEFEL_DIM: int = 64
    LATENT_DIM: int = 32
    CONF_MIN: float = 0.0
    CONF_MAX: float = 1.0
    POSITIVE_PREDICATES: frozenset[str] = POSITIVE_PREDICATES
    INHIBITING_PREDICATES: frozenset[str] = INHIBITING_PREDICATES


BUS_TOPOLOGY: Final[BusTopology] = BusTopology()


def causal_polarity(predicate: Any) -> int:
    """+1 for activators, -1 for suppressors; an unknown predicate is never a silent +1."""
    token = str(predicate or "").strip().upper()
    if token in BUS_TOPOLOGY.INHIBITING_PREDICATES:
        return -1
    if token in BUS_TOPOLOGY.POSITIVE_PREDICATES or not token:
        return 1
    raise ValueError(f"unknown causal predicate: {predicate!r}")


class CausalEdge(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """The ONE directed causal assertion in the system (``spec/models.py`` re-exports it).

    ``weight`` is confidence in ``[0, 1]``, ``predicate`` the canonical causal relation and
    ``polarity`` its sign (``-1`` suppressors / ``+1`` activators, derived from the predicate
    when omitted). ``origin`` records HOW the edge was discovered (``critical_dependency`` /
    ``reverse_impact`` / ``passage_bridge``) -- provenance, never a second sign. Validation
    lives here so no ring can build an edge that the Arrow bus would silently repair.
    """

    source: str
    target: str
    weight: float = 0.70
    predicate: str = "CAUSES"
    polarity: int | None = None
    origin: str = ""
    source_type: str = "agent_inference"
    lag: int = 0

    def __post_init__(self) -> None:
        src = str(self.source or "").strip()
        dst = str(self.target or "").strip()
        if not src or not dst:
            raise ValueError("causal edge requires non-empty source and target")
        weight = float(self.weight)
        if not math.isfinite(weight) or not BUS_TOPOLOGY.CONF_MIN <= weight <= BUS_TOPOLOGY.CONF_MAX:
            raise ValueError(f"causal edge weight must be finite in [0, 1], got {self.weight!r}")
        raw_pred = str(self.predicate or "").strip() or "CAUSES"
        pred_upper = raw_pred.upper()
        predicate = (
            pred_upper
            if pred_upper in (BUS_TOPOLOGY.INHIBITING_PREDICATES | BUS_TOPOLOGY.POSITIVE_PREDICATES)
            else raw_pred
        )
        polarity = None if self.polarity is None else int(self.polarity)
        if polarity is None:
            if pred_upper in BUS_TOPOLOGY.INHIBITING_PREDICATES:
                polarity = -1
            elif pred_upper in BUS_TOPOLOGY.POSITIVE_PREDICATES:
                polarity = 1
        elif polarity not in (-1, 1):
            raise ValueError(f"causal edge polarity must be -1 or 1, got {self.polarity!r}")
        force_setattr(self, "source", src)
        force_setattr(self, "target", dst)
        force_setattr(self, "weight", weight)
        force_setattr(self, "predicate", predicate)
        force_setattr(self, "polarity", polarity)
        force_setattr(self, "origin", str(self.origin or "").strip())
        force_setattr(self, "source_type", str(self.source_type or "").strip() or "agent_inference")
        force_setattr(self, "lag", max(0, int(self.lag or 0)))


def as_float32_vector(values: Any) -> np.ndarray:
    """Canonical vector coercion: C-contiguous float32 ``ndarray`` in one step."""
    if isinstance(values, np.ndarray):
        arr = values if (values.dtype == np.float32 and values.flags["C_CONTIGUOUS"]) else values.astype(np.float32, order="C", copy=False)
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(np.asarray(values), dtype=np.float32)


# --------------------------------------------------------------------------
# msgspec envelopes (frozen; one event / one result)
# --------------------------------------------------------------------------


class ConfidenceUpdate(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Single canonical contract for confidence & source_trust mutations."""

    key: str
    confidence: float | None = None
    delta: float | None = None
    source_id: str | None = None
    source_trust_outcome: str | None = None  # "corroboration" | "falsification" | None
    reason: str = "epistemic_update"
    session_id: str = "default"
    epistemic_status: EpistemicStatus | None = None
    metadata_patch: tuple[tuple[str, Any], ...] = ()
    task_success: bool | None = None


class WriteCommand(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    key: str
    value: Any = None
    confidence: float | None = None
    source_type: str = ""
    claim_source: str = ""
    session_id: str = ""
    reason: str = ""
    status: EpistemicStatus = EpistemicStatus.ACTIVE
    is_observation: bool = False
    task_feedback_delta: float | None = None
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)
    vector_record: Any = None
    is_procedural_write: bool = False
    replay_at: Any = None
    replay: bool = False


class WriteReceipt(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    status: str
    key: str
    persisted: bool
    action: str = ""
    reason: str = ""
    confidence: float | None = None
    epistemic_status: EpistemicStatus = EpistemicStatus.ACTIVE
    edges_added: int = 0
    resolved_inquiries: int = 0
    smt_status: str | None = None
    smt_unsat_core: tuple[str, ...] = ()
    warning: str | None = None
    revision: int = 0
    error: str | None = None
    details: dict[str, Any] = msgspec.field(default_factory=dict)


def write_receipt_to_wire(receipt: WriteReceipt, **wire_extras: Any) -> dict[str, Any]:
    """Wire-boundary serializer ONLY: converts frozen ``WriteReceipt`` to JSON-RPC dict."""
    wire: dict[str, Any] = msgspec.structs.asdict(receipt)
    details = wire.pop("details", None) or {}
    if isinstance(wire.get(_STATUS_FIELD), EpistemicStatus):
        wire[_STATUS_FIELD] = wire[_STATUS_FIELD].value
    wire["resolved_inquiry_count"] = int(wire.pop("resolved_inquiries", 0) or 0)
    wire["revision_count"] = int(wire.get("revision", 0) or 0)
    for k, v in details.items():
        if k not in wire or wire[k] is None:
            wire[k] = v
    for k, v in wire_extras.items():
        wire[k] = v
    if receipt.error is None and "error" not in wire_extras:
        wire.pop("error", None)
    if receipt.warning is None and "warning" not in wire_extras:
        wire.pop("warning", None)
    if not receipt.smt_unsat_core:
        wire.pop("smt_unsat_core", None)
    else:
        wire["smt_unsat_core"] = list(receipt.smt_unsat_core)
    return wire


class CausalQueryResult(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    status: str
    target: str
    p_do: float | None = None
    p_do_zero: float | None = None
    p_obs: float | None = None
    do_calculus_ate: float | None = None
    do_calculus_confounding_shift: float | None = None


class OedObservationResult(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    status: str
    target: str
    probe: str
    observed_state: int | None = None
    entropy_before_nats: float | None = None
    entropy_after_nats: float | None = None
    entropy_reduction_nats: float | None = None
    entropy_reduction_ratio: float | None = None
    posterior_target_1: float | None = None
    closed_inquiries: int = 0
    closed_ids: tuple[str, ...] = ()
    open_count_after: int = 0
    source_trust_updated: bool = False


class OedProbeRecommendation(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Frozen top-1 OED recommendation carrying its Arrow causal edge table."""

    probe: str
    target: str = ""
    info_gain_nats: float = 0.0
    cost: float = 1.0
    hazard: float = 0.0
    score: float = 0.0
    probe_line: str = ""
    latency_ms: float = 0.0
    inquiry_ids: tuple[str, ...] = ()
    edges: Any = None
    token_budget: int = 1500

    def to_wire(self) -> dict[str, Any]:
        """Ring-3 -> Ring-4 wire payload (explicit keys; Arrow edge table excluded)."""
        return {
            "probe": self.probe,
            "target": self.target,
            "info_gain_nats": self.info_gain_nats,
            "cost": self.cost,
            "hazard": self.hazard,
            "score": self.score,
            "probe_line": self.probe_line,
            "latency_ms": self.latency_ms,
            "inquiry_ids": list(self.inquiry_ids),
            "token_budget": self.token_budget,
        }


class RecallHit(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Frozen retrieval/bridge record envelope converting wire/Beam rows to typed bus."""

    key: str
    value: str = ""
    score: float = 0.0
    confidence: float = 0.5
    source: str = ""
    session_id: str = ""
    epistemic_status: EpistemicStatus = EpistemicStatus.ACTIVE
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        """Wire-boundary serializer ONLY: converts frozen ``RecallHit`` to JSON/KV dict."""
        return {
            "key": self.key,
            "subject": self.key,
            "value": self.value,
            "content": self.value,
            "score": float(self.score),
            "confidence": float(self.confidence),
            "source": self.source,
            "session_id": self.session_id,
            "epistemic_status": self.epistemic_status.value,
            "metadata": dict(self.metadata),
        }


class RecallReceipt(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Frozen retrieval Data Plane receipt produced by ``PrefetchEngine``."""

    status: str
    query: str
    records: tuple[Any, ...] = ()
    context_block: str = ""
    count: int = 0
    skipped: bool = False
    reason: str = ""
    decision_state: str = "ADMIT"
    threshold: float = 0.0
    threshold_selection_reason: str = ""
    max_score: float = 0.0
    u_epist_nats: float = 0.0
    u_contra_nats: float = 0.0
    u_alea_nats: float = 0.0
    coherence_score: float = 0.0
    conflict_count: int = 0
    mcts_simulations: int = 0
    latency_ms: float = 0.0
    spans_ms: dict[str, float] = msgspec.field(default_factory=dict)
    pool_diagnostics: dict[str, Any] = msgspec.field(default_factory=dict)
    epistemic_inquiry: Any = None
    oed_next_probe: OedProbeRecommendation | None = None
    candidate_table: Any = None
    details: dict[str, Any] = msgspec.field(default_factory=dict)


class SleepCycleReceipt(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Frozen sleep-consolidation Data Plane receipt produced by ``sleep_pipeline``."""

    status: str = "ok"
    coherence_before: float = 0.0
    coherence_after: float = 0.0
    mala_energy_delta: float = 0.0
    notears_edges: int = 0
    mdl_bits_saved: float = 0.0
    mdl_schemas_baked: int = 0
    mdl_episodes_compressed: int = 0
    sops_baked: int = 0
    consolidated_records: int = 0
    records_analyzed: int = 0
    pruned_stale_facts: int = 0
    compacted_episodes: int = 0
    orphaned_nodes_gc: int = 0
    facts_superseded: int = 0
    baked_procedures: int = 0
    duration_ms: float = 0.0
    details: dict[str, Any] = msgspec.field(default_factory=dict)


class ProceduralBakeReceipt(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    """Frozen procedural SOP bake/consolidation receipt produced by ``sop_baker``."""

    status: str = "ok"
    procedure_id: str = ""
    kv_key: str = ""
    baked_count: int = 0
    procedure_ids: tuple[str, ...] = ()
    procedures: tuple[Any, ...] = ()
    skipped_count: int = 0
    persisted: bool = False
    skill_path: str = ""
    error: str | None = None
    details: dict[str, Any] = msgspec.field(default_factory=dict)


def procedural_bake_receipt_to_wire(receipt: ProceduralBakeReceipt) -> dict[str, Any]:
    """Wire-boundary serializer ONLY: converts frozen ``ProceduralBakeReceipt`` to JSON-RPC dict."""
    wire: dict[str, Any] = {
        "status": receipt.status,
        "procedure_id": receipt.procedure_id,
        "kv_key": receipt.kv_key,
        "baked_count": int(receipt.baked_count),
        "procedure_ids": list(receipt.procedure_ids),
        "skipped_count": int(receipt.skipped_count),
        "persisted": bool(receipt.persisted),
        "skill_path": receipt.skill_path,
    }
    if receipt.error is not None:
        wire["error"] = receipt.error
    details = receipt.details or {}
    for k, v in details.items():
        if k not in wire or wire[k] is None:
            wire[k] = v
    return wire


def _struct_or_wire(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, OedProbeRecommendation):
        return obj.to_wire()
    if isinstance(obj, msgspec.Struct):
        return msgspec.structs.asdict(obj)
    return obj


def recall_receipt_to_wire(receipt: RecallReceipt) -> dict[str, Any]:
    """Wire-boundary serializer ONLY: converts frozen ``RecallReceipt`` to JSON-RPC dict."""
    wire: dict[str, Any] = {
        "status": receipt.status,
        "query": receipt.query,
        "records": list(receipt.records),
        "context_block": receipt.context_block,
        "count": int(receipt.count),
        "skipped": bool(receipt.skipped),
        "reason": receipt.reason,
        "decision_state": receipt.decision_state,
        "threshold": float(receipt.threshold),
        "threshold_selection_reason": receipt.threshold_selection_reason,
        "max_score": float(receipt.max_score),
        "u_epist_nats": float(receipt.u_epist_nats),
        "u_contra_nats": float(receipt.u_contra_nats),
        "u_alea_nats": float(receipt.u_alea_nats),
        "coherence_score": float(receipt.coherence_score),
        "conflict_count": int(receipt.conflict_count),
        "mcts_simulations": int(receipt.mcts_simulations),
        "latency_ms": float(receipt.latency_ms),
        "spans_ms": dict(receipt.spans_ms or {}),
        "pool_diagnostics": dict(receipt.pool_diagnostics or {}),
    }
    if receipt.epistemic_inquiry is not None:
        wire["epistemic_inquiry"] = _struct_or_wire(receipt.epistemic_inquiry)
    if receipt.oed_next_probe is not None:
        wire["oed_next_probe"] = _struct_or_wire(receipt.oed_next_probe)
    details = receipt.details or {}
    for k, v in details.items():
        if k not in wire or wire[k] is None:
            wire[k] = v
    return wire


def sleep_receipt_to_wire(receipt: SleepCycleReceipt) -> dict[str, Any]:
    """Wire-boundary serializer ONLY: converts frozen ``SleepCycleReceipt`` to JSON-RPC dict."""
    wire: dict[str, Any] = msgspec.structs.asdict(receipt)
    details = wire.pop("details", None) or {}
    for k, v in details.items():
        if k not in wire or wire[k] is None:
            wire[k] = v
    return wire


class SmtClaim(msgspec.Struct, frozen=True, gc=False, forbid_unknown_fields=True):
    key: str
    var_scope: str
    kind: str  # "constraint" | "observation"
    raw_value: str = ""
    entity: str = ""
    status: EpistemicStatus = EpistemicStatus.ACTIVE
    confidence: float = 1.0
    metadata: tuple[tuple[str, Any], ...] = ()

    # Boundary I/O: materializes Z3/metadata boundary map from tuple pairs
    def metadata_dict(self) -> dict[str, Any]:
        return dict(self.metadata) if self.metadata else {}


__all__ = [
    "BUS_TOPOLOGY",
    "BusTopology",
    "CausalEdge",
    "CausalQueryResult",
    "ConfidenceUpdate",
    "EPISTEMIC_STATUS_FIELD",
    "EpistemicStatus",
    "INACTIVE_STATUSES",
    "INHIBITING_PREDICATES",
    "OedObservationResult",
    "OedProbeRecommendation",
    "POSITIVE_PREDICATES",
    "ProceduralBakeReceipt",
    "ProvenanceGrade",
    "RecallHit",
    "RecallReceipt",
    "SUPERSEDED_FLAG_FIELD",
    "SleepCycleReceipt",
    "SmtClaim",
    "WriteCommand",
    "WriteReceipt",
    "as_float32_vector",
    "causal_polarity",
    "is_active_status",
    "is_record_active",
    "procedural_bake_receipt_to_wire",
    "recall_receipt_to_wire",
    "record_epistemic_status",
    "resolve_epistemic_status",
    "resolve_provenance_grade",
    "sleep_receipt_to_wire",
    "stamp_epistemic_status",
    "write_receipt_to_wire",
]
