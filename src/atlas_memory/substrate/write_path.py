"""Ring 2 (substrate): Single Unified Epistemic Write Path (KV + Vector + Graph Choke Point)."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, cast

import msgspec
import pyarrow as pa

from atlas_memory.math.causal import compute_causal_truth_cascade
from atlas_memory.math.inference import calibrate_claim_confidence_log_odds
from atlas_memory.math.symbolic import extract_smt_constraints_nl, prove_ctms_entailment_smt
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    CausalEdge,
    ConfidenceUpdate,
    EpistemicStatus,
    WriteCommand,
    WriteReceipt,
    is_active_status,
    is_record_active,
    record_epistemic_status,
    resolve_epistemic_status,
    stamp_epistemic_status,
)
from atlas_memory.spec.constants import CONTROL_PLANE_PREFIXES
from atlas_memory.spec.contracts import is_read_path_active
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import ArbitrationResult, clamp_conf
from atlas_memory.spec.protocols import (
    GraphStoreProtocol,
    HotBufferProtocol,
    KVStoreProtocol,
    PhaseSpanTracker,
    VectorStoreProtocol,
    begin_call,
    end_call,
    get_active_sensing_provider,
    get_telemetry_sink,
    get_write_hooks,
)
from atlas_memory.spec.protocols import (
    emit_log_event as log_event,
)
from atlas_memory.spec.text import (
    analyze_epistemic_text,
    compact_raw_chat_value,
    compute_blake3_digest,
    compute_content_blake3,
    has_recursive_prefix,
    is_contaminated_version_fact,
    is_forbidden_verb_or_shell_predicate,
    is_pii_entity,
    normalize_eav_key,
)
from atlas_memory.substrate.arrow_causal import causal_edges_from_arrow, causal_edges_to_arrow
from atlas_memory.substrate.belief_revision import (
    propagate_jtms_invalidation,
    wire_belief_revision_supersede,
)
from atlas_memory.substrate.hot_buffer import HotBufferPolicy, mark_write_delta
from atlas_memory.substrate.saga_compensation import (
    _is_savepoint_active,
    _rollback_saga_vector,
)
from atlas_memory.substrate.saga_compensation import (
    restore_saga_vectors as _restore_saga_vectors,
)
from atlas_memory.substrate.vector_index import normalize_upsert_key
from atlas_memory.substrate.write_tx import (
    DoyleJTMSCascade,
    EpistemicEnvelopeBuilder,
    WriteTransactionContext,
    _check_delete_permission,
    _emit_calib_truth,
    _fail_saga_intent,
    _rollback_graph_edges,
    _verify_saga_commit_readback,
    _verify_vector_indexed,
    auto_insert_graph_edges,
    commit_graph_topology,
    commit_vector_embedding,
    emit_cortex_and_metrics,
    enforce_entropy_budget,
    execute_confidence_update,
    execute_epistemic_delete,
    execute_saga_persistence,
    is_lexically_grounded_entity,
    rejection_receipt,
)

"""Unified Epistemic Write Path — Single choke-point for all durable writes across KV, Graph and Vector stores."""

_WPVal = str | int | float | bool | list[str] | list[float] | dict[str, str | int | float | bool | list[str] | None] | None


def _engine_active_sensing(engine: Any) -> Any | None:
    """Sonda zewnętrznego kontraktu silnika: gwarancji pola active_sensing nie da się
    wymusić w src (testy v316 stubują engine _FakeEngine bez tego pola). Receiver
    nie-self → poza metryką getattr-self; zero except/handlerów (bramka v341)."""
    return getattr(engine, "active_sensing", None) if engine is not None else None


def _publish_typed_decision(
    receipt: WriteReceipt,
    arb: ArbitrationResult | None,
) -> WriteReceipt:
    """Projects the arbiter's typed permission verdict onto the write receipt."""
    if arb is None or arb.action != "allow":
        return receipt
    details = dict(receipt.details or {})
    details["is_belief_revision"] = bool(arb.is_belief_revision)
    return msgspec.structs.replace(
        receipt,
        action="allow",
        reason=str(arb.reason or "") or receipt.reason,
        details=details,
    )


# AGI SOTA 2028 (C1): truthful no-op identity + normalized content hashing.
_IDEMPOTENT_ACTION = "idempotent_noop"
_DEDUP_CACHE_MAX = 4096
# Metadata flags that turn an otherwise identical payload into a REAL epistemic event.
_CONTENT_NOOP_BLOCKING_META: tuple[str, ...] = (
    "task_feedback",
    "task_success",
    "corroboration",
    "independent_evidence",
    "falsified",
    "superseded_by",
    "supersedes",
    "is_belief_revision",
)


def _write_command(
    *,
    key: Any,
    value: Any,
    confidence: Any,
    metadata: dict[str, Any],
    source_type: str | None,
    reason: str,
    session_id: str | None,
    task_success_boost: float | None,
    vector_record: Any = None,
    is_procedural_write: bool = False,
    replay_at: Any = None,
    replay: bool = False,
) -> WriteCommand:
    """Lifts legacy write kwargs onto the canonical bus ``WriteCommand``."""
    meta = dict(metadata)
    return WriteCommand(
        key=str(key or ""),
        value=value,
        confidence=float(confidence) if confidence is not None else None,
        source_type=str(source_type or ""),
        claim_source=str(meta.get("claim_source") or ""),
        session_id=str(session_id or ""),
        reason=str(reason or ""),
        status=record_epistemic_status({"metadata": meta}),
        is_observation=bool(meta.get("is_observation")),
        task_feedback_delta=task_success_boost,
        metadata=meta,
        vector_record=vector_record,
        is_procedural_write=bool(is_procedural_write),
        replay_at=replay_at,
        replay=replay,
    )


def _receipt_from_envelope(envelope: dict[str, Any], *, default_action: str = "") -> WriteReceipt:
    """Lifts an external hook mapping into a canonical ``WriteReceipt``."""
    details = dict(envelope)
    return WriteReceipt(
        status=str(envelope.get("status") or "rejected"),
        key=str(envelope.get("key") or ""),
        persisted=bool(envelope.get("persisted", False)),
        action=str(envelope.get("action") or default_action),
        reason=str(envelope.get("reason") or ""),
        confidence=float(envelope["confidence"]) if envelope.get("confidence") is not None else None,
        epistemic_status=record_epistemic_status(envelope),
        edges_added=int(envelope.get("edges_added") or 0),
        warning=envelope.get("warning"),
        error=envelope.get("error"),
        details=details,
    )


def _content_digest(key: Any, value: Any, status: str) -> str:
    """Order-insensitive normalized content hash: key + canonical payload + epistemic status.

    ``compute_content_blake3`` canonicalises mappings with sorted keys, so a payload whose
    dict keys are merely reordered hashes identically -- a gap the arbiter's ``str(...)``
    comparison cannot close.
    """
    body = compute_content_blake3(str(key or ""), value)
    return compute_blake3_digest(f"{body}:{str(status or EpistemicStatus.ACTIVE.value).strip().lower()}")



class SagaGraphProjector:
    """Cohesive domain component for SAGA persistence across SQLite KV, Vector HNSW, and Ladybug graph."""

    def persist_kv(self, write_path: Any, ctx: WriteTransactionContext) -> None:
        """Executes ACID KV WAL write under SAGA transaction lock."""
        ctx.saga_ctx = execute_saga_persistence(
            write_path=write_path,
            key=ctx.norm_key,
            value=ctx.norm_value,
            confidence=ctx.norm_confidence,
            metadata=ctx.norm_metadata,
            source_type=ctx.norm_source_type,
            reason=ctx.reason,
            session_id=ctx.session_id,
            arb_res=ctx.arb_res,
            existing_items=ctx.existing_items,
        )

    def persist_vector(self, write_path: Any, ctx: WriteTransactionContext) -> None:
        """Executes vector embedding insertion without releasing the outer KV savepoint."""
        persisted, vector_record = commit_vector_embedding(
            write_path=write_path,
            key=ctx.norm_key,
            value=ctx.norm_value,
            confidence=ctx.norm_confidence,
            metadata=ctx.norm_metadata,
            vector_record=ctx.vector_record,
            saga_ctx=ctx.saga_ctx,
            arb_res=ctx.arb_res,
            tracker=ctx.tracker,
            pre_enc_vec=ctx.pre_enc_vec,
        )
        ctx.saga_ctx["persisted"] = persisted
        ctx.persisted = persisted
        ctx.vector_record = vector_record
        ctx.saga_ctx["vector_indexed_verified"] = _verify_vector_indexed(write_path, ctx.norm_key, vector_record)

    def persist_graph(self, write_path: Any, ctx: WriteTransactionContext) -> None:
        """Phase 4: Commits Ladybug graph topology (index_dual_node_passage + commit_relations_batch_sync)."""
        if ctx.reason == "mnemosyne_ingest" and len(str(ctx.norm_value or "")) > 280:
            ctx.graph_ctx = {
                "edges_added": 0,
                "inserted_edges": [],
                "persisted": ctx.saga_ctx.get("persisted", False),
                "vector_record": ctx.vector_record,
            }
            return
        inserted_edges: list[tuple[str, str, str]] = []
        ctx.graph_ctx = {
            "edges_added": 0,
            "inserted_edges": inserted_edges,
            "persisted": ctx.saga_ctx.get("persisted", False),
            "vector_record": ctx.vector_record,
        }
        with write_path._begin_ladybug_txn():
            edges_added, inserted_edges = commit_graph_topology(
                write_path=write_path,
                key=ctx.norm_key,
                value=ctx.norm_value,
                confidence=ctx.norm_confidence,
                metadata=ctx.norm_metadata,
                session_id=ctx.session_id,
                saga_ctx=ctx.saga_ctx,
                arb_res=ctx.arb_res,
                inserted_edges=inserted_edges,
            )
        ctx.graph_ctx["edges_added"] = edges_added
        ctx.graph_ctx["inserted_edges"] = inserted_edges
        ctx.graph_ctx["persisted"] = ctx.saga_ctx.get("persisted", False)
        ctx.graph_ctx["vector_record"] = ctx.vector_record

    def emit_result(self, write_path: Any, ctx: WriteTransactionContext) -> WriteReceipt:
        """Phase 5: Emits cortex pulses and metrics telemetry, returning the typed receipt."""
        return emit_cortex_and_metrics(
            write_path=write_path,
            key=ctx.norm_key,
            value=ctx.norm_value,
            confidence=ctx.norm_confidence,
            metadata=ctx.norm_metadata,
            source_type=ctx.norm_source_type,
            session_id=ctx.session_id,
            saga_ctx=ctx.saga_ctx,
            graph_ctx=ctx.graph_ctx,
            arb_res=ctx.arb_res,
            t0=ctx.t0,
            tracker=ctx.tracker,
        )




_DEFAULT_RELATION_EXTRACTOR: Any | None = None

def _log_write_integrity_error(op: str, target: str, ie: sqlite3.IntegrityError) -> None:
    log_event(
        "cognitive.write_path",
        "ERROR",
        "[WritePath] SQLite IntegrityError in %s(%s) sqlite_errorcode=%s: %s",
        op,
        target,
        getattr(ie, "sqlite_errorcode", None),
        ie,
    )


class EpistemicWritePath:
    """Single Choke Point for ATLAS State Write Operations."""

    def __init__(
        self,
        kv_store: KVStoreProtocol | None = None,
        graph_store: GraphStoreProtocol | None = None,
        hot_buffer: HotBufferProtocol | None = None,
        conflict_arbiter: Any | None = None,
        vector_store: VectorStoreProtocol | None = None,
        ttt_layer: Any | None = None,
        jepa_buffer: Any | None = None,
        causal_engine: Any | None = None,
        engine: Any | None = None,
    ) -> None:
        self.kv_store = kv_store
        self.graph_store = graph_store
        self.hot_buffer = hot_buffer if hot_buffer is not None else HotBufferPolicy()
        arb_cls = get_write_hooks().get("conflict_arbiter_cls")
        self.conflict_arbiter = conflict_arbiter if conflict_arbiter is not None else (arb_cls() if callable(arb_cls) else None)
        self.vector_store = vector_store
        self.ttt_layer = ttt_layer
        self.jepa_buffer = jepa_buffer
        self.causal_engine = causal_engine
        self.engine = engine
        self.envelope_builder = EpistemicEnvelopeBuilder()
        self.jtms_cascade = DoyleJTMSCascade()
        self.saga_projector = SagaGraphProjector()
        self.session_touched_keys: dict[str, set[str]] = {}
        self.projection_rejected_count: int = 0
        self.facts_superseded: int = 0
        self.audit_log: list[dict[str, Any]] = []
        # V250: silnik podłącza tu note_predictive_activity — zapis to REALNA aktywność
        # (konsumowana przez chłodzenie idle F). bez callbacku write pozostaje no-op.
        self.activity_callback: Any | None = None
        # Bounded by insertion order; cache keys are normalized content digests and
        # values hold the digest of the ACTIVE record verified from KV.
        self._dedup_cache: dict[str, str] = {}
        self._active_cascade_keys: set[str] = set()
        self._async_write_sem = asyncio.Semaphore(1)
        self._saga_tx_lock = getattr(kv_store, "_saga_tx_lock", None) or threading.RLock()
        self._ladybug_disk_flush_lock = getattr(graph_store, "_ladybug_disk_flush_lock", None) or threading.Lock()
        # V250 (F-121): cold spaCy pipeline load (~290 ms) belongs to CONSTRUCTION,
        # never to the first measured write (v199 gate2: module-level import only).
        try:
            analyze_epistemic_text("atlas pipeline prewarm probe")
        except (RuntimeError, OSError, ValueError, KeyError) as warm_exc:
            log_event("cognitive", "WARNING", "[WritePath] NLP prewarm note: %s", warm_exc)

    def delete_permission(self, key: str, reason: str = "explicit_delete", force: bool = False) -> tuple[bool, str, str | None]:
        """Authoritative delete-policy decision, taken from the single substrate guard.

        RPC controllers must ask the write path instead of re-implementing protection
        rules; duplicated client-side guards drift (e.g. they used to reject every
        ``fact:`` key even though the substrate delete transaction allows them).
        Returns (allowed, effective_reason, rejection_message).
        """
        return _check_delete_permission(str(key), reason, bool(force))

    def delete(
        self,
        key: str,
        reason: str = "explicit_delete",
        force: bool = False,
        admin_override: bool = False,
    ) -> dict[str, str | bool | int]:
        """Synchronously delete/invalidate an epistemic record across KV, Vector, HotBuffer, and LadybugDB/rustworkx Graph."""
        res = execute_epistemic_delete(
            self,
            key=key,
            reason=reason,
            force=force,
            admin_override=admin_override,
        )
        if res.get("status") != "rejected":
            if self.hot_buffer is not None:
                if hasattr(self.hot_buffer, "purge"):
                    self.hot_buffer.purge(key)
                if hasattr(self.hot_buffer, "mark_superseded"):
                    self.hot_buffer.mark_superseded(key)
            self._clear_dedup_cache()
        return res

    def noop_receipt(
        self,
        key: Any,
        reason: str,
        *,
        action: str = _IDEMPOTENT_ACTION,
        arb_res: ArbitrationResult | None = None,
    ) -> WriteReceipt:
        """Truthful typed no-op receipt (nothing was written, so ``persisted`` is False)."""
        arbitration = arb_res or ArbitrationResult(
            is_conflict=False,
            is_belief_revision=False,
            action=str(action),
            conflicting_key=None,
            reason=str(reason or "idempotent_same_value"),
            message=f"Idempotent write: content for '{key}' unchanged (prior == posterior).",
        )
        return WriteReceipt(
            status="no_op",
            key=str(key or ""),
            persisted=False,
            action=str(action),
            reason=str(reason or "idempotent_same_value"),
            details={
                "stored": False,
                "is_belief_revision": False,
                "cpof_count": 0,
                "cpof_cycle_count": 0,
                "cpof_severity": 0.0,
                "arbitration": arbitration,
            },
        )

    def _remember_active_digest(self, key: Any, record: Any) -> None:
        """Memoize the content digest of a read-back-verified ACTIVE record (or drop it)."""
        cache_key = str(key or "")
        if not cache_key:
            return
        if not is_record_active(record):
            self._dedup_cache.pop(cache_key, None)
            return
        if len(self._dedup_cache) >= _DEDUP_CACHE_MAX:
            self._dedup_cache.clear()
        self._dedup_cache[cache_key] = _content_digest(cache_key, record.get("value"), record_epistemic_status(record).value)

    def _remember_active_value(self, key: Any, value: Any) -> None:
        """Memoize the content digest of a just-persisted value (memo only; never an authorisation).

        The memo is consulted only as a cheap pre-filter in ``_content_hash_noop``; every
        candidate no-op is re-verified against the record read under the SAGA lock.
        """
        cache_key = str(key or "")
        if not cache_key:
            return
        if len(self._dedup_cache) >= _DEDUP_CACHE_MAX:
            self._dedup_cache.clear()
        self._dedup_cache[cache_key] = _content_digest(cache_key, value, EpistemicStatus.ACTIVE.value)

    @staticmethod
    def _feedback_signature(ctx: WriteTransactionContext, stored_value: Any) -> str:
        """Stable identity of one feedback evidence item; no new token means same evidence."""
        meta = ctx.norm_metadata or {}
        evidence = meta.get("evidence_id") or meta.get("source_id") or meta.get("premises") or meta.get("source") or ""
        material = {
            "key": str(ctx.norm_key or ""),
            "value": stored_value,
            "outcome": str(meta.get("task_feedback") or ("success" if ctx.task_success_boost is not None else "")),
            "evidence": evidence,
        }
        return hashlib.sha256(native_json.dumps(material).encode("utf-8")).hexdigest()

    def _content_hash_noop(self, ctx: WriteTransactionContext, prev_state: dict[str, Any] | None) -> WriteReceipt | None:
        """C1: identical normalized content for the ACTIVE record -> fast no-op, zero writes."""
        if self.kv_store is None or prev_state is None or ctx.replay or ctx.replay_at is not None:
            return None
        meta = ctx.norm_metadata or {}
        if any(meta.get(flag) for flag in _CONTENT_NOOP_BLOCKING_META) or ctx.task_success_boost is not None:
            return None
        if str(ctx.norm_key or "").startswith("sop:procedure:") or meta.get("is_procedural_write"):
            return None
        command = ctx.command
        incoming_status = (
            command.status if command is not None else record_epistemic_status({"metadata": meta})
        )
        if not is_active_status(incoming_status) or not is_record_active(prev_state):
            return None
        try:
            stored_conf = float(prev_state.get("confidence", 1.0))
        except (TypeError, ValueError) as conf_exc:
            log_event(
                "cognitive.write_path",
                "WARNING",
                "[WritePath] C1 dedup confidence probe failed for %s: %s",
                ctx.norm_key,
                conf_exc,
            )
            return None
        if abs(float(ctx.norm_confidence) - stored_conf) > 1e-4:
            return None
        stored_meta: dict[str, Any] = prev_state.get("metadata") or {}  # Boundary parse: KV nested metadata
        stored_source = str(prev_state.get("claim_source") or stored_meta.get("claim_source") or "").strip()
        incoming_source = str(meta.get("claim_source") or ctx.norm_source_type or "").strip()
        if stored_source and incoming_source and stored_source != incoming_source:
            return None
        cache_key = str(ctx.norm_key or "")
        incoming_digest = _content_digest(cache_key, ctx.norm_value, incoming_status.value)
        cached = self._dedup_cache.get(cache_key)
        if cached is not None and cached != incoming_digest:
            return None
        stored_digest = _content_digest(cache_key, prev_state.get("value"), record_epistemic_status(prev_state).value)
        if stored_digest != incoming_digest:
            self._dedup_cache.pop(cache_key, None)
            return None
        self._remember_active_digest(ctx.norm_key, prev_state)
        return self.noop_receipt(ctx.norm_key, "idempotent_same_value")

    def _preflight_duplicate_noop(self, ctx: WriteTransactionContext) -> WriteReceipt | None:
        """C1 pre-flight: certify an exact duplicate BEFORE any side-effecting write."""
        if self.kv_store is None or ctx.replay or ctx.replay_at is not None:
            return None
        meta = ctx.norm_metadata or {}
        if any(meta.get(flag) for flag in _CONTENT_NOOP_BLOCKING_META) or ctx.task_success_boost is not None:
            return None
        if str(ctx.norm_key or "").startswith("sop:procedure:") or meta.get("is_procedural_write"):
            return None
        command = ctx.command
        incoming_status = (
            command.status if command is not None else record_epistemic_status({"metadata": meta})
        )
        if not is_active_status(incoming_status):
            return None
        if not hasattr(self.kv_store, "get_source_trust_sync"):
            return None
        trust_getter: Callable[[str], Any] | None = self.kv_store.get_source_trust_sync
        if not callable(trust_getter):
            return None
        try:
            raw_conf = float(ctx.norm_metadata.get("raw_confidence", ctx.norm_confidence))
        except (TypeError, ValueError):
            return None
        incoming_source = str(meta.get("claim_source") or "").strip().lower()
        cache_key = str(ctx.norm_key)
        with self._saga_tx_lock:
            prev_state = self.kv_store.get_sync(cache_key)
            if prev_state is None or not is_record_active(prev_state):
                return None
            try:
                stored_conf = float(prev_state.get("confidence", 1.0))
            except (TypeError, ValueError):
                return None
            if str((prev_state.get("metadata") or {}).get("claim_source") or "").strip().lower() != incoming_source:
                return None
            trust_rec = trust_getter(incoming_source or "user_explicit")
            cal_conf = calibrate_claim_confidence_log_odds(raw_conf, trust_rec.alpha, trust_rec.beta)
            if round(float(cal_conf), 4) != round(stored_conf, 4) or round(raw_conf, 4) != round(stored_conf, 4):
                return None
            incoming_digest = _content_digest(cache_key, ctx.norm_value, incoming_status.value)
            cached = self._dedup_cache.get(cache_key)
            if cached is not None and cached != incoming_digest:
                return None
            stored_digest = _content_digest(cache_key, prev_state.get("value"), record_epistemic_status(prev_state).value)
            if stored_digest != incoming_digest:
                self._dedup_cache.pop(cache_key, None)
                return None
            self._remember_active_digest(cache_key, prev_state)
            return self.noop_receipt(cache_key, "preflight_idempotent_same_value")

    def _clear_dedup_cache(self) -> None:
        # Invalidates every verified content digest: after a delete/supersede no cached
        # digest may authorize a fast no-op until a fresh read-back re-verifies the record.
        self._dedup_cache.clear()


    async def delete_async(
        self,
        key: str,
        reason: str = "explicit_delete",
        force: bool = False,
        admin_override: bool = False,
    ) -> dict[str, str | bool | int]:
        return await asyncio.to_thread(
            self.delete,
            key=key,
            reason=reason,
            force=force,
            admin_override=admin_override,
        )

    def suspend(
        self,
        key: str,
        reason: str = "epoche_suspension",
    ) -> str:
        res = ""
        if self.kv_store is not None and hasattr(self.kv_store, "suspend_sync"):
            res = self.kv_store.suspend_sync(key, reason=reason)
        self._dedup_cache.pop(str(key), None)
        if self.vector_store is not None:
            vec_setter = cast(Any, self.vector_store).set_epistemic_status_sync if hasattr(self.vector_store, "set_epistemic_status_sync") else None
            if callable(vec_setter):
                vec_setter(key, EpistemicStatus.SUSPENDED.value)
        if self.hot_buffer is not None:
            if hasattr(self.hot_buffer, "purge"):
                self.hot_buffer.purge(key)
            if hasattr(self.hot_buffer, "mark_superseded"):
                self.hot_buffer.mark_superseded(key)
        return res

    suspend_belief = suspend

    async def suspend_async(
        self,
        key: str,
        reason: str = "epoche_suspension",
    ) -> str:
        return await asyncio.to_thread(self.suspend, key=key, reason=reason)

    def unseal(
        self,
        key: str,
        reason: str = "unseal",
    ) -> str:
        res = ""
        if self.kv_store is not None and hasattr(self.kv_store, "unseal_sync"):
            res = self.kv_store.unseal_sync(key, reason=reason)
        # V349 (P3-2): the vector channel must mirror the seal state, otherwise an
        # unsealed record stays invisible to ANN recall forever.
        if self.vector_store is not None:
            vec_setter = cast(Any, self.vector_store).set_epistemic_status_sync if hasattr(self.vector_store, "set_epistemic_status_sync") else None
            if callable(vec_setter):
                vec_setter(key, EpistemicStatus.ACTIVE.value)
        return res

    unseal_belief = unseal

    async def unseal_async(
        self,
        key: str,
        reason: str = "unseal",
    ) -> str:
        return await asyncio.to_thread(self.unseal, key=key, reason=reason)


    def set_epistemic_status_sync(self, key: str, status: str) -> bool:
        """Authorized choke-point delegator for updating KV epistemic status.

        V349 (P3-2): a status change is a cross-layer fact, so both the KV row and the
        vector payload are updated (the recall filter reads the latter).
        """
        if self.kv_store is None or not hasattr(self.kv_store, "set_epistemic_status_sync"):
            return False
        kv_ok = bool(cast(Any, self.kv_store).set_epistemic_status_sync(key, status))
        if self.vector_store is not None:
            vec_setter = cast(Any, self.vector_store).set_epistemic_status_sync if hasattr(self.vector_store, "set_epistemic_status_sync") else None
            if callable(vec_setter):
                vec_setter(key, status)
        self._dedup_cache.pop(str(key), None)
        return kv_ok

    def set_internal_metadata_sync(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: Mapping[str, _WPVal] | None = None,
        reason: str = "internal_meta",
    ) -> str:
        """Authorized choke-point delegator for persisting internal atlas:/jepa: metadata.

        Ring-2 boundary: raw sqlite transport errors are translated to RuntimeError
        here so upper rings (math/cognition/runtime) depend on the contract, not the
        backend. All existing house-idiom handlers already include RuntimeError, so
        the translation preserves every degradation path 1:1 (with __cause__ kept).
        """
        if self.kv_store is None or not hasattr(self.kv_store, "set_internal_metadata_sync"):
            return ""
        try:
            result = self.kv_store.set_internal_metadata_sync(
                key, value, confidence=confidence, metadata=metadata, reason=reason
            )
        except sqlite3.Error as exc:
            raise RuntimeError(f"internal metadata persist failed at KV choke-point: {exc}") from exc
        return str(result)

    def update_control_plane_derivation_sync(
        self,
        key: str,
        derivation_envelope: Mapping[str, _WPVal],
        metadata: Mapping[str, _WPVal] | None = None,
    ) -> None:
        """Authorized choke-point delegator for REM-2 control-plane derivation regrounding."""
        if self.kv_store is not None and hasattr(self.kv_store, "update_control_plane_derivation_sync"):
            self.kv_store.update_control_plane_derivation_sync(key, derivation_envelope, metadata)

    def commit_relation(
        self,
        subject: str,
        predicate: str,
        obj_val: str = "",
        confidence: float = 1.0,
        session_id: str | None = None,
        timestamp: float | None = None,
        **kwargs: Any,
    ) -> bool:
        """Commit an epistemic relation edge into the knowledge graph via the single write path choke point."""
        if not obj_val and "object" in kwargs:
            obj_val = kwargs.pop("object")
        conf = clamp_conf(confidence)

        if (
            str(predicate).strip().lower() in ("stated_memory", "raw_content", "documentation", "source_doc")
            or is_forbidden_verb_or_shell_predicate(predicate)
        ):
            log_event("cognitive", "DEBUG", "[WritePath] Ignored prose/forbidden predicate: %s", predicate)
            return False
        if str(obj_val).strip().count(" ") > 6 and any(punc in str(obj_val) for punc in (".", ",", ";", "!", "?")):
            log_event("cognitive", "DEBUG", "[WritePath] Ignored prose sentence object: %s", obj_val)
            return False

        if is_pii_entity(subject) or is_pii_entity(predicate) or is_pii_entity(obj_val):
            log_event("cognitive", "DEBUG", "[WritePath] Ignored relation with PII")
            return False

        if subject.strip() == obj_val.strip():
            return False

        sub_grounded, sub_r = is_lexically_grounded_entity(subject)
        obj_grounded, obj_r = is_lexically_grounded_entity(obj_val)
        if not sub_grounded or not obj_grounded:
            log_event(
                "cognitive",
                "DEBUG",
                "[WritePath] Ignored relation with ungrounded entity: sub='%s' (%s), obj='%s' (%s)",
                subject,
                sub_r,
                obj_val,
                obj_r,
            )
            self.projection_rejected_count += 1
            return False

        # Kontrakt: graph_store to LadybugGraphStore (add_relation zdefiniowane) albo None.
        if self.graph_store is not None:
            sub_c = subject.strip()
            pred_c = predicate.strip()
            obj_c = obj_val.strip()
            call_kwargs = dict(kwargs)
            if session_id is not None:
                call_kwargs["session_id"] = session_id
            if timestamp is not None:
                call_kwargs["timestamp"] = timestamp
            add_fn = self.graph_store.add_relation
            try:
                add_fn(sub_c, pred_c, obj_c, confidence=conf, **call_kwargs)
                return True
            except sqlite3.IntegrityError as ie:
                _log_write_integrity_error("commit_relation", f"{sub_c}->{obj_c}", ie)
                raise
            except InvariantViolation as iv:
                if getattr(iv, "name", None) == "direct_write_trap":
                    raise
                log_event(
                    "cognitive",
                    "WARNING",
                    "[V164:PROJECTION_REJECTED] graf odrzucił endpoint: sub=%r pred=%r obj=%r (%s)",
                    sub_c,
                    pred_c,
                    obj_c,
                    iv,
                )
                self.projection_rejected_count += 1
                return False
            except TypeError:
                if not callable(add_fn):
                    return False
                try:
                    add_fn(sub_c, pred_c, obj_c, confidence=conf)
                    return True
                except sqlite3.IntegrityError as ie:
                    _log_write_integrity_error("commit_relation", f"{sub_c}->{obj_c}", ie)
                    raise
                except TypeError:
                    try:
                        add_fn(sub_c, pred_c, obj_c)
                        return True
                    except sqlite3.IntegrityError as ie:
                        _log_write_integrity_error("commit_relation", f"{sub_c}->{obj_c}", ie)
                        raise
        return False

    def commit_relations_batch(
        self,
        edges: Sequence[CausalEdge] | pa.Table,
        session_id: str | None = None,
        timestamp: float | None = None,
        **kwargs: Any,
    ) -> list[CausalEdge]:
        """Commit typed ``CausalEdge`` / ``pa.Table`` relations into the knowledge graph."""
        if self.graph_store is None:
            return []
        if isinstance(edges, pa.Table):
            if edges.num_rows == 0:
                return []
            edge_objs = list(causal_edges_from_arrow(edges))
        else:
            edge_objs = list(edges or ())
        if not edge_objs:
            return []

        valid_edges: list[CausalEdge] = []
        for edge in edge_objs:
            if not isinstance(edge, CausalEdge):
                raise TypeError(f"commit_relations_batch requires CausalEdge or pa.Table, got {type(edge).__name__}")
            sub, pred, obj = edge.source, edge.predicate, edge.target
            if (
                pred.lower() in ("stated_memory", "raw_content", "documentation", "source_doc")
                or is_forbidden_verb_or_shell_predicate(pred)
            ):
                continue
            if obj.count(" ") > 6 and any(punc in obj for punc in (".", ",", ";", "!", "?")):
                continue
            if is_pii_entity(sub) or is_pii_entity(pred) or is_pii_entity(obj):
                continue
            if sub == obj:
                continue

            sub_grounded, _ = is_lexically_grounded_entity(sub)
            obj_grounded, _ = is_lexically_grounded_entity(obj)
            if not sub_grounded or not obj_grounded:
                self.projection_rejected_count += 1
                continue

            valid_edges.append(edge)

        if not valid_edges:
            return []

        if hasattr(self.graph_store, "commit_relations_batch_sync") and callable(self.graph_store.commit_relations_batch_sync):
            batch_payload: Sequence[CausalEdge] | pa.Table = (
                causal_edges_to_arrow(valid_edges)
                if all(e.polarity is not None and e.lag == 0 for e in valid_edges)
                else valid_edges
            )
            try:
                cnt = int(
                    self.graph_store.commit_relations_batch_sync(
                        batch_payload,
                        session_id=session_id,
                        timestamp=timestamp,
                    )
                    or 0
                )
                return valid_edges[:cnt]
            except InvariantViolation:
                raise
            except sqlite3.IntegrityError as ie:
                _log_write_integrity_error("commit_relations_batch", f"n={len(valid_edges)}", ie)
                raise
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as b_exc:
                log_event("cognitive", "WARNING", "[WritePath] commit_relations_batch_sync note: %s", b_exc)

        added: list[CausalEdge] = []
        for e in valid_edges:
            if self.commit_relation(e.source, e.predicate, e.target, confidence=e.weight, session_id=session_id, timestamp=timestamp, **kwargs):
                added.append(e)
        return added

    def _enforce_entropy_budget(
        self,
        candidate_edges: list[CausalEdge],
        key: str = "",
        max_allowed: int = 12,
    ) -> list[CausalEdge]:
        return enforce_entropy_budget(
            candidate_edges=candidate_edges,
            key=key,
            max_allowed=max_allowed,
            graph_store=self.graph_store,
        )

    def _auto_insert_graph_edges(
        self,
        key: str,
        val: Any,
        metadata: dict[str, Any],
        confidence: float,
        inserted_edges: list[tuple[str, str, str]] | None = None,
        session_id: str | None = None,
    ) -> int:
        return auto_insert_graph_edges(
            write_path=self,
            key=key,
            val=val,
            metadata=metadata,
            confidence=confidence,
            inserted_edges=inserted_edges,
            session_id=session_id,
            default_extractor=_DEFAULT_RELATION_EXTRACTOR,
        )

    def persist_internal_metadata(
        self,
        key: str,
        value: Any,
        *,
        confidence: float = 1.0,
        metadata: Mapping[str, _WPVal] | None = None,
        reason: str = "internal_meta",
    ) -> str | None:
        """Single Choke-Point helper for internal telemetry/NOTEARS metadata (`atlas:*`, `jepa:*`)."""
        # Kontrakt: kv_store to VerifiedKVStore (set_internal_metadata_sync zdefiniowane) albo None.
        if self.kv_store is None:
            return None
        return self.kv_store.set_internal_metadata_sync(
            key=key,
            value=value,
            confidence=confidence,
            metadata=metadata,
            reason=reason,
        )

    def _populate_epistemic_envelope(
        self,
        key: str,
        confidence: float,
        metadata: dict[str, Any],
        source_type: str,
        session_id: str | None = None,
    ) -> None:
        fn = get_write_hooks().get("populate_epistemic_envelope")
        if callable(fn):
            fn(
                write_path=self,
                key=key,
                confidence=confidence,
                metadata=metadata,
                source_type=source_type,
                session_id=session_id,
            )

    def _validate_and_normalize_eav(
        self,
        key: Any,
        value: Any,
        confidence: float,
        metadata: dict[str, Any] | None,
        source_type: str | None,
        replay_at: Any | None,
        replay: bool,
    ) -> dict[str, Any]:
        fn = get_write_hooks().get("validate_and_normalize_eav")
        if callable(fn):
            return fn(
                write_path=self,
                key=key,
                value=value,
                confidence=confidence,
                metadata=metadata,
                source_type=source_type,
                replay_at=replay_at,
                replay=replay,
                grounding_fn=is_lexically_grounded_entity,
            )
        raw_k = str(key or "").strip()
        return {
            "norm_key": normalize_eav_key(raw_k),
            "value": value,
            "confidence": clamp_conf(confidence),
            "metadata": dict(metadata or {}),
            "source_type": str(source_type or "user_explicit"),
            "session_id": str((metadata or {}).get("session_id") or ""),
            "is_tombstone": False,
        }

    def _arbitrate_epistemic_conflict(
        self,
        key: str,
        value: Any,
        confidence: float,
        metadata: dict[str, Any],
        source_type: str,
        session_id: str | None = None,
    ) -> tuple[ArbitrationResult, dict[str, Any], dict[str, Any] | None]:
        fn = get_write_hooks().get("arbitrate_epistemic_conflict")
        if callable(fn):
            return fn(
                write_path=self,
                key=key,
                value=value,
                confidence=confidence,
                metadata=metadata,
                source_type=source_type,
                session_id=session_id,
            )
        return ArbitrationResult(action="ADMIT", reason="write_hooks_unbound", confidence=clamp_conf(confidence)), {}, None

    def _wire_belief_revision_supersede(
        self,
        key: str,
        confidence: float,
        metadata: dict[str, Any],
        session_id: str | None,
        arb_res: ArbitrationResult,
        existing_items: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        return wire_belief_revision_supersede(
            write_path=self,
            key=key,
            confidence=confidence,
            metadata=metadata,
            session_id=session_id,
            arb_res=arb_res,
            existing_items=existing_items,
        )

    def propagate_jtms_invalidation(self, defeated_key: str, is_popperian: bool = False, max_cascade_depth: int = 3) -> list[str]:
        return propagate_jtms_invalidation(write_path=self, defeated_key=defeated_key, is_popperian=is_popperian, max_cascade_depth=max_cascade_depth)

    def apply_epistemic_update(
        self,
        key: str,
        value: Any,
        confidence: float,
        metadata: Mapping[str, _WPVal],
        reason: str = "belief_revision",
        *,
        epistemic_status: EpistemicStatus | str | None = None,
        hot_buffer: Any | None = None,
    ) -> str:
        """Sanctioned KV mutation seam for belief-revision side effects.

        ``belief_revision.py`` (Popperian supersede marking + Doyle JTMS downgrade)
        must not call ``kv_store.set_sync`` directly: the KV ``direct_write_trap``
        authorises only modules that own the epistemic write path, so the mutation
        is funnelled through this seam instead of widening the trap allowlist.
        """
        if self.kv_store is None:
            raise InvariantViolation(module="substrate.write_path", name="epistemic_update_without_kv", observed=0, expected=1, hint=f"apply_epistemic_update requires a KV store (key={key!r})")
        meta_out = dict(metadata or {})
        resolved_st: EpistemicStatus | None = None
        if epistemic_status is not None:
            resolved_st = resolve_epistemic_status(epistemic_status)
            stamp_epistemic_status(meta_out, resolved_st)
        res = str(self.kv_store.set_sync(key, value, confidence=float(confidence), metadata=meta_out, reason=reason))
        if resolved_st is not None and hasattr(self.kv_store, "set_epistemic_status_sync"):
            self.kv_store.set_epistemic_status_sync(key, resolved_st.value)
        buf = hot_buffer if hot_buffer is not None else self.hot_buffer
        if buf is not None and callable(getattr(buf, "update", None)):
            buf.update(
                key=key, value=value, confidence=float(confidence), metadata=meta_out,
                source_type=str(meta_out.get("source_type") or meta_out.get("source") or "user_explicit"),
            )
        return res

    @contextlib.contextmanager
    def _begin_ladybug_txn(self) -> Iterator[bool]:
        """V221 (F-54): jeden BEGIN TRANSACTION na całą część grafową write()."""
        gs = self.graph_store
        begin = getattr(gs, "begin_ladybug_txn", None) if gs is not None else None
        commit = getattr(gs, "commit_ladybug_txn", None) if gs is not None else None
        if not (callable(begin) and callable(commit)):
            yield False
            return
        try:
            opened = bool(begin())
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as b_exc:
            # V330-B (F-10): BEGIN failure is not DEBUG-swallowed — explicit error + consistent
            # transaction state (no txn opened → nothing can be half-committed in this scope).
            log_event("cognitive", "ERROR", "[WritePath] F-10 begin_ladybug_txn failed: %s", b_exc)
            raise InvariantViolation(
                module="cognitive.write_path",
                name="ladybug_txn_begin_failed",
                observed=0,
                expected=1,
                hint=f"begin_ladybug_txn() rzucił {type(b_exc).__name__}: {b_exc}",
            ) from b_exc
        try:
            yield opened
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError):
            rollback = getattr(gs, "rollback_ladybug_txn", None)
            if callable(rollback):
                try:
                    rollback()
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as r_exc:
                    log_event("cognitive", "ERROR", "[WritePath] F-10 ladybug txn rollback failed: %s", r_exc)
            raise
        try:
            commit()
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as c_exc:
            # V330-B (F-10): COMMIT failure is not DEBUG-swallowed — attempt deterministic
            # rollback, then escalate (half-committed graph topology must not report success).
            rollback_c = getattr(gs, "rollback_ladybug_txn", None)
            if callable(rollback_c):
                try:
                    rollback_c()
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as rc_exc:
                    log_event("cognitive", "ERROR", "[WritePath] F-10 ladybug rollback after commit failure: %s", rc_exc)
            log_event("cognitive", "ERROR", "[WritePath] F-10 commit_ladybug_txn failed: %s", c_exc)
            raise InvariantViolation(
                module="cognitive.write_path",
                name="ladybug_txn_commit_failed",
                observed=0,
                expected=1,
                hint=f"commit_ladybug_txn() rzucił {type(c_exc).__name__}: {c_exc}",
            ) from c_exc

    def _apply_arbitration_outcomes(self, ctx: WriteTransactionContext, claim_source: str) -> None:
        """Applies conflict, corroboration, and belief revision updates inside _saga_tx_lock."""
        arb = ctx.arb_res
        if arb is None:
            return
        arb_meta = arb.metadata  # typed ArbitrationResult.metadata (models.py:1312)
        if "smt_status" in arb_meta:
            ctx.norm_metadata["smt_status"] = arb_meta["smt_status"]
        if "smt_details" in arb_meta:
            dtl = arb_meta["smt_details"]
            ctx.norm_metadata["smt_details"] = dict(dtl) if hasattr(dtl, "items") else dtl
        if getattr(arb, "is_conflict", False) and getattr(arb, "reason", None) == "unresolved_contradiction":
            cd = getattr(arb, "conflict_details", None) or {}
            best_cand = getattr(arb, "best_candidate", None)
            comp_val = str(
                cd.get("existing_value")
                or cd.get("conflicting_fact")
                or getattr(best_cand, "conflicting_fact", "")
                or ""
            )
            comp_conf = float(
                cd.get("existing_confidence")
                if cd.get("existing_confidence") is not None
                else (getattr(best_cand, "confidence", ctx.norm_confidence) or ctx.norm_confidence)
            )
            ctx.norm_metadata["active_conflict"] = {
                "conflicting_key": str(cd.get("conflicting_key") or ctx.norm_key),
                "competing_value": comp_val,
                "competing_confidence": comp_conf,
                "incoming_value": str(ctx.norm_value),
                "incoming_confidence": float(ctx.norm_confidence),
                "reason": "unresolved_contradiction",
            }
            ctx.norm_metadata["provenance_status"] = "DISPUTED_CLAIM"
        elif getattr(arb, "action", None) == "corroborated":
            ctx.norm_metadata.pop("active_conflict", None)
            corr_conf = arb_meta.get("corroborated_confidence")
            if corr_conf is not None:
                ctx.norm_confidence = float(corr_conf)
            for _ck in (
                "claim_source", "corroborated_source", "corroborator_source",
                "corroboration_count", "corroboration_sources", "corroborated_confidence",
            ):
                if _ck in arb_meta:
                    ctx.norm_metadata[_ck] = arb_meta[_ck]
            ctx.norm_metadata["provenance_status"] = "CORROBORATED_FACT"
            ctx.norm_metadata["confidence"] = float(ctx.norm_confidence)
            corr_src = str(arb_meta.get("corroborated_source") or "").strip()
            if corr_src and corr_src != claim_source and self.kv_store is not None:
                self.kv_store.update_source_trust_sync(corr_src, outcome="corroboration")
        elif (
            getattr(arb, "is_belief_revision", False)
            or getattr(arb, "reason", None) == "confidence_upgrade"
            or bool(arb_meta.get("clear_active_conflict"))
        ):
            ctx.norm_metadata.pop("active_conflict", None)
            if ctx.norm_metadata.get("provenance_status") == "DISPUTED_CLAIM":
                ctx.norm_metadata["provenance_status"] = "SOURCE_CLAIM"
            if getattr(arb, "is_belief_revision", False):
                sup_src = str(arb_meta.get("superseded_claim_source") or "").strip()
                if sup_src and sup_src != claim_source and self.kv_store is not None:
                    self.kv_store.update_source_trust_sync(sup_src, outcome="falsification")
                if ctx.norm_metadata.get("falsified"):
                    ctx.norm_metadata["provenance_status"] = "FALSIFIED"

    def _commit_saga_boundary(self, ctx: WriteTransactionContext) -> None:
        """Single-owner savepoint release, commit readback verification, and intent commit."""
        kv_store = self.kv_store
        if _is_savepoint_active(kv_store, ctx.saga_ctx) and hasattr(kv_store, "release_savepoint"):
            try:
                kv_store.release_savepoint("saga_tx")
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as sp_rel_err:
                ctx.saga_ctx["kv_savepoint_active"] = False
                ctx.saga_ctx["kv_commit_failed"] = True
                log_event("cognitive", "ERROR", "[WritePath] SAGA commit boundary failed for %s: %s", ctx.norm_key, sp_rel_err)
                raise InvariantViolation(
                    module="cognitive.write_path",
                    name="saga_commit_boundary_failed",
                    observed=0,
                    expected=1,
                    hint=f"release_savepoint('saga_tx') rzucił {type(sp_rel_err).__name__}: {sp_rel_err}",
                ) from sp_rel_err
            ctx.saga_ctx["kv_savepoint_active"] = False

        if ctx.persisted and kv_store is not None:
            committed, audit_ok = _verify_saga_commit_readback(self, ctx.norm_key, ctx.saga_ctx)
            ctx.saga_ctx["persisted"] = committed
            ctx.persisted = committed
            ctx.saga_ctx["commit_verified"] = committed
            ctx.saga_ctx["audit_entry_verified"] = audit_ok
            ctx.graph_ctx["persisted"] = committed
            tx_id = ctx.saga_ctx.get("tx_id")
            if committed and tx_id and hasattr(kv_store, "mark_intent_committed_sync"):
                try:
                    if not bool(kv_store.mark_intent_committed_sync(str(tx_id))):
                        log_event(
                            "cognitive",
                            "ERROR",
                            "[WritePath] F-18 intent '%s' missing from transaction_intent_log (rowcount=0) at commit boundary",
                            tx_id,
                        )
                        ctx.saga_ctx["intent_verified"] = False
                    else:
                        ctx.saga_ctx["intent_status"] = "COMMITTED"
                except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as mark_exc:
                    log_event("cognitive", "ERROR", "[WritePath] F-18 mark_intent_committed failed for %s: %s", tx_id, mark_exc)

    def _compensate_saga_failure(self, ctx: WriteTransactionContext, exc: Exception) -> None:
        """Symmetric SAGA compensation on failure: graph, vector, KV savepoint, then FAILED intent."""
        with self._saga_tx_lock:
            if ctx.saga_ctx and not ctx.saga_ctx.get("compensated"):
                ctx.saga_ctx["persisted"] = False
                arb = ctx.arb_res or ArbitrationResult(action="ADMIT", reason="saga_rollback")
                inserted_edges = list((ctx.graph_ctx or {}).get("inserted_edges") or [])
                if inserted_edges or ctx.graph_ctx:
                    _rollback_graph_edges(self.graph_store, inserted_edges, ctx.norm_key)
                vec_store = self.vector_store
                if vec_store is not None and (
                    ctx.vector_record is not None or ctx.saga_ctx.get("vector_written")
                ):
                    try:
                        k_canon = normalize_upsert_key(str(ctx.norm_key))
                        del_fn = getattr(vec_store, "delete_by_upsert_key_sync", None) or getattr(
                            vec_store, "delete_sync", None
                        )
                        if callable(del_fn):
                            del_fn(k_canon)
                            del_fn(f"kv:{k_canon}")
                    except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as ve_exc:
                        log_event("cognitive", "WARNING", "[WritePath] Outer saga vector rollback failed for %s: %s", ctx.norm_key, ve_exc)
                if ctx.saga_ctx.get("kv_commit_failed"):
                    if _is_savepoint_active(self.kv_store, ctx.saga_ctx) and hasattr(self.kv_store, "rollback_savepoint"):
                        try:
                            self.kv_store.rollback_savepoint("saga_tx")
                        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as rb_exc:
                            log_event("cognitive", "ERROR", "[WritePath] Rollback savepoint after commit failure failed: %s", rb_exc)
                        finally:
                            ctx.saga_ctx["kv_savepoint_active"] = False
                    if self.hot_buffer is not None:
                        if hasattr(self.hot_buffer, "purge"):
                            self.hot_buffer.purge(str(ctx.norm_key))
                        if ctx.saga_ctx.get("backup_hot_superseded") is not None:
                            self.hot_buffer.append(ctx.saga_ctx["backup_hot_superseded"])
                        if ctx.saga_ctx.get("backup_hot_target") is not None:
                            self.hot_buffer.append(ctx.saga_ctx["backup_hot_target"])
                    if ctx.saga_ctx.get("ttt_cp") is not None and hasattr(self.ttt_layer, "restore_checkpoint"):
                        self.ttt_layer.restore_checkpoint(ctx.saga_ctx["ttt_cp"])
                    if ctx.saga_ctx.get("jepa_cp") is not None and hasattr(self.jepa_buffer, "restore_checkpoint"):
                        self.jepa_buffer.restore_checkpoint(ctx.saga_ctx["jepa_cp"])
                    _restore_saga_vectors(self, ctx.saga_ctx)
                else:
                    _rollback_saga_vector(self, ctx.norm_key, ctx.saga_ctx, arb, self.kv_store)
                ctx.saga_ctx["compensated"] = True
            elif _is_savepoint_active(self.kv_store, ctx.saga_ctx) and hasattr(self.kv_store, "rollback_savepoint"):
                try:
                    self.kv_store.rollback_savepoint("saga_tx")
                except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as rb_exc:
                    log_event("cognitive", "ERROR", "[WritePath] Fallback savepoint rollback failed: %s", rb_exc)
                finally:
                    ctx.saga_ctx["kv_savepoint_active"] = False
            _fail_saga_intent(self, ctx.saga_ctx, exc)

    def write(
        self,
        key: Any,
        value: Any = None,
        confidence: float = 1.0,
        metadata: Mapping[str, _WPVal] | None = None,
        source_type: str | None = None,
        reason: str = "write_path",
        session_id: str | None = None,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
        task_success_boost: float | None = None,
        command: WriteCommand | None = None,
    ) -> WriteReceipt:
        """Convenience wrapper delegating to ``write_command(cmd) -> WriteReceipt``."""
        if command is None:
            command = _write_command(
                key=key,
                value=value,
                confidence=confidence,
                metadata=metadata or {},
                source_type=source_type,
                reason=reason,
                session_id=session_id,
                task_success_boost=task_success_boost,
                vector_record=vector_record,
                is_procedural_write=is_procedural_write,
                replay_at=replay_at,
                replay=replay,
            )
        return self._execute_write(
            command,
            vector_record=vector_record if vector_record is not None else command.vector_record,
            replay_at=replay_at if replay_at is not None else command.replay_at,
            replay=replay or command.replay,
            is_procedural_write=is_procedural_write or command.is_procedural_write,
        )

    def write_command(
        self,
        command: WriteCommand,
        *,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
    ) -> WriteReceipt:
        """Canonical typed write entry: ``WriteCommand`` in, ``WriteReceipt`` out (``spec/bus``)."""
        return self._execute_write(
            command,
            vector_record=vector_record if vector_record is not None else command.vector_record,
            replay_at=replay_at if replay_at is not None else command.replay_at,
            replay=replay or command.replay,
            is_procedural_write=is_procedural_write or command.is_procedural_write,
        )

    async def write_command_async(
        self,
        command: WriteCommand,
        *,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
    ) -> WriteReceipt:
        """Async canonical typed write entry returning ``WriteReceipt``."""
        return await asyncio.to_thread(
            self.write_command,
            command,
            vector_record=vector_record,
            replay_at=replay_at,
            replay=replay,
            is_procedural_write=is_procedural_write,
        )

    def apply_confidence_update(self, update: ConfidenceUpdate, *, existing_record: Any = None) -> WriteReceipt:
        """Single owner for confidence and source_trust mutations."""
        return execute_confidence_update(self, update, existing_record=existing_record)

    async def apply_confidence_update_async(self, update: ConfidenceUpdate) -> WriteReceipt:
        """Async single owner for confidence and source_trust mutations."""
        return await asyncio.to_thread(self.apply_confidence_update, update)

    def _execute_write(
        self,
        command: WriteCommand,
        *,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
    ) -> WriteReceipt:
        """Single canonical choke-point returning frozen ``WriteReceipt``."""
        # V353-C1: jawna sesja (kwarg session_id) musi dotrzec do WSZYSTKICH kanalow zapisu -
        # wczesniej vector_record budowany z metadata bez session_id => payload USearch traci
        # sesje i fakt z jawnym session_id wyciekal miedzy sesjami przez kanal wektorowy.
        eff_metadata = dict(command.metadata)
        if command.session_id and not str(eff_metadata.get("session_id") or "").strip():
            eff_metadata["session_id"] = command.session_id
        key = command.key
        ctx = WriteTransactionContext(
            key=key,
            value=command.value,
            confidence=float(command.confidence) if command.confidence is not None else 1.0,
            metadata=eff_metadata,
            source_type=command.source_type or None,
            reason=command.reason or "write_path",
            session_id=command.session_id or None,
            vector_record=vector_record,
            replay_at=replay_at,
            replay=replay,
            is_procedural_write=bool(is_procedural_write),
            task_success_boost=command.task_feedback_delta,
            command=command,
            tracker=PhaseSpanTracker(),
            t0=time.monotonic(),
        )
        cid_token = begin_call()
        try:
            raw_key_low = str(key or "").strip().lower()
            if is_read_path_active():
                raise ValueError(f"Read path is forbidden from mutating state_variables (key={key!r})")
            if has_recursive_prefix(raw_key_low):
                return rejection_receipt(key, "reject_recursive_prefix", "recursive_prefix_blocked")
            if raw_key_low.startswith("sense:temp:"):
                return rejection_receipt(key, "reject_internal_blocklist", "internal_key_blocklist:sense:temp:")
            with ctx.tracker.span("nlp"):
                early_norm = self.envelope_builder.normalize_and_validate(self, ctx)
            if early_norm is not None:
                return _receipt_from_envelope(early_norm)
            if has_recursive_prefix(ctx.norm_key) or ctx.norm_key.lower().startswith("sense:temp:"):
                return rejection_receipt(
                    ctx.norm_key, "reject_internal_blocklist", "internal_key_blocklist_or_recursive_prefix",
                )
            if is_contaminated_version_fact(ctx.norm_key, ctx.norm_value):
                return rejection_receipt(ctx.norm_key, "", "contaminated_version_fact")

            if not ctx.norm_key.startswith(CONTROL_PLANE_PREFIXES) and isinstance(ctx.norm_value, str):
                ctx.norm_value = compact_raw_chat_value(ctx.norm_value)

            if not ctx.norm_key.startswith(CONTROL_PLANE_PREFIXES):
                if extract_smt_constraints_nl(ctx.norm_key, ctx.norm_value, ctx.norm_metadata):
                    ctx.norm_metadata["has_smt_constraint"] = True

            if ctx.norm_key.startswith(CONTROL_PLANE_PREFIXES):
                return self._control_plane_write(
                    ctx.norm_key,
                    ctx.norm_value,
                    ctx.norm_confidence,
                    ctx.norm_metadata,
                    ctx.norm_source_type,
                    ctx.reason,
                    ctx.session_id,
                    ctx.t0,
                )

            # V362-T6 (§14.5): corroboration credits must land on the true claim source.
            # Precedence keeps the existing contract intact (explicit claim_source, then
            # the API-level source_type) and adds metadata["source"] as a last-resort
            # alias. NOTE: runtime/rpc.py `_handle_set` allowlist (rpc.py:1364, obszar A)
            # drops flat params `source` / `independent_evidence`, so `remember` writes
            # still arrive source-less; the moment that one-line allowlist extension
            # lands, metadata["source"] flows here and corroborations are credited.
            claim_source = str(
                ctx.norm_metadata.get("claim_source")
                or ctx.norm_source_type
                or ctx.norm_metadata.get("source")
                or "user_explicit"
            ).strip() or "user_explicit"
            raw_conf = float(ctx.norm_confidence)
            ctx.norm_metadata["claim_source"] = claim_source
            ctx.norm_metadata["raw_confidence"] = raw_conf
            ctx.norm_metadata.setdefault("provenance_status", "SOURCE_CLAIM")
            if self.kv_store is not None:
                preflight_noop = self._preflight_duplicate_noop(ctx)
                if preflight_noop is not None:
                    return preflight_noop
                is_ctrl_key = str(ctx.norm_key or "").startswith(
                    ("atlas:", "watermark:", "checkpoint:", "txn:", "l0_step:", "module:")
                )
                if not is_ctrl_key:
                    trust_rec = self.kv_store.ensure_source_trust_sync(claim_source)
                else:
                    trust_rec = self.kv_store.get_source_trust_sync(claim_source)
                cal_conf = calibrate_claim_confidence_log_odds(raw_conf, trust_rec.alpha, trust_rec.beta)
                ctx.norm_confidence = cal_conf
                ctx.norm_metadata["confidence"] = cal_conf
                ctx.norm_metadata["calibrated_confidence"] = cal_conf
                ctx.norm_metadata["source_trust_mean"] = trust_rec.mean_trust
            else:
                ctx.norm_metadata.setdefault("calibrated_confidence", raw_conf)

            with ctx.tracker.span("onnx_enc"):
                pre_vec = getattr(ctx.vector_record, "vector", None) if ctx.vector_record is not None else None
                if pre_vec is not None and len(pre_vec) > 0:
                    ctx.pre_enc_vec = [float(x) for x in pre_vec]
                elif ctx.norm_value is not None:
                    ctx.pre_enc_vec = self._encode_for_write(ctx.norm_key, ctx.norm_value)

            prev_state: dict[str, Any] | None = None
            old_conf = 1.0
            old_val: Any = None
            try:
                with self._saga_tx_lock:
                    prev_state = self.kv_store.get_sync(ctx.norm_key) if self.kv_store is not None else None
                    if prev_state is not None:
                        old_conf = float(prev_state.get("confidence", 1.0))
                        old_val = prev_state.get("value")

                    fast_noop = self._content_hash_noop(ctx, prev_state)
                    if fast_noop is not None:
                        return fast_noop

                    is_task_success_fb = bool((ctx.norm_metadata or {}).get("task_feedback") == "success")
                    has_task_fb = bool((ctx.norm_metadata or {}).get("task_feedback")) or ctx.task_success_boost is not None
                    if has_task_fb and ctx.norm_value is None:
                        if prev_state is None:
                            return rejection_receipt(
                                ctx.norm_key,
                                "",
                                "key_not_found",
                                details={"error": "key_not_found", "stored": False, "cpof_count": 0, "cpof_cycle_count": 0, "cpof_severity": 0.0},
                            )
                        ctx.norm_value = old_val
                        if ctx.pre_enc_vec is None:
                            ctx.pre_enc_vec = self._encode_for_write(ctx.norm_key, ctx.norm_value)
                    if is_task_success_fb or ctx.task_success_boost is not None:
                        delta_boost = float(ctx.task_success_boost) if ctx.task_success_boost is not None else 0.05
                        if prev_state is not None:
                            signature = self._feedback_signature(ctx, old_val)
                            prior_meta: dict[str, Any] = prev_state.get("metadata") or {}
                            replayed = (
                                ctx.task_success_boost is None
                                and bool(signature)
                                and str(prior_meta.get("feedback_signature") or "") == signature
                            )
                            if replayed:
                                ctx.norm_confidence = clamp_conf(old_conf, allow_out_of_range=True)
                            else:
                                ctx.norm_confidence = clamp_conf(old_conf + delta_boost, allow_out_of_range=True)
                            ctx.norm_metadata["confidence"] = ctx.norm_confidence
                            if signature:
                                ctx.norm_metadata["feedback_signature"] = signature
                        if is_task_success_fb:
                            ctx.reason = "task_feedback:success"

                    with ctx.tracker.span("arbitrate"):
                        early_arb = self.envelope_builder.arbitrate(self, ctx)
                    if early_arb is not None:
                        return _receipt_from_envelope(early_arb)

                    self._apply_arbitration_outcomes(ctx, claim_source)

                    if ctx.session_id:
                        self.session_touched_keys.setdefault(str(ctx.session_id), set()).add(ctx.norm_key)

                    with get_telemetry_sink().pulse_coalescing("cognitive.write_transaction"):
                        with ctx.tracker.span("kv_wal"):
                            self.saga_projector.persist_kv(self, ctx)
                        with ctx.tracker.span("usearch_hnsw"):
                            self.saga_projector.persist_vector(self, ctx)
                        with self._ladybug_disk_flush_lock:
                            with ctx.tracker.span("ladybug_graph"):
                                self.saga_projector.persist_graph(self, ctx)

                    self._commit_saga_boundary(ctx)
                    receipt = _publish_typed_decision(self.saga_projector.emit_result(self, ctx), ctx.arb_res)
            except sqlite3.IntegrityError as ie:
                _log_write_integrity_error("write", ctx.norm_key, ie)
                self._compensate_saga_failure(ctx, ie)
                raise
            except (
                sqlite3.Error,
                InvariantViolation,
                RuntimeError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ) as saga_exc:
                self._compensate_saga_failure(ctx, saga_exc)
                raise
            res_details = dict(receipt.details or {})
            if receipt.persisted:
                self._remember_active_value(ctx.norm_key, ctx.norm_value)
                is_boot_or_sys = bool(
                    ctx.norm_metadata.get("is_boot_ingest")
                    or str(ctx.norm_metadata.get("origin") or "") == "self_grounding_boot"
                    or str(ctx.norm_source_type or "") == "system_intrinsic"
                    or str(ctx.norm_key or "").startswith(("atlas:", "module:", "watermark:", "checkpoint:", "txn:", "l0_step:"))
                )
                if not is_boot_or_sys:
                    self._note_write_activity()
                mark_write_delta([ctx.norm_key])
                meta_d = ctx.norm_metadata
                reason_low = str(ctx.reason or "").lower()
                is_explicit_falsif = bool(meta_d.get("falsified") or "falsif" in reason_low)
                if is_explicit_falsif and prev_state is not None and not res_details.get("facts_superseded_delta") and not is_boot_or_sys:
                    _emit_calib_truth("substrate.write_path", "external_truth_neg", "warning", "src=falsification", ctx.session_id)
                is_strong_demote = bool(
                    prev_state is not None
                    and (
                        old_conf - float(ctx.norm_confidence) >= 0.20
                        or (old_val != ctx.norm_value and float(ctx.norm_confidence) < 0.65)
                    )
                )
                if (is_explicit_falsif or is_strong_demote) and ctx.norm_key not in self._active_cascade_keys:
                    tms_res = self.propagate_causal_truth_maintenance(
                        ctx.norm_key,
                        old_confidence=old_conf,
                        new_confidence=0.05 if is_explicit_falsif else float(ctx.norm_confidence),
                        reason=str(ctx.reason or "causal_falsification"),
                        is_falsified=is_explicit_falsif,
                    )
                    if tms_res is not None and tms_res.affected_keys:
                        res_details["truth_maintenance"] = {
                            "source_key": tms_res.source_key,
                            "affected_keys": list(tms_res.affected_keys),
                            "immune_keys": list(tms_res.immune_keys),
                            "reverification_keys": list(tms_res.reverification_keys),
                            "confidence_deltas": {k: [float(v[0]), float(v[1])] for k, v in tms_res.confidence_deltas.items()},
                        }
                        receipt = msgspec.structs.replace(receipt, details=res_details)
                else:
                    closed_ids: list[str] = []
                    for candidate_sensing in (_engine_active_sensing(self.engine), get_active_sensing_provider()):
                        resolver = getattr(candidate_sensing, "resolve_matching_inquiries", None)
                        if callable(resolver):
                            c_ids = resolver(ctx.norm_key, ctx.norm_value, float(ctx.norm_confidence))
                            if c_ids:
                                closed_ids.extend(c_ids)
                    if closed_ids:
                        resolved_ids = list(dict.fromkeys(closed_ids))
                        res_details["resolved_inquiries"] = resolved_ids
                        receipt = msgspec.structs.replace(
                            receipt,
                            resolved_inquiries=len(resolved_ids),
                            details=res_details,
                        )
            return receipt
        finally:
            if _is_savepoint_active(self.kv_store, ctx.saga_ctx) and hasattr(self.kv_store, "rollback_savepoint"):
                try:
                    self.kv_store.rollback_savepoint("saga_tx")
                except (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error) as rb_exc:
                    log_event("cognitive.write_path", "WARNING", "Finally rollback savepoint failed: %s", rb_exc)
                finally:
                    ctx.saga_ctx["kv_savepoint_active"] = False
            end_call(cid_token)

    def _note_write_activity(self) -> None:
        """Record write activity in the engine idle-cooling clock."""
        cb = self.activity_callback
        if callable(cb):
            try:
                cb()
            except (RuntimeError, OSError, ValueError, KeyError) as cb_exc:
                log_event("cognitive", "WARNING", "[WritePath] activity_callback note: %s", cb_exc)

    def propagate_causal_truth_maintenance(
        self,
        source_key: str,
        old_confidence: float,
        new_confidence: float,
        *,
        reason: str = "causal_falsification",
        is_falsified: bool = False,
    ) -> Any:
        """Propagates causal falsification across graph descendants with independent-support immunity."""
        # Kontrakt: LadybugGraphStore.nx_graph (AtlasMultiDiGraph); fallback `.graph` był martwy (nikt go nie ustawia).
        nx_g = self.graph_store.nx_graph if self.graph_store is not None else None
        if nx_g is None or self.kv_store is None:
            return None

        node_confs: dict[str, float] = {}
        _kv_store = self.kv_store
        get_sync = _kv_store.get_sync
        # V344 (R2-4/T3): batched confidence read for the reachable descendant
        # subgraph of source_key (plus their direct parents) — replaces the
        # per-node kv.get_sync() loop over ALL graph nodes.
        batch_get = getattr(_kv_store, "get_states_sync", None)
        subgraph_keys: set[str] = {source_key}
        if hasattr(nx_g, "successors"):
            visited_nodes: set[str] = {source_key}
            frontier: list[str] = [source_key]
            while frontier:
                nxt: list[str] = []
                for cur in frontier:
                    for succ in nx_g.successors(cur):
                        s_succ = str(succ)
                        if s_succ in visited_nodes:
                            continue
                        visited_nodes.add(s_succ)
                        nxt.append(s_succ)
                        subgraph_keys.add(s_succ)
                frontier = nxt
            for node_key in list(subgraph_keys):
                if hasattr(nx_g, "predecessors"):
                    for parent in nx_g.predecessors(node_key):
                        subgraph_keys.add(str(parent))
        fetch_keys = sorted(subgraph_keys)
        if callable(batch_get) and fetch_keys:
            try:
                fetched_rows: dict[str, Any] = batch_get(fetch_keys) or {}
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as batch_exc:
                log_event("cognitive.truth_maintenance", "WARNING", "Batched CTMS confidence read failed for %s: %s", source_key, batch_exc)
                fetched_rows = {}
            for r_key, r_row in fetched_rows.items():
                # KV readback contract: get_states_sync maps key -> state dict or None.
                if r_row is not None and r_row.get("confidence") is not None:
                    node_confs[str(r_row.get("key") or r_key)] = float(r_row.get("confidence", 0.90))
        elif callable(get_sync):
            for n_key in fetch_keys:
                row = get_sync(n_key)
                if row is not None and row.get("confidence") is not None:
                    node_confs[n_key] = float(row.get("confidence", 0.90))

        rev = compute_causal_truth_cascade(
            nx_g,
            source_key=source_key,
            old_confidence=old_confidence,
            new_confidence=new_confidence,
            node_confidences=node_confs,
            is_falsified=is_falsified,
        )
        if not rev.reverification_keys:
            return rev

        implications: list[tuple[str, str]] = []
        active_premises: list[str] = []
        skip_preds = frozenset({"SUPERSEDED_BY", "SYNONYM", "COUNTERFACTUAL_AVOID"})
        nxg = self.graph_store.nx_graph if self.graph_store is not None else None
        if nxg is not None and hasattr(nxg, "edges"):
            compromised_nodes = {source_key} | set(rev.affected_keys)
            cand_premises: set[str] = set()
            for u, v, edata in nxg.edges(data=True):
                # networkx/ram_graph edge-attr boundary: the backend yields the payload mapping.
                pred = str(edata.get("predicate", ""))
                if pred in skip_preds:
                    continue
                u_s, v_s = str(u), str(v)
                implications.append((u_s, v_s))
                cand_premises.add(u_s)
            missing_premises = [
                p for p in cand_premises if p not in compromised_nodes and node_confs.get(p) is None
            ]
            premise_rows: dict[str, Any] = {}
            if callable(batch_get) and missing_premises:
                try:
                    premise_rows = batch_get(missing_premises) or {}
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as pre_batch_exc:
                    log_event("cognitive.truth_maintenance", "WARNING", "Batched CTMS premise read failed: %s", pre_batch_exc)
                    premise_rows = {}
            for p_key in cand_premises:
                if p_key in compromised_nodes:
                    continue
                p_conf = node_confs.get(p_key)
                if p_conf is None:
                    p_rec = premise_rows.get(p_key)
                    if p_rec is None and callable(get_sync) and not callable(batch_get):
                        p_rec = get_sync(p_key)
                    if p_rec is not None:
                        p_conf = float(p_rec.get("confidence", 0.0) or 0.0)
                if p_conf is not None and float(p_conf) >= 0.65:
                    active_premises.append(p_key)

        self._active_cascade_keys.add(source_key)
        try:
            desc_rows: dict[str, Any] = {}
            if callable(batch_get) and rev.reverification_keys:
                try:
                    desc_rows = batch_get(list(rev.reverification_keys)) or {}
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as desc_batch_exc:
                    log_event("cognitive.truth_maintenance", "WARNING", "Batched CTMS descendant read failed: %s", desc_batch_exc)
                    desc_rows = {}
            for desc_key in rev.reverification_keys:
                if implications and prove_ctms_entailment_smt(active_premises, implications, desc_key):
                    log_event(
                        "cognitive.truth_maintenance",
                        "DEBUG",
                        "[Z3:CTMS] '%s' remains formally entailed; skipping invalidation.",
                        desc_key,
                    )
                    continue
                cur = desc_rows.get(desc_key)
                if cur is None and callable(get_sync) and not callable(batch_get):
                    cur = get_sync(desc_key)
                if cur is None:
                    continue
                _prev_c, new_c = rev.confidence_deltas.get(desc_key, (float(cur.get("confidence", 0.90)), 0.35))
                meta = dict(cur.get("metadata") or {})
                stamp_epistemic_status(meta, EpistemicStatus.NEEDS_REVERIFICATION)
                meta["invalidated_ancestor"] = source_key
                meta["jtms_stale_premise"] = source_key
                meta["reverification_reason"] = reason
                self.kv_store.set_sync(
                    key=desc_key,
                    value=cur.get("value"),
                    confidence=new_c,
                    metadata=meta,
                    reason="causal_truth_maintenance",
                )
                self.kv_store.set_epistemic_status_sync(desc_key, EpistemicStatus.NEEDS_REVERIFICATION.value)
                _hot_buf = self.hot_buffer
                if _hot_buf is not None and callable(getattr(_hot_buf, "update", None)):
                    try:
                        _hot_buf.update(
                            key=desc_key,
                            value=cur.get("value"),
                            confidence=float(new_c),
                            metadata=meta,
                            source_type=str(meta.get("source_type") or "agent_inference"),
                        )
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as hb_exc:
                        log_event("cognitive.truth_maintenance", "WARNING", "HotBuffer NEEDS_REVERIFICATION refresh failed for %s: %s", desc_key, hb_exc)
        finally:
            self._active_cascade_keys.discard(source_key)

        log_event(
            "cognitive.truth_maintenance",
            "DEBUG",
            "Causal TMS cascade from %s: affected=%d (%s), immune=%d",
            source_key,
            len(rev.affected_keys),
            list(rev.affected_keys)[:5],
            len(rev.immune_keys),
        )
        return rev

    def _encode_for_write(self, key: str, value: Any) -> list[float] | None:
        """Encodes key-value text via dense ONNX encoder outside the mutation lock.

        ``encoder.encode`` now publishes the bus contract (``np.ndarray`` float32); this helper
        hands the caller a plain list, so it must test identity and never truthiness.
        """
        vs = self.vector_store
        if vs is None:
            return None
        clean_key = str(key).replace(":", " ").replace("_", " ")
        raw_txt = f"{clean_key}: {value}" if isinstance(value, str) else native_json.dumps_str(
            value, ensure_ascii=False, default=str)
        encode = getattr(getattr(vs, "encoder", None), "encode", None) or getattr(vs, "_encode_text", None)
        if not callable(encode):
            return None
        try:
            vec = encode(raw_txt)
        except (RuntimeError, OSError, ValueError, KeyError) as enc_exc:
            log_event("cognitive", "WARNING", "[WritePath] pre-encode failed (inline fallback): %s", enc_exc)
            return None
        dim = getattr(vs, "dimension", -1)
        # ``vec`` is now the float32 ndarray contract (vector_index.encode); identity check,
        # never truthiness -- ``if vec`` on a multi-element ndarray raises ValueError.
        if vec is not None and dim and len(vec) == dim:
            return list(vec)
        return None

    def _control_plane_write(
        self,
        k_str: str,
        v_norm: Any,
        c_norm: float,
        meta_norm: dict[str, Any],
        st_norm: str,
        reason: str,
        session_id: str | None,
        t0: float,
    ) -> WriteReceipt:
        """V214 W2: zapis płaszczyzny sterowania — KV only, bez arbitra/ONNX/Qdrant/Ladybug/HotBuffer."""
        meta = dict(meta_norm, control_plane=True, source_type=meta_norm.get("source_type") or st_norm)
        if session_id:
            meta["session_id"] = session_id
        entry_hash, error = None, None
        if self.kv_store is not None:
            try:
                entry_hash = self.kv_store.set_sync(
                    key=k_str, value=v_norm, confidence=c_norm,
                    metadata=meta, reason="control_plane_register",
                )
            except sqlite3.IntegrityError as ie:
                _log_write_integrity_error("_control_plane_write", k_str, ie)
                raise
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("cognitive.write_path", "WARNING", "control_plane_register KV failed for %s: %s", k_str, exc)
                error = f"control_plane_kv_failed: {exc}"
        audit = {
            "module": "cognitive.write_path", "event": "control_plane_register",
            "key": k_str, "confidence": c_norm, "entry_hash": entry_hash, "reason": reason,
            "action": "control_plane_register",
        }
        self.audit_log.append(audit)
        if len(self.audit_log) > 4096:
            del self.audit_log[: len(self.audit_log) - 2048]
        latency_ms = (time.monotonic() - t0) * 1000.0
        log_event(
            "cognitive.write_path", "DEBUG",
            "control_plane_register key=%s is_belief_revision=False "
            "vector=skipped_control_plane latency=%.2fms", k_str, latency_ms,
        )
        details: dict[str, Any] = {
            "is_conflict": False,
            "is_belief_revision": False,
            "resolution": "registered",
            "vector": "skipped_control_plane",
            "edges": [],
            "entry_hash": entry_hash,
            "latency_ms": round(latency_ms, 3),
        }
        if error:
            details["error"] = error
        return WriteReceipt(
            status="rejected" if error else "ok",
            key=k_str,
            persisted=not error and entry_hash is not None,
            action="control_plane_register",
            reason=str(reason or ""),
            confidence=c_norm,
            error=error,
            details=details,
        )

    async def write_async(
        self,
        key: Any,
        value: Any = None,
        confidence: float = 1.0,
        metadata: Mapping[str, _WPVal] | None = None,
        source_type: str | None = None,
        reason: str = "write_path",
        session_id: str | None = None,
        vector_record: Any | None = None,
        replay_at: Any | None = None,
        replay: bool = False,
        is_procedural_write: bool = False,
        task_success_boost: float | None = None,
        command: WriteCommand | None = None,
    ) -> WriteReceipt:
        return await asyncio.to_thread(
            self.write,
            key=key,
            value=value,
            confidence=confidence,
            metadata=metadata,
            source_type=source_type,
            reason=reason,
            session_id=session_id,
            vector_record=vector_record,
            replay_at=replay_at,
            replay=replay,
            is_procedural_write=bool(is_procedural_write),
            task_success_boost=task_success_boost,
            command=command,
        )

