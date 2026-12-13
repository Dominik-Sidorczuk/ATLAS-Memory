"""Ring 2 (substrate): Epistemic Write Transaction Context, Doyle JTMS & Saga Projector."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    CausalEdge,
    ConfidenceUpdate,
    EpistemicStatus,
    WriteCommand,
    WriteReceipt,
    as_float32_vector,
    record_epistemic_status,
    resolve_epistemic_status,
    stamp_epistemic_status,
)
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.events import ModuleEvent, make_cid, make_eid
from atlas_memory.spec.models import ArbitrationResult, MemoryRecord, clamp_conf, normalize_eav_key
from atlas_memory.spec.protocols import (
    DualNodeGraphStoreProtocol,
    PhaseSpanTracker,
    current_request_context,
    current_session_id,
    emit_typed_event,
    get_telemetry_sink,
)
from atlas_memory.spec.protocols import (
    emit_log_event as log_event,
)
from atlas_memory.spec.text import (
    TECH_ID_SPAN_RE as _TECH_ID_SPAN_RE,
)
from atlas_memory.spec.text import (
    DomainProfileRegistry,
    analyze_epistemic_text,
    is_delete_protected,
    is_valid_graph_entity,
)
from atlas_memory.spec.text import (
    check_discourse_garbage_subject as is_discourse_garbage_subject,
)
from atlas_memory.substrate.saga_compensation import (
    _backup_saga_vector,
    _dispatch_vector_store_insert,
    _is_savepoint_active,
    _restore_saga_hot_entry,
    _restore_saga_vector,
    _rollback_saga_vector,
    safe_run_coro,
)
from atlas_memory.substrate.vector_index import normalize_upsert_key

"""Transaction typestate and domain orchestration components for ATLAS EpistemicWritePath."""

_TxVal = str | int | float | bool | list[str] | list[float] | tuple[str, Any] | dict[str, str | int | float | bool | list[str] | None] | None
_TxDict = dict[str, _TxVal]


def rejection_receipt(
    key: Any,
    action: str,
    reason: str,
    *,
    status: str = "rejected",
    details: Mapping[str, _TxVal] | None = None,
) -> WriteReceipt:
    """Typed receipt of a write that persisted NOTHING (reject / block / pre-flight refusal)."""
    d = dict(details) if details else {"stored": False, "cpof_count": 0, "cpof_cycle_count": 0, "cpof_severity": 0.0}
    return WriteReceipt(
        status=str(status),
        key=str(key or ""),
        persisted=False,
        action=str(action or ""),
        reason=str(reason or ""),
        epistemic_status=EpistemicStatus.ACTIVE,
        error=d.get("error"),
        details=d,
    )


def execute_confidence_update(
    write_path: Any,
    update: ConfidenceUpdate,
    *,
    existing_record: Any = None,
) -> WriteReceipt:
    """Single owner of confidence & source_trust mutations across ATLAS."""
    kv_store = getattr(write_path, "kv_store", None)
    key = str(update.key or "").strip()
    trust_updated = False
    if update.source_id and update.source_trust_outcome and kv_store is not None:
        trust_fn = getattr(kv_store, "update_source_trust_sync", None)
        if callable(trust_fn):
            trust_fn(str(update.source_id), outcome=str(update.source_trust_outcome))
            trust_updated = True
    if not key:
        return WriteReceipt(
            status="ok",
            key="",
            persisted=trust_updated,
            action="source_trust_update",
            reason=update.reason,
            details={"source_trust_updated": trust_updated},
        )
    existing = existing_record
    if existing is None:
        existing = kv_store.get_sync(key) if (kv_store is not None and hasattr(kv_store, "get_sync")) else None
    if existing is None:
        return rejection_receipt(
            key,
            "confidence_update_noop",
            "key_not_found",
            status="no_op",
            details={"applied": False, "key": key, "source_trust_updated": trust_updated},
        )
    old_conf = float(existing.get("confidence", 1.0))
    if update.confidence is not None:
        new_conf = clamp_conf(float(update.confidence), allow_out_of_range=True)
    elif update.delta is not None:
        new_conf = clamp_conf(old_conf + float(update.delta), allow_out_of_range=True)
    else:
        new_conf = old_conf
    meta = dict(existing.get("metadata") or {})
    for mk, mv in update.metadata_patch:
        meta[mk] = mv
    eff_status = update.epistemic_status if update.epistemic_status is not None else record_epistemic_status(existing)
    if update.epistemic_status is not None:
        stamp_epistemic_status(meta, eff_status)
    if update.task_success is not None:
        meta["task_feedback"] = "success" if update.task_success else "failure"
        signed_delta = float(update.delta) if update.delta is not None else (0.05 if update.task_success else -0.05)
        cmd = WriteCommand(
            key=key,
            value=existing.get("value", ""),
            confidence=new_conf,
            source_type=str(update.source_id or meta.get("source_type") or "user_explicit"),
            claim_source=str(meta.get("claim_source") or update.source_id or "user_explicit"),
            session_id=str(update.session_id or meta.get("session_id") or "default"),
            reason=update.reason,
            status=eff_status,
            task_feedback_delta=signed_delta,
            metadata=meta,
        )
        return write_path.write_command(cmd)
    val = existing.get("value")
    if hasattr(write_path, "apply_epistemic_update") and kv_store is not None:
        write_path.apply_epistemic_update(
            key,
            val,
            confidence=new_conf,
            metadata=meta,
            reason=update.reason,
            epistemic_status=eff_status.value if update.epistemic_status is not None else None,
            hot_buffer=getattr(write_path, "hot_buffer", None),
        )
    elif kv_store is not None and hasattr(kv_store, "set_sync"):
        kv_store.set_sync(key=key, value=val, confidence=new_conf, metadata=meta, reason=update.reason)
        if update.epistemic_status is not None and hasattr(kv_store, "set_epistemic_status_sync"):
            kv_store.set_epistemic_status_sync(key, eff_status.value)
    return WriteReceipt(
        status="ok",
        key=key,
        persisted=True,
        action="confidence_update",
        reason=update.reason,
        confidence=new_conf,
        epistemic_status=eff_status,
        details={"previous_confidence": old_conf, "source_trust_updated": trust_updated},
    )


def _emit_calib_truth(
    subsystem: str, event_kind: str, outcome: str, detail: str, session_id: str | None = None
) -> None:
    """CALIB:TRUTH: best-effort typed echo of external truth about a previously recalled context."""
    req = current_request_context()
    try:
        emit_typed_event(ModuleEvent(
            eid=make_eid(), cid=req.cid or make_cid(),
            session_id=str(session_id or req.session_id or current_session_id() or "hermes_default"),
            subsystem=subsystem, level="info", tag="CALIB:TRUTH", event_kind=event_kind,
            outcome=outcome, detail=detail, epoch_s=round(time.time(), 3),
        ))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as emit_exc:
        log_event(subsystem, "WARNING", "[CALIB:TRUTH] %s emit failed: %s", event_kind, emit_exc)

_GENERIC_PREDICATES: frozenset[str] = frozenset(
    {"relates_to", "leads_to", "state_is", "state_value", "has_value", "is", "has"}
)
_BOOT_INGEST_REASONS: frozenset[str] = frozenset(
    {
        "mnemosyne_ingest",
        "sync_memory_md",
        "sync_memory_md_update",
        "memory_md_ingest",
        "user_md_ingest",
        "self_grounding_boot",
        "self_grounding_heal_f64",
    }
)


def _fail_saga_intent(write_path: Any, saga_ctx: dict[str, Any], exc: Exception) -> None:
    """V330-B (F-18): PENDING → FAILED z powodem — part of the SAGA rollback flow."""
    tx_id = saga_ctx.get("tx_id")
    if not tx_id:
        return
    kv = getattr(write_path, "kv_store", None)
    if kv is None or not hasattr(kv, "mark_intent_failed_sync"):
        return
    try:
        updated = bool(kv.mark_intent_failed_sync(str(tx_id), f"{type(exc).__name__}: {exc}"))
    except (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error) as mark_exc:
        log_event("cognitive", "ERROR", "[WritePath] F-18 mark_intent_failed failed for %s: %s", tx_id, mark_exc)
        return
    if not updated:
        log_event("cognitive", "ERROR", "[WritePath] F-18 intent '%s' not found in transaction_intent_log (rowcount=0) during failure marking", tx_id)
        return
    saga_ctx["intent_status"] = "FAILED"

def _verify_vector_indexed(write_path: Any, key: str, vector_record: Any) -> bool:
    """V330-B (F-07): realna obecność rekordu w indeksie USearch (odczyt z indeksu/store, nie bool() sygnałów)."""
    vs = getattr(write_path, "vector_store", None)
    if vs is None or vector_record is None:
        return False
    norm_key = normalize_upsert_key(str(key))
    # V330-B (F-07/m6): readback = fizyczne członkostwo punktu w indeksie (Index.__contains__).
    # Store'y bez wglądu w indeks (tylko RAM/cache) pozostają na starszej ścieżce odczytu.
    contains = getattr(vs, "contains_key_sync", None)
    if callable(contains):
        try:
            return bool(contains(norm_key))
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as vec_exc:
            log_event("cognitive", "WARNING", "[WritePath] F-07 index membership check failed for %s: %s", key, vec_exc)
            return False
    try:
        getter = getattr(vs, "get_vector_sync", None)
        if callable(getter) and (getter(norm_key) is not None or getter(str(key)) is not None):
            return True
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as vec_exc:
        log_event("cognitive", "WARNING", "[WritePath] F-07 vector presence check failed for %s: %s", key, vec_exc)
        return False
    return False

def _verify_saga_commit_readback(write_path: Any, key: str, saga_ctx: dict[str, Any]) -> tuple[bool, bool]:
    """V330-B (F-05/F-06): committed=True wyłącznie po realnym SELECT z bazy po granicy commitu.

    Zwraca (kv_committed, audit_entry_verified) — prawda w bajtach, nie sygnały z RAM.
    """
    kv = getattr(write_path, "kv_store", None)
    if kv is None:
        return False, False
    try:
        row = kv.get_sync(str(key))
    except (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error) as rb_exc:
        log_event("cognitive", "WARNING", "[WritePath] F-05 commit readback failed for %s: %s", key, rb_exc)
        return False, False
    if not row:
        return False, False
    entry_hash = saga_ctx.get("entry_hash")
    audit_ok = False
    if entry_hash and hasattr(kv, "audit_entry_count_sync"):
        try:
            audit_ok = int(kv.audit_entry_count_sync(str(entry_hash))) == 1
        except (RuntimeError, OSError, ValueError, KeyError, sqlite3.Error) as a_exc:
            log_event("cognitive", "WARNING", "[WritePath] F-06 audit readback failed for %s: %s", key, a_exc)
            audit_ok = False
    return True, audit_ok

def is_lexically_grounded_entity(
    key: Any, val: Any = None, metadata: Mapping[str, _TxVal] | None = None,
) -> tuple[bool, str]:
    """Heuristic & Lexical Grounding Check via unified graph entity validator."""
    key_str = str(key or "").strip()
    if not key_str:
        return False, "empty_key"
    if any(sep in key_str for sep in (":", "/", ".")) and len(key_str.split(":")[0]) > 1:
        if key_str.startswith(("hermes:memory_md:", "hermes:user_md:")):
            return True, "namespaced_memory_doc"
        leaf = key_str.rsplit(":", 1)[-1].strip()
        if len(leaf) > 80:
            return False, f"oversized_namespaced_leaf: '{leaf[:40]}...'"
        if not leaf.isdigit() and is_discourse_garbage_subject(leaf):
            return False, f"discourse_garbage_namespaced_leaf: '{leaf}'"
        return True, "namespaced_entity"
    # V215 (W1): techniczne identyfikatory (Snake/Camel/PascalCase) są dozwolonymi encjami
    if 5 <= len(key_str) <= 48 and " " not in key_str and ":" not in key_str and _TECH_ID_SPAN_RE.fullmatch(key_str):
        return True, "technical_identifier"
    clean = key_str.lower()
    val_clean = str(val or "").strip().strip("\"'").lower()
    meta = metadata or {}
    if val_clean in ("nie", "tak", "no", "yes", "true", "false", "ok") and not bool(
        meta.get("predicate") or meta.get("relation")
    ):
        return False, f"ungrounded_discourse_affirmation_or_negation: '{clean}'='{val_clean}'"
    if not is_valid_graph_entity(key_str):
        return False, f"invalid_entity: '{clean}'"
    clean_norm = re.sub(r"[\s\-]+", "_", clean)
    segs = [s_ for s_ in clean_norm.split("_") if s_]
    if clean.startswith("entity_") and len(segs) >= 2:
        return True, "structural_identifier"
    reg = DomainProfileRegistry.get_instance()
    known = set(reg.get_all_developer_tools()) | {
        str(e.get("canonical_id", "")).lower() for e in reg.get_all_entities()
    }
    if clean in known:
        return True, "domain_registry_entity"
    has_struct = (key_str != clean) or bool(re.search(r"\d", key_str))
    if "_" not in clean_norm and has_struct:
        return True, "structural_identifier"
    if "_" not in clean_norm and clean.isalpha():
        return False, f"ungrounded_bare_token: '{clean}'"
    if len(segs) >= 2 and all(is_valid_graph_entity(s_) for s_ in segs if not re.fullmatch(r"\d+", s_)):
        return True, "grounded"
    return False, f"ungrounded_flat_key: '{clean}'"

def compute_edge_entropy_score(
    edge: CausalEdge,
    existing_nodes: set[str],
    seen_targets: set[str],
) -> float:
    """Computes edge semantic entropy score based on predicate specificity and entity structural novelty."""
    obj_str = str(edge.target).strip()
    pred_str = str(edge.predicate).strip().lower()
    is_novel_entity = 1.0 if (obj_str not in existing_nodes and obj_str not in seen_targets) else 0.0
    seen_targets.add(obj_str)
    if pred_str in _GENERIC_PREDICATES:
        pred_spec = 0.15
    else:
        pred_spec = min(1.0, 0.55 + 0.45 * min(1.0, len(pred_str) / 18.0))
    struct_bonus = 0.35 if any(ch in obj_str for ch in (":", "_", "/", "-")) else 0.0
    len_bonus = min(0.65, len(obj_str) / 32.0)
    obj_spec = min(1.0, struct_bonus + len_bonus)
    specificity_weight = 0.6 * pred_spec + 0.4 * obj_spec
    return float(edge.weight) * (1.0 + 0.5 * is_novel_entity + 0.3 * specificity_weight)

def enforce_entropy_budget(
    candidate_edges: list[CausalEdge],
    key: str = "",
    max_allowed: int = 12,
    graph_store: Any = None,
) -> list[CausalEdge]:
    """Enforces hard entropy guillotine on candidate edges using information-product ranking."""
    existing_nodes: set[str] = set()
    nx_g = getattr(graph_store, "nx_graph", None) if graph_store is not None else None
    if nx_g is not None and hasattr(nx_g, "nodes"):
        existing_nodes = {str(n) for n in nx_g.nodes()}
    seen_targets: set[str] = set()
    scored_edges: list[tuple[float, int, CausalEdge]] = []
    for idx, edge in enumerate(candidate_edges):
        score = compute_edge_entropy_score(edge, existing_nodes, seen_targets)
        scored_edges.append((score, -idx, edge))
    scored_edges.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ranked = [item[2] for item in scored_edges]
    if len(ranked) > max_allowed:
        log_event(
            "cognitive",
            "WARNING",
            "[WritePath] [GRAPH:ENTROPY_EXPLOSION] Truncated %d candidate edges to %d for key='%s'",
            len(ranked),
            max_allowed,
            key,
        )
        return ranked[:max_allowed]
    return ranked

def _collect_incident_triples_for_node(nx_g: Any, target: str) -> list[tuple[str, str, str]]:
    incident_triples: list[tuple[str, str, str]] = []
    try:
        for u, v, k, d in list(nx_g.out_edges(target, keys=True, data=True)):
            pred = str((d or {}).get("predicate") or k or "relates_to")
            incident_triples.append((str(u), pred, str(v)))
    except TypeError:
        for u, v, d in list(nx_g.out_edges(target, data=True)):
            pred = str((d or {}).get("predicate") or "relates_to")
            incident_triples.append((str(u), pred, str(v)))
    if hasattr(nx_g, "in_edges"):
        try:
            for u, v, k, d in list(nx_g.in_edges(target, keys=True, data=True)):
                pred = str((d or {}).get("predicate") or k or "relates_to")
                incident_triples.append((str(u), pred, str(v)))
        except TypeError:
            for u, v, d in list(nx_g.in_edges(target, data=True)):
                pred = str((d or {}).get("predicate") or "relates_to")
                incident_triples.append((str(u), pred, str(v)))
    return incident_triples

def _remove_node_and_passage(nx_g: Any, target: str) -> None:
    if nx_g is not None and hasattr(nx_g, "remove_node"):
        try:
            for p_cand in (target, f"passage:{target}"):
                if nx_g.has_node(p_cand) and (
                    nx_g.nodes[p_cand].get("type") == "passage" or nx_g.degree(p_cand) == 0
                ):
                    nx_g.remove_node(p_cand)
            if nx_g.has_node(target) and nx_g.degree(target) == 0:
                nx_g.remove_node(target)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive", "DEBUG", "[WritePath:DELETE] Node removal note for %s: %s", target, exc)

def delete_subject_graph_edges(
    graph_store: Any,
    key_str: str,
    extra_subjects: list[str] | None = None,
) -> int:
    """Computes edge semantic entropy score based on predicate specificity and entity structural novelty."""
    if graph_store is None:
        return 0
    targets: list[str] = []
    seen_t: set[str] = set()
    for cand in [key_str, *(extra_subjects or [])]:
        c_str = str(cand or "").strip()
        if c_str and c_str not in seen_t:
            seen_t.add(c_str)
            targets.append(c_str)
    nx_g = getattr(graph_store, "nx_graph", None)
    if nx_g is not None and hasattr(nx_g, "nodes"):
        low_targets = {t.lower() for t in targets}
        for n in list(nx_g.nodes()):
            n_str = str(n)
            if n_str.lower() in low_targets and n_str not in seen_t:
                seen_t.add(n_str)
                targets.append(n_str)
    removed = 0
    for target in targets:
        if callable(getattr(graph_store, "remove_subject_edges_sync", None)):
            removed += int(graph_store.remove_subject_edges_sync(target) or 0)
        if nx_g is not None and hasattr(nx_g, "has_node") and nx_g.has_node(target):
            incident_triples = _collect_incident_triples_for_node(nx_g, target)
            for sub_e, pred_e, obj_e in incident_triples:
                if callable(getattr(graph_store, "remove_edge_sync", None)):
                    if graph_store.remove_edge_sync(sub_e, pred_e, obj_e):
                        removed += 1
                elif callable(getattr(graph_store, "remove_edge", None)):
                    res = graph_store.remove_edge(sub_e, pred_e, obj_e)
                    if inspect.isawaitable(res):
                        safe_run_coro(res)
                    removed += 1
            _remove_node_and_passage(nx_g, target)
    return removed

def _check_delete_permission(key_str: str, reason: str, allow_force: bool) -> tuple[bool, str, str | None]:
    is_prot, prot_pfx = is_delete_protected(key_str)
    if not is_prot and key_str.startswith(("sop:", "axiom:", "hermes:", "concept:", "module:")):
        is_prot = True
        prot_pfx = key_str.split(":", 1)[0] + ":"
    if (
        is_prot
        and not allow_force
        and not key_str.startswith("fact:")
        and reason not in ("saga_rollback", "certification_annihilation")
    ):
        return False, reason, f"Key '{key_str}' is protected (prefix '{prot_pfx}'). Use force=True / admin_override=True."
    if is_prot and allow_force and reason in ("explicit_delete", "rpc_delete"):
        reason = "admin_force_delete"
    return True, reason, None

def _execute_kv_delete(write_path: Any, key_str: str, norm_key: str, reason: str) -> bool:
    if write_path.kv_store is None:
        return False
    # Boundary probe: stub KV stores may only expose the legacy name; single-level only.
    del_fn = getattr(write_path.kv_store, "delete_sync", None) or getattr(write_path.kv_store, "delete_state_sync", None)
    if callable(del_fn):
        try:
            deleted_kv = bool(del_fn(key_str, reason=reason))
        except TypeError:
            deleted_kv = bool(del_fn(key_str))
        if not deleted_kv and norm_key != key_str:
            try:
                deleted_kv = bool(del_fn(norm_key, reason=reason))
            except TypeError:
                deleted_kv = bool(del_fn(norm_key))
        return deleted_kv
    if hasattr(write_path.kv_store, "delete_state") and callable(write_path.kv_store.delete_state):
        deleted_kv = bool(safe_run_coro(write_path.kv_store.delete_state(key_str)))
        if not deleted_kv and norm_key != key_str:
            deleted_kv = bool(safe_run_coro(write_path.kv_store.delete_state(norm_key)))
        return deleted_kv
    raise InvariantViolation(module="cognitive.write_path", name="kv_delete_protocol_missing", observed=0, expected=1, hint="KV store fail-closed")


def _execute_vector_delete(write_path: Any, key_str: str, norm_key: str, value_text: str | None) -> int:
    if write_path.vector_store is None:
        return 0
    vector_deleted = 0
    cand_vkeys = list(dict.fromkeys([key_str, f"kv:{key_str}", norm_key, f"kv:{norm_key}"]))
    # Boundary probe: stub vector stores may only expose the legacy name; single-level only.
    del_fn = getattr(write_path.vector_store, "delete_by_upsert_key_sync", None) or getattr(write_path.vector_store, "delete_sync", None)
    if callable(del_fn):
        for vk in cand_vkeys:
            vector_deleted += int(del_fn(vk) or 0)
    if vector_deleted == 0 and value_text and hasattr(write_path.vector_store, "delete_by_text_sync"):
        vector_deleted = int(write_path.vector_store.delete_by_text_sync(value_text) or 0)
    return vector_deleted


def _execute_hot_buffer_delete(write_path: Any, key_str: str, norm_key: str) -> None:
    if write_path.hot_buffer is None:
        return
    for k_target in list(dict.fromkeys([key_str, norm_key])):
        if hasattr(write_path.hot_buffer, "purge"):
            write_path.hot_buffer.purge(k_target)
        elif hasattr(write_path.hot_buffer, "evict"):
            write_path.hot_buffer.evict(k_target)
        if hasattr(write_path.hot_buffer, "mark_superseded"):
            write_path.hot_buffer.mark_superseded(k_target)


def _capture_delete_backups(
    write_path: Any,
    key_str: str,
    norm_key: str,
) -> tuple[bool, str | None, list[str], dict[str, dict[str, Any]], list[tuple[str, Any]], list[Any], set[str]]:
    found = False
    value_text = None
    extra_subjects: list[str] = [norm_key] if norm_key != key_str else []
    kv_backup: dict[str, dict[str, Any]] = {}
    if write_path.kv_store is not None:
        # Boundary probe: stub KV stores may only expose the legacy name; single-level only.
        get_fn = getattr(write_path.kv_store, "get_sync", None) or getattr(write_path.kv_store, "get", None)
        if callable(get_fn):
            for cand_k in list(dict.fromkeys([key_str, norm_key])):
                row = get_fn(cand_k)
                if row is not None:
                    found = True
                    if hasattr(row, "get"):
                        kv_backup[str(row.get("key") or cand_k)] = dict(row)
                        val = row.get("value")
                        r_key = str(row.get("key") or "")
                        if r_key and r_key not in extra_subjects:
                            extra_subjects.append(r_key)
                        r_meta = row.get("metadata") or {}
                        if r_meta.get("subject"):
                            extra_subjects.append(str(r_meta["subject"]))
                    else:
                        val = row
                    if value_text is None:
                        value_text = val if isinstance(val, str) else native_json.dumps_str(val, ensure_ascii=False, default=str)
    vec_backup: list[tuple[str, Any]] = []
    if write_path.vector_store is not None and callable(getattr(write_path.vector_store, "get_vector_sync", None)):
        for vk in list(dict.fromkeys([key_str, f"kv:{key_str}", norm_key, f"kv:{norm_key}"])):
            vec_arr = write_path.vector_store.get_vector_sync(vk)
            if vec_arr is not None:
                vec_backup.append((vk, vec_arr))
    hot_backup: list[Any] = []
    superseded_before: set[str] = set()
    if write_path.hot_buffer is not None:
        if hasattr(write_path.hot_buffer, "get") and write_path.hot_buffer.get(key_str) is not None:
            found = True
        if hasattr(write_path.hot_buffer, "_buffer"):
            targets_low = {key_str.lower(), norm_key.lower()}
            for ent in write_path.hot_buffer._buffer:
                if str(ent.key).lower() in targets_low:
                    hot_backup.append(ent.model_copy() if hasattr(ent, "model_copy") else ent)
        if hasattr(write_path.hot_buffer, "superseded_history"):
            superseded_before = set(write_path.hot_buffer.superseded_history)
    return found, value_text, extra_subjects, kv_backup, vec_backup, hot_backup, superseded_before


def _compensate_delete_failure(
    write_path: Any,
    key_str: str,
    kv_backup: dict[str, dict[str, Any]],
    vec_backup: list[tuple[str, Any]],
    hot_backup: list[Any],
    superseded_before: set[str],
    kv_savepoint_active: bool,
) -> None:
    kv_store = getattr(write_path, "kv_store", None)
    if _is_savepoint_active(kv_store, {"kv_savepoint_active": kv_savepoint_active}) and hasattr(kv_store, "rollback_savepoint"):
        try:
            kv_store.rollback_savepoint("saga_del")
        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as rb_exc:
            log_event("cognitive", "ERROR", "[WritePath:DELETE] Rollback savepoint 'saga_del' failed for %s: %s", key_str, rb_exc)
    elif kv_backup and kv_store is not None and hasattr(kv_store, "set_sync"):
        for bk_key, bk_row in kv_backup.items():
            try:
                kv_store.set_sync(
                    bk_key,
                    bk_row.get("value"),
                    confidence=float(bk_row.get("confidence", 1.0)),
                    metadata=dict(bk_row.get("metadata") or {}),
                    reason="delete_saga_rollback",
                )
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as kv_rb_exc:
                log_event("cognitive", "ERROR", "[WritePath:DELETE] KV restore failed for %s: %s", bk_key, kv_rb_exc)
    if vec_backup and getattr(write_path, "vector_store", None) is not None:
        base_row: dict[str, Any] = kv_backup.get(key_str) or (next(iter(kv_backup.values())) if kv_backup else {})
        raw_val = base_row.get("value", "")
        raw_txt = raw_val if isinstance(raw_val, str) else native_json.dumps_str(raw_val, ensure_ascii=False, default=str)
        base_conf = float(base_row.get("confidence", 1.0)) if base_row else 1.0
        base_meta = dict(base_row.get("metadata") or {})
        for vk, vec_arr in vec_backup:
            try:
                rec = MemoryRecord(
                    subject=key_str,
                    predicate="state_is",
                    object=str(raw_val),
                    confidence=base_conf,
                    timestamp=time.time(),
                    is_state_variable=True,
                    metadata=base_meta,
                    vector=[float(x) for x in vec_arr],
                )
                _dispatch_vector_store_insert(write_path.vector_store, rec, raw_txt, vk)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as vec_rb_exc:
                log_event("cognitive", "ERROR", "[WritePath:DELETE] Vector restore failed for %s: %s", vk, vec_rb_exc)
    if write_path.hot_buffer is not None:
        if hasattr(write_path.hot_buffer, "superseded_history"):
            write_path.hot_buffer.superseded_history.intersection_update(superseded_before)
        for ent in hot_backup:
            try:
                write_path.hot_buffer.append(ent)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as hb_rb_exc:
                log_event("cognitive", "WARNING", "[WritePath:DELETE] HotBuffer restore failed for %s: %s", key_str, hb_rb_exc)


def execute_epistemic_delete(
    write_path: Any,
    key: str,
    reason: str = "explicit_delete",
    force: bool = False,
    admin_override: bool = False,
) -> dict[str, str | bool | int]:
    """Synchronously deletes an epistemic record across KV, Vector, HotBuffer, and LadybugDB/rustworkx Graph (F6/R8, F-46)."""
    key_str = str(key)
    allow_force = bool(force or admin_override or reason == "admin_force_delete")
    allowed, eff_reason, reject_msg = _check_delete_permission(key_str, reason, allow_force)
    if not allowed:
        return {
            "status": "rejected", "key": key_str,
            "deleted": False, "found": False,
            "reason": "protected_key", "message": reject_msg or "",
        }
    reason = eff_reason
    norm_key = key_str
    if ":" in key_str:
        try:
            norm_key = normalize_eav_key(key_str)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as eav_exc:
            log_event("cognitive", "DEBUG", "[WritePath:DELETE] EAV normalize note for %s: %s", key_str, eav_exc)

    tx_lock = getattr(write_path, "_saga_tx_lock", None)
    lock_ctx = tx_lock if tx_lock is not None else nullcontext()
    with lock_ctx:
        found, value_text, extra_subjects, kv_backup, vec_backup, hot_backup, superseded_before = _capture_delete_backups(
            write_path, key_str, norm_key
        )
        kv_store = getattr(write_path, "kv_store", None)
        del_savepoint_active = False
        if kv_store is not None and hasattr(kv_store, "savepoint"):
            try:
                kv_store.savepoint("saga_del")
                del_savepoint_active = True
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as sp_exc:
                log_event("cognitive", "ERROR", "[WritePath:DELETE] Could not create KV savepoint 'saga_del' for %s: %s", key_str, sp_exc)
                raise InvariantViolation(
                    module="cognitive.write_path",
                    name="delete_savepoint_begin_failed",
                    observed=0,
                    expected=1,
                    hint=f"savepoint('saga_del') raised {type(sp_exc).__name__}: {sp_exc}",
                ) from sp_exc

        try:
            deleted_kv = _execute_kv_delete(write_path, key_str, norm_key, reason)
            if deleted_kv:
                found = True
            vector_deleted = 0
            if found or value_text is not None:
                vector_deleted = _execute_vector_delete(write_path, key_str, norm_key, value_text)
            graph_edges_deleted = delete_subject_graph_edges(
                write_path.graph_store,
                key_str,
                extra_subjects=extra_subjects,
            )
            if graph_edges_deleted > 0:
                found = True
            _execute_hot_buffer_delete(write_path, key_str, norm_key)
            if _is_savepoint_active(kv_store, {"kv_savepoint_active": del_savepoint_active}) and hasattr(kv_store, "release_savepoint"):
                try:
                    kv_store.release_savepoint("saga_del")
                except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as rel_exc:
                    del_savepoint_active = False
                    log_event("cognitive", "ERROR", "[WritePath:DELETE] release_savepoint('saga_del') failed for %s: %s", key_str, rel_exc)
                    raise InvariantViolation(
                        module="cognitive.write_path",
                        name="delete_savepoint_release_failed",
                        observed=0,
                        expected=1,
                        hint=f"release_savepoint('saga_del') raised {type(rel_exc).__name__}: {rel_exc}",
                    ) from rel_exc
                del_savepoint_active = False
        except (sqlite3.Error, InvariantViolation, RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as del_exc:
            log_event("cognitive", "ERROR", "[WritePath:DELETE] Aborting delete saga for %s: %s", key_str, del_exc)
            _compensate_delete_failure(
                write_path, key_str, kv_backup, vec_backup, hot_backup, superseded_before, del_savepoint_active
            )
            del_savepoint_active = False
            raise
        finally:
            if _is_savepoint_active(kv_store, {"kv_savepoint_active": del_savepoint_active}) and hasattr(kv_store, "rollback_savepoint"):
                try:
                    kv_store.rollback_savepoint("saga_del")
                except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as rb_exc:
                    log_event("cognitive", "ERROR", "[WritePath:DELETE] Finally rollback_savepoint('saga_del') failed for %s: %s", key_str, rb_exc)
                finally:
                    del_savepoint_active = False

    log_event(
        "cognitive", "DEBUG",
        "[WritePath:DELETE] key='%s' -> deleted=%s vector_points=%d graph_edges=%d reason='%s'",
        key_str, deleted_kv, vector_deleted, graph_edges_deleted, reason,
    )
    return {
        "status": "ok", "key": key_str,
        "deleted": deleted_kv, "found": found,
        "reason": reason, "vector_points_deleted": vector_deleted,
        "graph_edges_deleted": graph_edges_deleted,
    }


def execute_saga_persistence(
    write_path: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: _TxDict,
    source_type: str,
    reason: str,
    session_id: str | None,
    arb_res: ArbitrationResult,
    existing_items: Mapping[str, _TxVal],
) -> _TxDict:
    """Stage 3: Prepares checkpoints, populates epistemic envelope, wires belief revision, and persists to KV and HotBuffer."""
    existing_target_record = existing_items.get(key)
    backup_existing_kv = (
        existing_target_record.copy() if hasattr(existing_target_record, "copy") else existing_target_record
    )

    backup_hot_target = None
    backup_hot_superseded = None
    if hasattr(write_path.hot_buffer, "_buffer"):
        for ent in write_path.hot_buffer._buffer:
            if ent.key == key:
                backup_hot_target = ent.model_copy() if hasattr(ent, "model_copy") else ent
            elif arb_res.is_belief_revision and ent.key == (arb_res.superseded_key or metadata.get("supersedes") or key):
                backup_hot_superseded = ent.model_copy() if hasattr(ent, "model_copy") else ent

    ttt_cp = (
        write_path.ttt_layer.capture_checkpoint()
        if write_path.ttt_layer is not None and hasattr(write_path.ttt_layer, "capture_checkpoint")
        else None
    )
    jepa_cp = (
        write_path.jepa_buffer.capture_checkpoint()
        if write_path.jepa_buffer is not None and hasattr(write_path.jepa_buffer, "capture_checkpoint")
        else None
    )

    # V344 (R2-4 / F-18): intencja PENDING powstaje PRZED savepointem, więc ROLLBACK
    # savepointu nie może skasować wiersza PENDING przed oznaczeniem go jako FAILED.
    tx_id = f"saga-{uuid.uuid4().hex}"
    intent_created = False
    if write_path.kv_store is not None and hasattr(write_path.kv_store, "create_pending_intent_sync"):
        try:
            intent_created = bool(write_path.kv_store.create_pending_intent_sync(
                tx_id=tx_id, key=key, predicate=str(metadata.get("predicate") or "state_is"), value=value,
            ))
        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as intent_exc:
            log_event("cognitive", "WARNING", "[WritePath] F-18 PENDING intent failed for %s: %s", key, intent_exc)

    # V344 (R2-4/T1): wektory (docelowy i unieważniany) zapisane PRZED nadpisaniem/usunięciem,
    # aby kompensacja SAGA mogła je odtworzyć po abortcie.
    backup_vec_target = _backup_saga_vector(write_path, key)
    supersede_key_for_backup = (
        (arb_res.superseded_key or metadata.get("supersedes") or key) if arb_res.is_belief_revision else None
    )
    backup_vec_old = _backup_saga_vector(write_path, supersede_key_for_backup) if supersede_key_for_backup else None

    persisted = False
    kv_savepoint_active = False
    entry_hash = None
    backup_old_item = None
    old_key_for_restore = None
    fact_superseded = False
    if write_path.kv_store is not None and hasattr(write_path.kv_store, "set_sync"):
        if hasattr(write_path.kv_store, "savepoint"):
            try:
                write_path.kv_store.savepoint("saga_tx")
                kv_savepoint_active = True
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as sp_exc:
                log_event("cognitive", "ERROR", "[WritePath] Could not create KV savepoint 'saga_tx' for %s: %s", key, sp_exc)
                if intent_created:
                    _fail_saga_intent(write_path, {"tx_id": tx_id}, sp_exc)
                raise InvariantViolation(
                    module="cognitive.write_path",
                    name="saga_savepoint_begin_failed",
                    observed=0,
                    expected=1,
                    hint=f"savepoint('saga_tx') raised {type(sp_exc).__name__}: {sp_exc}",
                ) from sp_exc
        try:
            # V344 (R2-4/T1): JEDEN savepoint ACID obejmuje mutację old_key, kaskadę JTMS
            # (kv.set_sync na zależnych) i zapis nowego klucza — abort cofa całość.
            if arb_res.is_belief_revision:
                backup_old_item, old_key_for_restore = write_path._wire_belief_revision_supersede(
                    key=key, confidence=confidence, metadata=metadata, session_id=session_id,
                    arb_res=arb_res, existing_items=existing_items,
                )

            existing_record = existing_items.get(key)
            prior_record = existing_record if existing_record is not None else (backup_old_item if arb_res.is_belief_revision else None)
            fact_superseded = bool(
                prior_record is not None and (arb_res.is_belief_revision or str(prior_record.get("value", "")) != str(value))
            )
            if fact_superseded:
                prior_val = prior_record.get("value", "")
                prior_meta = dict(prior_record.get("metadata") or {})
                prior_rev = int(prior_meta.get("revision_count", prior_record.get("revision_count", 0)) or 0)
                revision_count = prior_rev + 1
                # Provenance without resurrection: a digest keeps the revision auditable, while the
                # superseded text itself must not travel with the active record (recall surfaces it).
                metadata["prior_value_digest"] = hashlib.sha256(str(prior_val).encode("utf-8")).hexdigest()[:32]
                metadata["revision_count"] = revision_count

                if existing_record is not None and str(existing_record.get("value", "")) != str(value) and write_path.graph_store is not None and hasattr(write_path.graph_store, "add_relation"):
                    try:
                        eff_sess = str(metadata.get("session_id") or session_id) if (metadata.get("session_id") or session_id) else None
                        p_repr, v_repr = str(prior_val).strip(), str(value).strip()
                        if len(p_repr) <= 64 and is_valid_graph_entity(p_repr) and len(v_repr) <= 64 and is_valid_graph_entity(v_repr):
                            write_path.graph_store.add_relation(p_repr, "TRANSITIONED_TO", v_repr, confidence=confidence, session_id=eff_sess)
                    except (RuntimeError, OSError, ValueError, KeyError) as ge:
                        log_event("cognitive", "DEBUG", "[WritePath] Error wiring version transition in graph: %s", ge)
            elif arb_res.is_belief_revision:
                metadata["revision_count"] = max(1, int(metadata.get("revision_count", 0) or 0))

            if reason in _BOOT_INGEST_REASONS:
                metadata["is_boot_ingest"] = True

            write_path._populate_epistemic_envelope(
                key=key, confidence=confidence, metadata=metadata, source_type=source_type, session_id=session_id,
            )

            entry_hash = write_path.kv_store.set_sync(key, value, confidence=confidence, metadata=metadata, reason=reason)
            persisted = True

            if reason not in ("mnemosyne_ingest", "memory_md_ingest", "user_md_ingest"):
                write_path.hot_buffer.update(
                    key=key, value=value, confidence=confidence, metadata=metadata,
                    source_type=metadata.get("source_type", "user_explicit"),
                )
        except BaseException as kv_exc:
            # V344 (R2-4/T1): KAŻDY wyjątek po savepoint (także wewnątrz wire_belief_revision_supersede)
            # cofa jedną granicę ACID, przywraca wektory/HotBuffer/TTT/JEPA i oznacza intencję FAILED.
            if _is_savepoint_active(write_path.kv_store, {"kv_savepoint_active": kv_savepoint_active}) and hasattr(write_path.kv_store, "rollback_savepoint"):
                try:
                    write_path.kv_store.rollback_savepoint("saga_tx")
                except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as rb_exc:
                    log_event("cognitive", "ERROR", "[WritePath] Rollback savepoint on KV stage failure failed for %s: %s", key, rb_exc)
                kv_savepoint_active = False
            log_event(
                "cognitive", "ERROR",
                "[WritePath] SAGA abort after savepoint 'saga_tx' for %s (%s): %s",
                key, type(kv_exc).__name__, kv_exc,
            )
            _restore_saga_hot_entry(write_path, key, backup_hot_target)
            _restore_saga_hot_entry(write_path, old_key_for_restore or supersede_key_for_backup, backup_hot_superseded)
            if ttt_cp is not None and hasattr(write_path.ttt_layer, "restore_checkpoint"):
                write_path.ttt_layer.restore_checkpoint(ttt_cp)
            if jepa_cp is not None and hasattr(write_path.jepa_buffer, "restore_checkpoint"):
                write_path.jepa_buffer.restore_checkpoint(jepa_cp)
            if backup_existing_kv:
                target_val = backup_existing_kv.get("value")
                target_conf = float(backup_existing_kv.get("confidence", 1.0) or 1.0)
                target_meta = dict(backup_existing_kv.get("metadata") or {})
            else:
                target_val, target_conf, target_meta = None, 1.0, {}
            _restore_saga_vector(
                write_path, backup_vec_target, str(key), target_val, target_conf, target_meta,
            )
            if old_key_for_restore and backup_old_item:
                _restore_saga_vector(
                    write_path, backup_vec_old, str(old_key_for_restore),
                    backup_old_item.get("value"),
                    float(backup_old_item.get("confidence", 1.0) or 1.0),
                    dict(backup_old_item.get("metadata") or {}),
                )
            if intent_created and isinstance(kv_exc, Exception):
                _fail_saga_intent(write_path, {"tx_id": tx_id}, kv_exc)
            raise
    elif reason not in ("mnemosyne_ingest", "memory_md_ingest", "user_md_ingest"):
        write_path.hot_buffer.update(
            key=key,
            value=value,
            confidence=confidence,
            metadata=metadata,
            source_type=metadata.get("source_type", "user_explicit"),
        )

    return {
        "persisted": persisted,
        "kv_savepoint_active": kv_savepoint_active,
        "entry_hash": entry_hash,
        "tx_id": tx_id,
        "key": key,
        "intent_created": intent_created,
        "commit_verified": False,
        "vector_indexed_verified": False,
        "audit_entry_verified": False,
        "backup_existing_kv": backup_existing_kv,
        "backup_old_item": backup_old_item,
        "old_key_for_restore": old_key_for_restore,
        "backup_hot_target": backup_hot_target,
        "backup_hot_superseded": backup_hot_superseded,
        "backup_vec_target": backup_vec_target,
        "backup_vec_old": backup_vec_old,
        "fact_superseded": fact_superseded,
        "ttt_cp": ttt_cp,
        "jepa_cp": jepa_cp,
    }

def _cpof_cycle_count(causal_engine: Any) -> int:
    """V327-CLOSEOUT §5: bieżący cykl CPoF (NIE kumulacja).

    Źródłem liczby krawędzi cyklu z TRWAŁEGO cyklu jest licznik cyklu silnika
    przyczynowości (_last_cpof_cycle_count, nadpisywany per cykl detekcji).
    Gdy silnik go nie wystawia, jedynym dostępnym odczytem pozostaje
    _last_cpof_count — nadpisywany przez detect_cpof_sync() przy każdym
    wywołaniu, więc również opisuje bieżący cykl, a nie skumulowaną historię.
    Wartość skumulowaną emituje osobne pole cpof_total_cumulative.
    """
    cycle = getattr(causal_engine, "_last_cpof_cycle_count", None)
    if cycle is None:
        cycle = getattr(causal_engine, "_last_cpof_count", 0)
    return int(cycle or 0)


def _cpof_cumulative_count(causal_engine: Any, fallback: int) -> int:
    """Skumulowany licznik CPoF silnika (tylko do pola cpof_total_cumulative)."""
    total = int(getattr(causal_engine, "_last_cpof_count", 0) or 0)
    return max(total, int(fallback or 0))


def _compute_cpof_metrics(
    write_path: Any,
    edges_added: int,
    metadata: dict[str, Any],
    key: str,
    graph_ctx: dict[str, Any],
) -> tuple[int, float]:
    if write_path.causal_engine is None or edges_added <= 0:
        return 0, 0.0
    try:
        primary = str(metadata.get("subject") or key)
        mark_fn = getattr(write_path.causal_engine, "mark_cpof_dirty", None)
        if callable(mark_fn):
            mark_fn(primary)
            return _cpof_cycle_count(write_path.causal_engine), float(getattr(write_path.causal_engine, "_last_cpof_max_severity", 0.0) or 0.0)
        if not hasattr(write_path.causal_engine, "detect_cpof_sync"):
            return _cpof_cycle_count(write_path.causal_engine), float(getattr(write_path.causal_engine, "_last_cpof_max_severity", 0.0) or 0.0)
        nx_g = getattr(getattr(write_path, "graph_store", None), "nx_graph", None)
        if nx_g is not None and (primary not in nx_g or nx_g.degree(primary) < 2):
            alt_has_deg2 = any(
                len(e) >= 1 and e[0] in nx_g and nx_g.degree(e[0]) >= 2
                for e in graph_ctx.get("inserted_edges", [])
            )
            if not alt_has_deg2:
                return 0, 0.0
        cpoints = write_path.causal_engine.detect_cpof_sync(primary)
        if not cpoints and primary not in (nx_g or {}):
            for edge in graph_ctx.get("inserted_edges", []):
                if len(edge) >= 1 and edge[0] != primary:
                    cpoints = write_path.causal_engine.detect_cpof_sync(edge[0])
                    break
        if isinstance(cpoints, list):
            return len(cpoints), float(max((cp.severity for cp in cpoints), default=0.0))
        return _cpof_cycle_count(write_path.causal_engine), float(getattr(write_path.causal_engine, "_last_cpof_max_severity", 0.0) or 0.0)
    except (RuntimeError, OSError, ValueError, KeyError) as cpof_exc:
        log_event("cognitive", "DEBUG", "[WritePath] CPoF sync calculation note: %s", cpof_exc)
        return 0, 0.0


def _resolve_audit_hash(persisted: bool, entry_hash: Any, write_path: Any, key: str) -> tuple[str | None, bool]:
    """V330-B (F-06): verified=WYŁĄCZNIE gdy fizyczny wpis audytu istnieje (rowcount==1).

    Poprzednia wersja zwracała verified=True z cache'u `_last_kv_entry_hash` bez
    odczytu bazy — fałszywe 'verified'. Cache jest teraz NIEUFUNDOWANYM źródłem.
    """
    if not persisted or not entry_hash:
        return None, False
    kv = getattr(write_path, "kv_store", None)
    if kv is None or not hasattr(kv, "audit_entry_count_sync"):
        return None, False
    try:
        count = int(kv.audit_entry_count_sync(str(entry_hash)))
    except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError, TypeError) as rb_exc:
        log_event("cognitive", "WARNING", "[WritePath] F-06 audit entry readback failed for %s: %s", key, rb_exc)
        return None, False
    if count == 1:
        return str(entry_hash), True
    log_event("cognitive", "WARNING", "[WritePath] F-06 audit entry '%s' not found in audit DB for key=%s (count=%d)", entry_hash, key, count)
    return None, False


def emit_cortex_and_metrics(
    write_path: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: _TxDict,
    source_type: str,
    session_id: str | None,
    saga_ctx: _TxDict,
    graph_ctx: Mapping[str, _TxVal],
    arb_res: ArbitrationResult,
    t0: float,
    tracker: Any | None = None,
) -> tuple[WriteReceipt, dict[str, _TxVal | ArbitrationResult]]:
    """Stage 5: Runs CPoF detection (only when edges_added > 0) and logs telemetry and cortex signals.

    Returns the canonical ``(WriteReceipt, wire envelope)`` pair: the receipt is the outcome of
    record, the envelope is its legacy mapping form plus the telemetry diagnostics.
    """
    persisted = graph_ctx["persisted"]
    # V330-B (F-05): 'persisted' w odpowiedzi = prawdę po realnym COMMIT + readback SELECT.
    if "commit_verified" in saga_ctx:
        persisted = bool(persisted) and bool(saga_ctx.get("commit_verified"))
    edges_added = graph_ctx["edges_added"]
    vector_record = graph_ctx["vector_record"]
    entry_hash = saga_ctx["entry_hash"]

    span_ctx = tracker.span("cpof_rx") if tracker is not None and hasattr(tracker, "span") else nullcontext()
    with span_ctx:
        cpof_count, cpof_severity = _compute_cpof_metrics(write_path, edges_added, metadata, key, graph_ctx)

    spans_bar = tracker.format_bar() if tracker is not None and hasattr(tracker, "format_bar") else None
    spans_ms = tracker.spans_ms if tracker is not None and hasattr(tracker, "spans_ms") else None

    # V330-B (F-06): hash kotwicy audytu tylko z fizycznego odczytu wpisu (rowcount==1).
    _audit_hash, _audit_ok = _resolve_audit_hash(persisted, entry_hash, write_path, key)
    # V330-B (F-07): vector_indexed = realna obecność w indeksie, nie bool(wskaźników).
    _vector_indexed = bool(persisted and saga_ctx.get("vector_indexed_verified", False))
    if _vector_indexed:
        _vector_indexed = _verify_vector_indexed(write_path, key, vector_record)
    delta_superseded = 1 if (persisted and bool(saga_ctx.get("fact_superseded", False))) else 0
    if delta_superseded:
        write_path.facts_superseded = int(getattr(write_path, "facts_superseded", 0) or 0) + delta_superseded
    total_superseded = int(getattr(write_path, "facts_superseded", 0) or 0)
    _arb_meta = getattr(arb_res, "metadata", None) if arb_res is not None else None
    _smt_core = (_arb_meta or {}).get("smt_unsat_core") or []
    _smt_trig = bool(getattr(arb_res, "reason", None) == "smt_unsat_conflict" or _smt_core)
    _smt_status = (_arb_meta or {}).get("smt_status") or metadata.get("smt_status")
    _smt_details = (_arb_meta or {}).get("smt_details") or metadata.get("smt_details")

    resp: dict[str, Any] = {
        "status": "ok" if persisted else "error",
        "key": key,
        "persisted": persisted,
        "commit_verified": bool(saga_ctx.get("commit_verified", False)),
        "vector_indexed": _vector_indexed,
        "audit_entry_hash": _audit_hash,
        "audit_entry_verified": _audit_ok,
        "is_belief_revision": bool(arb_res.is_belief_revision),
        "facts_superseded": total_superseded,
        "facts_superseded_delta": delta_superseded,
        "facts_superseded_total": total_superseded,
        "revision_count": metadata.get("revision_count", 0),
        "arbitration": arb_res,
        "edges_added": edges_added,
        "cpof_count": int(cpof_count),
        "cpof_severity": float(cpof_severity),
        "cpof_total_cumulative": _cpof_cumulative_count(getattr(write_path, "causal_engine", None), cpof_count),
        "falsifier": metadata.get("falsifier"),
        "reach": metadata.get("reach"),
        "derivation_envelope": metadata.get("derivation_envelope"),
        "claim_source": metadata.get("claim_source"),
        "raw_confidence": metadata.get("raw_confidence"),
        "calibrated_confidence": metadata.get("calibrated_confidence", confidence),
        "provenance_status": metadata.get("provenance_status"),
    }
    if _smt_status is not None:
        resp["smt_status"] = _smt_status
    if _smt_details is not None:
        resp["smt_details"] = _smt_details
    if spans_bar is not None:
        resp["spans_bar"] = spans_bar
    if spans_ms is not None:
        resp["spans_ms"] = spans_ms
    jtms_keys = metadata.get("jtms_cascaded_keys") or saga_ctx.get("jtms_cascaded_keys") or []
    if jtms_keys:
        resp["jtms_cascaded_keys"] = jtms_keys
    if arb_res.is_belief_revision:
        resp["action"] = "belief_revision"
        resp["superseded_key"] = arb_res.superseded_key
    if arb_res.is_conflict and not arb_res.is_belief_revision:
        resp["warning"] = "epistemic_conflict"
        resp["conflict_details"] = arb_res.conflict_details
    _arb_action = getattr(arb_res, "action", None)
    if _arb_action is not None:
        resp["arbitration_status"] = str(_arb_action)
        resp["arbitration_reason"] = getattr(arb_res, "reason", None)
    if arb_res.is_belief_revision:
        action_name = "belief_revision"
    elif _arb_action == "corroborated":
        action_name = "corroborated"
    else:
        action_name = "revised" if metadata.get("revision_count", 0) > 0 else "persisted"
    # V-CALIB-TRUTH (Vector 1 / B3): sygnał zewnętrznej prawdy o wcześniej przywołanym
    # kontekście — dopiero PO realnym persyście (persisted ⇒ commit+readback) i raz na
    # zdarzenie (poza pętlą dopasowywania); best-effort, bez zmiany semantyki zapisu.
    if persisted and action_name == "corroborated":
        _emit_calib_truth("substrate.write_tx", "external_truth_pos", "ok", "src=corroboration", session_id)
    if delta_superseded and (arb_res.is_belief_revision or bool(metadata.get("falsified"))):
        _emit_calib_truth("substrate.write_tx", "external_truth_neg", "warning", "src=falsification", session_id)
    if "action" not in resp:
        resp["action"] = action_name if persisted else "rejected"
    st_src = source_type or metadata.get("source_type", "user_explicit")
    _gm_lat = float((spans_ms or {}).get("ladybug_graph", 0.0) or 0.0)
    extra_tel: dict[str, Any] = {
        "smt_unsat_triggered": _smt_trig,
        "smt_unsat_core_len": len(_smt_core),
        "graph_mutation_latency_ms": _gm_lat,
    }
    if _smt_status is not None:
        extra_tel["smt_status"] = _smt_status
    if _smt_details is not None:
        extra_tel["smt_details"] = _smt_details
    get_telemetry_sink().log_remember(
        key=key,
        confidence=confidence,
        subject=metadata.get("subject") or key,
        predicate=metadata.get("predicate") or "state_value",
        object_=metadata.get("object") or value,
        revision=metadata.get("revision_count", 0),
        edges_added=edges_added,
        vector_indexed=_vector_indexed,
        kv_persisted=persisted,
        action=action_name,
        source=st_src,
        audit_entry_hash=_audit_hash,
        audit_entry_verified=_audit_ok,
        spans=spans_bar,
        spans_ms=spans_ms,
        latency_ms=(time.monotonic() - t0) * 1000.0,
        extra_fields=extra_tel,
    )

    return WriteReceipt(
        status=str(resp["status"]),
        key=str(key),
        persisted=bool(persisted),
        action=str(resp["action"]),
        reason=str(getattr(arb_res, "reason", "") or ""),
        confidence=float(confidence),
        epistemic_status=record_epistemic_status({"metadata": metadata}),
        edges_added=int(edges_added),
        smt_status=None if _smt_status is None else str(_smt_status),
        smt_unsat_core=tuple(str(k) for k in _smt_core),
        warning=resp.get("warning"),
        revision=int(metadata.get("revision_count", 0) or 0),
        details=resp,
    )

def _is_plausible_graph_endpoint(endpoint: Any) -> bool:
    ep = str(endpoint or "").strip()
    if not ep or len(ep) > 64 or "\n" in ep or ep.startswith("ver:"):
        return False
    # V215 (W1): twardy limit nazwy wierzchołka Entity (<=3 słowa, <=48 znaków);
    # dłuższe frazy mogą żyć wyłącznie jako passage.
    if len(ep.split()) > 3 or len(ep) > 48:
        return False
    return is_valid_graph_entity(ep)


def _safe_causal_edge(source: Any, predicate: Any, target: Any, weight: float) -> CausalEdge | None:
    s = str(source or "").strip()
    o = str(target or "").strip()
    if not s or not o:
        return None
    return CausalEdge(source=s, predicate=str(predicate or "RELATES_TO"), target=o, weight=clamp_conf(weight))


def _extract_symbolic_chain_or_text(
    val: str,
    sub: Any,
    confidence: float,
) -> tuple[list[CausalEdge], Any | None, bool]:
    edges: list[CausalEdge] = []
    raw_parts = [p.strip() for p in re.split(r"->|→|=>", val) if p.strip()] if ("->" in val or "→" in val or "=>" in val) else []
    is_valid_chain = (
        len(raw_parts) >= 2
        and len(val.strip()) <= 160
        and all(2 <= len(p) <= 64 and len(p.split()) <= 6 and not re.fullmatch(r"[\d\W_]+", p) for p in raw_parts)
    )
    if is_valid_chain:
        if str(sub) != str(raw_parts[0]):
            ed = _safe_causal_edge(sub, "leads_to", raw_parts[0], float(confidence))
            if ed is not None:
                edges.append(ed)
        for i in range(len(raw_parts) - 1):
            ed = _safe_causal_edge(raw_parts[i], "leads_to", raw_parts[i + 1], float(confidence))
            if ed is not None:
                edges.append(ed)
        return edges, None, True
    if val.startswith("test:") or (len(val.strip()) < 64 and " " not in val.strip() and ":" in val):
        ed = _safe_causal_edge(sub, "relates_to", val.strip(), float(confidence))
        if ed is not None:
            edges.append(ed)
        return edges, None, True
    val_str = val.strip()
    if (val_str.startswith("{") and val_str.endswith("}")) or (
        len(val_str) < 64 and (" " not in val_str or val_str.replace(".", "").isdigit())
    ):
        return edges, None, True
    parsed_doc = None
    if len(val_str) >= 25 or any(sep in val_str for sep in (":", "->", "→", "=>", "(", ")")):
        try:
            parsed_doc = analyze_epistemic_text(val_str)
            for tr in parsed_doc.triples:
                ed = _safe_causal_edge(tr.subject, tr.predicate, tr.object, tr.confidence)
                if ed is not None:
                    edges.append(ed)
        except (RuntimeError, OSError, ValueError, KeyError) as ex:
            log_event("cognitive", "DEBUG", "[WritePath] analyze_epistemic_text error: %s", ex)
    return edges, parsed_doc, False


def _extract_raw_candidate_edges(
    sub: Any,
    pred: Any,
    obj: Any,
    val: Any,
    confidence: float,
) -> tuple[list[CausalEdge], Any | None, bool]:
    candidate_edges: list[CausalEdge] = []
    parsed_doc = None
    is_short_scalar = False

    if hasattr(val, "items"):
        for p_k, p_v in val.items():
            s_s, p_s, o_s = str(sub).strip(), str(p_k).strip(), str(p_v).strip()
            if _is_plausible_graph_endpoint(s_s) and _is_plausible_graph_endpoint(o_s):
                ed = _safe_causal_edge(s_s, p_s, o_s, float(confidence))
                if ed is not None:
                    candidate_edges.append(ed)
    elif pred and obj:
        s_s, p_s, o_s = str(sub).strip(), str(pred).strip(), str(obj).strip()
        if _is_plausible_graph_endpoint(s_s) and _is_plausible_graph_endpoint(o_s):
            ed = _safe_causal_edge(s_s, p_s, o_s, float(confidence))
            if ed is not None:
                candidate_edges.append(ed)
    elif pred and isinstance(val, str):
        v = val.strip()
        if v and " " not in v and len(v) <= 64 and not re.search(r"->|→|=>", v):
            is_short_scalar = True
            if _is_plausible_graph_endpoint(sub):
                ed = _safe_causal_edge(sub, pred, v, float(confidence))
                if ed is not None:
                    candidate_edges.append(ed)
    elif isinstance(val, str):
        candidate_edges, parsed_doc, is_short_scalar = _extract_symbolic_chain_or_text(val, sub, confidence)
    return candidate_edges, parsed_doc, is_short_scalar


def _index_dual_node_if_needed(
    graph_store: Any,
    key: str,
    val: Any,
    metadata: dict[str, Any],
    session_id: str | None,
    parsed_doc: Any | None,
    is_short_scalar: bool,
    sub: Any,
    edges_added: int,
    max_edges_per_write: int,
) -> int:
    if (
        edges_added >= max_edges_per_write
        or not isinstance(graph_store, DualNodeGraphStoreProtocol)
        or not callable(getattr(graph_store, "index_dual_node_passage", None))
    ):
        return edges_added
    skey = str(key).strip()
    txt = str(val).strip()
    if not skey or not txt:
        return edges_added

    raw_ing = metadata.get("ingest_at")  # metadata: dict[str, Any] (signature)

    if isinstance(raw_ing, datetime):
        ing_str = raw_ing.isoformat()
    elif raw_ing is not None and str(raw_ing).strip():
        ing_str = str(raw_ing).strip()
    else:
        ing_str = datetime.now(timezone.utc).isoformat()

    explicit_ents = metadata.get("entities")
    explicit_syns = metadata.get("synonyms")

    if isinstance(explicit_ents, (list, tuple)):
        ents_to_pass: list[str] | None = list(explicit_ents)
    elif parsed_doc is not None:
        ents_to_pass = list(parsed_doc.entities)
    elif is_short_scalar:
        scalar_ents: list[str] = []
        if sub and is_valid_graph_entity(str(sub)):
            scalar_ents.append(str(sub))
        if ":" in skey:
            for seg in skey.split(":")[1:]:
                if seg and is_valid_graph_entity(seg) and seg not in scalar_ents:
                    scalar_ents.append(seg)
        if is_valid_graph_entity(txt) and txt not in scalar_ents:
            scalar_ents.append(txt)
        ents_to_pass = scalar_ents
    else:
        try:
            p_doc = analyze_epistemic_text(txt)
            ents_to_pass = list(p_doc.entities)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("cognitive.write_transaction", "DEBUG", "analyze_epistemic_text skipped for %s: %s", skey, exc)
            ents_to_pass = None

    eff_sess = session_id or metadata.get("session_id")
    dual_edges = graph_store.index_dual_node_passage(
        source_key=skey,
        text=txt,
        ingest_at=ing_str,
        gist=str(metadata.get("gist") or ""),
        explicit_entities=ents_to_pass,
        explicit_synonyms=list(explicit_syns) if isinstance(explicit_syns, list) else None,
        session_id=str(eff_sess) if eff_sess else None,
    )
    return min(max_edges_per_write, edges_added + int(dual_edges or 0))


def auto_insert_graph_edges(
    write_path: Any,
    key: str,
    val: Any,
    metadata: _TxDict,
    confidence: float,
    inserted_edges: list[tuple[str, str, str]] | None = None,
    session_id: str | None = None,
    default_extractor: Any = None,
) -> int:
    """Parses and inserts multi-hop relations into runtime knowledge graph."""
    graph_store = getattr(write_path, "graph_store", None)
    if graph_store is None or not callable(getattr(graph_store, "add_relation", None)):
        return 0

    if metadata.get("is_epistemic_trace"):
        log_event("cognitive", "DEBUG", "[WritePath Relation Guard] Bypassed RELATION graph edge for epistemic trace: key='%s'", key)
        return 0

    k_low = str(key).lower()
    sub_raw = metadata.get("subject") or key
    sub_low = str(sub_raw).lower()
    if (
        k_low.startswith(("attention:", "probe:", "prediction_error:"))
        or sub_low.startswith(("attention:", "probe:", "prediction_error:"))
        or str(metadata.get("target_entity", "")).lower().startswith(("attention:", "probe:", "prediction_error:"))
    ):
        log_event("cognitive", "DEBUG", "[WritePath Relation Guard] Bypassed graph edge indexing for technical prefix: key='%s'", key)
        return 0

    pred = metadata.get("predicate") or metadata.get("relation")
    obj = metadata.get("object") or metadata.get("target")
    max_edges_per_write = 12

    candidate_edges, parsed_doc, is_short_scalar = _extract_raw_candidate_edges(sub_raw, pred, obj, val, confidence)
    candidate_edges = write_path._enforce_entropy_budget(candidate_edges, key=key, max_allowed=max_edges_per_write)
    valid_candidates = candidate_edges[:max_edges_per_write]

    edges_added = 0
    sess = session_id or metadata.get("session_id")
    if hasattr(write_path, "commit_relations_batch") and callable(write_path.commit_relations_batch):
        added_edges = write_path.commit_relations_batch(valid_candidates, session_id=(str(sess) if sess else None))
        edges_added += len(added_edges)
        if inserted_edges is not None:
            for item in added_edges:
                if isinstance(item, CausalEdge):
                    inserted_edges.append((item.source, item.predicate, item.target))
                else:
                    inserted_edges.append(item)

    edges_added = _index_dual_node_if_needed(
        graph_store, key, val, metadata, session_id, parsed_doc,
        is_short_scalar, sub_raw, edges_added, max_edges_per_write,
    )
    return min(max_edges_per_write, edges_added)


def commit_vector_embedding(
    write_path: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: _TxDict,
    vector_record: Any | None,
    saga_ctx: _TxDict,
    arb_res: ArbitrationResult,
    tracker: Any | None = None,
    pre_enc_vec: Any | None = None,
) -> tuple[bool, Any | None]:
    """Handles vector encoding and insertion with Saga rollback on vector store failure.

    V250 (F-121): pre_enc_vec == wektor zakodowany już POZA zamkiem (Amdahl);
    gdy jest poprawno-wymiarowy, inline encode jest pomijany.
    """
    persisted = bool(saga_ctx["persisted"])
    vector_store = getattr(write_path, "vector_store", None)
    kv_store = getattr(write_path, "kv_store", None)

    if persisted and vector_store is not None and not (str(key).startswith("atlas:") and "watermark" in str(key)) and metadata.get("type") != "sleep_watermark":
        if vector_record is not None:
            # V353-C1 (obronne): pre-budowany record z RPC mogl nie niesc jawnej sesji -
            # bez tego scalenia payload USearch traci session_id i wycieka cross-session.
            vr_meta = dict(vector_record.metadata or {})
            sess_decl = str(metadata.get("session_id") or "").strip()
            if sess_decl and not str(vr_meta.get("session_id") or "").strip():
                vr_meta["session_id"] = sess_decl
                vector_record.metadata = vr_meta  # msgspec.Struct nie-frozen (models.py:765)
        if vector_record is None:
            clean_key = str(key).replace(":", " ").replace("_", " ")
            raw_txt = f"{clean_key}: {value}" if isinstance(value, str) else native_json.dumps_str(value, ensure_ascii=False, default=str)
            vector_record = MemoryRecord(
                subject=str(key),
                predicate=metadata.get("predicate", "state_is"),
                object=str(value),
                confidence=float(confidence),
                timestamp=time.time(),
                is_state_variable=True,
                metadata=dict(metadata),
            )
            enc_ctx = tracker.span("onnx_enc") if tracker is not None and hasattr(tracker, "span") else nullcontext()
            dim = getattr(vector_store, "dimension", -1)
            if pre_enc_vec is not None and dim and len(pre_enc_vec) == dim:
                vector_record.vector = as_float32_vector(pre_enc_vec)
            elif hasattr(vector_store, "encoder") and hasattr(vector_store.encoder, "encode"):
                try:
                    with enc_ctx:
                        enc_vec = vector_store.encoder.encode(raw_txt)
                    if enc_vec is not None and len(enc_vec) == vector_store.dimension:
                        vector_record.vector = as_float32_vector(enc_vec)
                except (RuntimeError, OSError, ValueError, KeyError) as enc_err:
                    log_event("cognitive", "DEBUG", "vector pre-encoding failed for %s: %s", key, enc_err)
            elif hasattr(vector_store, "_encode_text") and hasattr(vector_store, "dimension"):
                try:
                    with enc_ctx:
                        enc_vec = vector_store._encode_text(raw_txt)
                    if enc_vec is not None and len(enc_vec) == vector_store.dimension:
                        vector_record.vector = as_float32_vector(enc_vec)
                except (RuntimeError, OSError, ValueError, KeyError) as enc_err:
                    log_event("cognitive", "DEBUG", "vector store _encode_text failed for %s: %s", key, enc_err)
        else:
            raw_txt = str(value) if isinstance(value, str) else native_json.dumps_str(value, ensure_ascii=False, default=str)
            dim = getattr(vector_store, "dimension", -1)
            # float32 ndarray contract: identity/length test, never ``not <ndarray>``
            # (bare truthiness on a multi-element ndarray raises ValueError).
            vr_vec = getattr(vector_record, "vector", None)
            if (vr_vec is None or len(vr_vec) == 0) and pre_enc_vec is not None and dim and len(pre_enc_vec) == dim:
                vector_record.vector = as_float32_vector(pre_enc_vec)

        try:
            upsert_key = normalize_upsert_key(str(key))
            _dispatch_vector_store_insert(vector_store, vector_record, raw_txt, upsert_key)
            saga_ctx["vector_written"] = True
            log_event("cognitive", "DEBUG", "[WritePath] Vector indexed for key='%s' (upsert_key='%s')", key, upsert_key)
        except (sqlite3.Error, InvariantViolation, RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as ve:
            log_event("cognitive", "ERROR", "[WritePath] Transactional abort: Vector store insert failed for key='%s': %s", key, ve)
            saga_ctx["persisted"] = False
            if not saga_ctx.get("compensated"):
                _rollback_saga_vector(write_path, key, saga_ctx, arb_res, kv_store)
                saga_ctx["compensated"] = True
            raise
    return persisted, vector_record


_BG_ROLLBACK_TASKS: set[asyncio.Task[Any]] = set()
_BG_ROLLBACK_TASKS_LOCK = threading.Lock()


def _on_bg_rollback_task_done(task: asyncio.Task[Any]) -> None:
    with _BG_ROLLBACK_TASKS_LOCK:
        _BG_ROLLBACK_TASKS.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        log_event("cognitive", "WARNING", "[WritePath] Background rollback task failed: %r", exc)


def _rollback_graph_edges(graph_store: Any, inserted_edges: list[tuple[str, str, str]], key: str) -> None:
    if graph_store is None:
        return
    for sub_e, pred_e, obj_e in inserted_edges:
        try:
            if callable(getattr(graph_store, "remove_edge_sync", None)):
                graph_store.remove_edge_sync(sub_e, pred_e, obj_e)
            elif callable(getattr(graph_store, "remove_edge", None)):
                res = graph_store.remove_edge(sub_e, pred_e, obj_e)
                if inspect.isawaitable(res):
                    try:
                        running_loop = asyncio.get_running_loop()
                    except RuntimeError as loop_exc:
                        log_event("cognitive.write_tx", "DEBUG", "_rollback_graph_edges: no running event loop (%s)", loop_exc)
                        running_loop = None
                    if running_loop is not None and running_loop.is_running():
                        rb_task = asyncio.ensure_future(res, loop=running_loop)
                        with _BG_ROLLBACK_TASKS_LOCK:
                            _BG_ROLLBACK_TASKS.add(rb_task)
                        rb_task.add_done_callback(_on_bg_rollback_task_done)
                    else:
                        safe_run_coro(res)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as re_exc:
            log_event("cognitive", "WARNING", "[WritePath] Rollback remove_edge failed for (%s, %s, %s): %s", sub_e, pred_e, obj_e, re_exc)
    if callable(getattr(graph_store, "rollback_dual_node_record", None)) and callable(getattr(graph_store, "has_passage", None)):
        try:
            res_hp = graph_store.has_passage(str(key))
            if inspect.isawaitable(res_hp):
                res_hp = False
            if res_hp:
                res_rb = graph_store.rollback_dual_node_record(str(key))
                if inspect.isawaitable(res_rb):
                    safe_run_coro(res_rb)
        except (RuntimeError, OSError, ValueError, KeyError) as rb_dn:
            log_event("cognitive", "WARNING", "[WritePath] Rollback dual-node passage failed for %s: %s", key, rb_dn)


def _rollback_saga_topology(
    write_path: Any,
    key: str,
    saga_ctx: dict[str, Any],
    arb_res: ArbitrationResult,
    graph_store: Any,
    vector_store: Any,
    kv_store: Any,
    inserted_edges: list[tuple[str, str, str]],
) -> None:
    tx_lock = getattr(write_path, "_saga_tx_lock", None)
    lock_ctx = tx_lock if tx_lock is not None else nullcontext()
    with lock_ctx:
        saga_ctx["persisted"] = False
        _rollback_graph_edges(graph_store, inserted_edges, key)

        if vector_store is not None:
            try:
                k_canon = normalize_upsert_key(str(key))
                # Boundary probe: stub vector stores may only expose the legacy name; single-level only.
                del_fn = getattr(vector_store, "delete_by_upsert_key_sync", None) or getattr(vector_store, "delete_sync", None)
                if callable(del_fn):
                    del_fn(k_canon)
                    del_fn(f"kv:{k_canon}")
            except (RuntimeError, OSError, ValueError, KeyError) as ve_exc:
                log_event("cognitive", "WARNING", "[WritePath] Rollback vector delete failed for %s: %s", key, ve_exc)

        _rollback_saga_vector(write_path, key, saga_ctx, arb_res, kv_store)
        if write_path.hot_buffer is not None and hasattr(write_path.hot_buffer, "purge"):
            write_path.hot_buffer.purge(str(key))
        saga_ctx["compensated"] = True


def _purge_stale_contains_on_revision(
    graph_store: Any, key: str, metadata: dict[str, Any], arb_res: ArbitrationResult, saga_ctx: dict[str, Any],
) -> None:
    if graph_store is None or not (
        getattr(arb_res, "is_belief_revision", False)
        or metadata.get("is_belief_revision")
        or saga_ctx.get("fact_superseded")
    ):
        return
    sup_key = getattr(arb_res, "superseded_key", None) or metadata.get("superseded_key") or metadata.get("supersedes")
    pids = {str(key).strip(), f"passage:{str(key).strip()}"}
    if sup_key:
        sk = str(sup_key).strip()
        pids.update((sk, f"passage:{sk}"))
    with (getattr(graph_store, "_graph_lock", None) or nullcontext()):
        nx_g = getattr(graph_store, "nx_graph", None)
        conn = getattr(graph_store, "conn", None)
        for pid in pids:
            if nx_g is not None and pid in nx_g:
                for u, v, ek, ed in list(nx_g.out_edges(pid, keys=True, data=True)):
                    if str((ed or {}).get("predicate") or ek or "").upper() == "CONTAINS":
                        nx_g.remove_edge(u, v, key=ek)
            if conn is not None:
                try:
                    conn.execute("MATCH (p:Passage {passage_id: $pid})-[r:CONTAINS]->() DELETE r", {"pid": pid})
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("cognitive", "DEBUG", "[WritePath] Stale CONTAINS purge skipped for %s: %s", pid, exc)
        inv_fn = getattr(graph_store, "invalidate_ladybug_counts_cache", None)
        if callable(inv_fn):
            inv_fn()


def commit_graph_topology(
    write_path: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: _TxDict,
    session_id: str | None,
    saga_ctx: Mapping[str, _TxVal],
    arb_res: ArbitrationResult,
    inserted_edges: list[tuple[str, str, str]] | None = None,
) -> tuple[int, list[tuple[str, str, str]]]:
    """Handles graph edge insertion and entropy guillotine with rollback on failure."""
    graph_store = getattr(write_path, "graph_store", None)
    vector_store = getattr(write_path, "vector_store", None)
    kv_store = getattr(write_path, "kv_store", None)
    if inserted_edges is None:
        inserted_edges = []

    try:
        _purge_stale_contains_on_revision(graph_store, key, metadata, arb_res, saga_ctx)
        edges_added = write_path._auto_insert_graph_edges(
            key, value, metadata, confidence, inserted_edges=inserted_edges, session_id=session_id,
        )
        if edges_added > 0:
            val_tok_count = len(str(value).split()) if isinstance(value, str) else 1
            unpromoted = max(0, val_tok_count - len(inserted_edges))
            get_telemetry_sink().log_graph_mutation(
                edges_added=edges_added,
                unpromoted_tokens=unpromoted,
                sample_relations=inserted_edges[:3],
            )
    except (sqlite3.Error, InvariantViolation, RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as ge:
        log_event("cognitive", "ERROR", "[WritePath] Transactional abort: Graph edge insertion failed for key='%s': %s", key, ge)
        _rollback_saga_topology(write_path, key, saga_ctx, arb_res, graph_store, vector_store, kv_store, inserted_edges)
        raise

    return edges_added, inserted_edges


@dataclass(slots=True)
class WriteTransactionContext:
    """Strongly-typed execution context for EpistemicWritePath multi-phase SAGA transactions."""

    key: Any
    value: Any = None
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    source_type: str | None = None
    reason: str = "write_path"
    session_id: str | None = None
    vector_record: Any | None = None
    replay_at: Any | None = None
    replay: bool = False
    is_procedural_write: bool = False
    task_success_boost: float | None = None
    # The canonical bus event this transaction executes (spec/bus.WriteCommand); every
    # active/inactive/downgrade decision reads ctx.command.status, never a string token.
    command: WriteCommand | None = None
    tracker: PhaseSpanTracker = field(default_factory=PhaseSpanTracker)
    t0: float = field(default_factory=time.monotonic)

    # Normalized fields from NLP stage
    norm_key: str = ""
    norm_value: Any = None
    norm_confidence: float = 1.0
    norm_metadata: dict[str, Any] = field(default_factory=dict)
    norm_source_type: str = ""

    # Conflict arbitration results
    arb_res: ArbitrationResult | None = None
    existing_items: dict[str, Any] | None = None

    # Parallel ONNX vector encoding
    pre_enc_vec: list[float] | None = None

    # SAGA persistence contexts
    saga_ctx: dict[str, Any] = field(default_factory=dict)
    graph_ctx: dict[str, Any] = field(default_factory=dict)
    persisted: bool = False


class EpistemicEnvelopeBuilder:
    """Cohesive domain component for EAV validation, normalization, and epistemic conflict arbitration."""

    def normalize_and_validate(self, write_path: Any, ctx: WriteTransactionContext) -> _TxDict | None:
        """Phase 1: Validates and normalizes incoming Subject-Predicate-Object EAV triple."""
        norm = write_path._validate_and_normalize_eav(
            key=ctx.key,
            value=ctx.value,
            confidence=ctx.confidence,
            metadata=ctx.metadata,
            source_type=ctx.source_type,
            replay_at=ctx.replay_at,
            replay=ctx.replay,
        )
        if norm.get("status") == "rejected" or norm.get("action") == "replay_no_op":
            return norm

        ctx.norm_key = str(norm["key"])
        ctx.norm_value = norm["value"]
        ctx.norm_confidence = float(norm["confidence"])
        ctx.norm_metadata = dict(norm["metadata"])
        if ctx.is_procedural_write or ctx.norm_key.startswith("sop:procedure:"):
            ctx.norm_metadata["is_procedural_write"] = True
        ctx.norm_source_type = str(norm["source_type"])
        return None

    def arbitrate(self, write_path: Any, ctx: WriteTransactionContext) -> _TxDict | None:
        """Phase 2: Scans existing items and arbitrates epistemic conflict against current beliefs."""
        arb_res, existing_items, early_reject = write_path._arbitrate_epistemic_conflict(
            key=ctx.norm_key,
            value=ctx.norm_value,
            confidence=ctx.norm_confidence,
            metadata=ctx.norm_metadata,
            source_type=ctx.norm_source_type,
            session_id=ctx.session_id,
        )
        if early_reject is not None:
            return early_reject

        ctx.arb_res = arb_res
        ctx.existing_items = existing_items
        # V330-B (F-03): kolizja wyłączności na INNEJ osi EAV → atomowe `blocked`:
        # zero zapisów, zero drugiego aktywnego rekordu, jawny status w odpowiedzi RPC.
        if getattr(arb_res, "action", None) == "blocked":
            log_event(
                "cognitive",
                "WARNING",
                "[WritePath] F-03 atomic block: exclusivity collision across EAV axes for '%s' vs '%s' (%s)",
                ctx.norm_key,
                getattr(arb_res, "conflicting_key", None),
                getattr(arb_res, "reason", None),
            )
            return {
                "status": "blocked",
                "key": ctx.norm_key,
                "persisted": False,
                "commit_verified": False,
                "vector_indexed": False,
                "audit_entry_hash": None,
                "audit_entry_verified": False,
                "is_belief_revision": False,
                "revision_count": 0,
                "arbitration": {
                    "action": "blocked",
                    "reason": getattr(arb_res, "reason", None),
                    "conflicting_key": getattr(arb_res, "conflicting_key", None),
                    "message": getattr(arb_res, "message", None),
                },
                "edges_added": 0,
                "cpof_count": 0,
                "cpof_severity": 0.0,
                "warning": getattr(arb_res, "warning", None) or "epistemic_blocked",
                "conflict_details": getattr(arb_res, "conflict_details", None),
                "stored": False,
            }
        return None


class DoyleJTMSCascade:
    """Cohesive domain component for Doyle Justification-based Truth Maintenance and invalidation propagation."""

    @staticmethod
    def _premise_matches(premise: str, key: str) -> bool:
        """Match exact raw keys or their canonical EAV representation; never substrings."""
        if premise == key:
            return True
        try:
            return normalize_eav_key(premise) == normalize_eav_key(key)
        except ValueError as exc:
            log_event("cognitive.write_transaction", "DEBUG", "Non-EAV SOP premise/key skipped during normalization: %s", exc)
            return False

    def invalidate_fact(
        self, key: str, notify_procedural_store: Any | None = None, reason: str = "jtms_supersede",
    ) -> list[str]:
        """V272 T2 (F-105): JTMS→SOP łącze domknięte.

        Unieważnienie faktu (klucz `key`) falsyfikuje SOPy, których
        precondition_predicates odwołują się do tego klucza — przez store
        (`falsify_procedure`, licznik Poppera). Append-only: zmienia wyłącznie
        status epistemiczny SOP-a w pamięci, ZERO usunięć rekordów KV.
        Zwraca listę sfalsyfikowanych procedure_id.
        """
        falsified: list[str] = []
        if notify_procedural_store is None:
            return falsified
        sops = getattr(notify_procedural_store, "baked_sops", None) or getattr(
            notify_procedural_store, "procedures", None
        ) or {}
        sop_items = list(sops.values()) if hasattr(sops, "values") else list(sops or [])
        for sop in sop_items:
            if resolve_epistemic_status(sop, default=EpistemicStatus.ACTIVE) is EpistemicStatus.FALSIFIED:
                continue
            preds = [str(p) for p in (getattr(sop, "precondition_predicates", []) or [])]
            key_s = str(key)
            if any(self._premise_matches(p, key_s) for p in preds):
                pid = getattr(sop, "procedure_id", "")
                if hasattr(notify_procedural_store, "falsify_procedure"):
                    notify_procedural_store.falsify_procedure(pid)
                else:
                    sop.popper_falsification_count = getattr(sop, "popper_falsification_count", 0) + 1
                    sop.epistemic_status = EpistemicStatus.FALSIFIED
                falsified.append(pid)
        if falsified:
            log_event(
                "server.controllers.sensing", "DEBUG",
                "JTMS->SOP: fact %s invalidated -> falsified %d SOP(s): %s",
                key, len(falsified), falsified,
            )
        return falsified
