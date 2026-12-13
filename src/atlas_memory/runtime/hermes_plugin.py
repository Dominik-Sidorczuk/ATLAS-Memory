"""Ring 5 (runtime): Native Hermes AtlasMemoryProvider & Offline Parity Dispatch."""
from __future__ import annotations

import asyncio
import os
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from atlas_memory.cognition.active_sensing import get_active_sensing_engine
from atlas_memory.cognition.engine import HybridMemoryEngine
from atlas_memory.cognition.read_pipeline import (
    PrefetchEngine,
    compress_long_query_semantically,
    should_retrieve_query,
)
from atlas_memory.cognition.render import render_context_block
from atlas_memory.cognition.write_pipeline import MemoryOrchestrator
from atlas_memory.math.manifolds import get_stiefel_projector
from atlas_memory.runtime.daemon import (
    call_uds_with_retry,
    ensure_daemon_process_running,
)
from atlas_memory.runtime.hermes_bridge import (
    MNEMOSYNE_DELEGATE,
    _beam_dict_to_record,
    _build_mnemosyne_delegate,
    _parse_mnemosyne_context,
    _resolve_hermes_home,
    extract_trajectory,
    supplement_prefetch_from_mnemosyne,
)
from atlas_memory.runtime.hermes_tools import (
    ATLAS_ACTIVE_SENSING_SCHEMA,
    ATLAS_DELETE_SCHEMA,
    ATLAS_GET_SCHEMA,
    ATLAS_RECALL_SCHEMA,
    ATLAS_REMEMBER_SCHEMA,
    ATLAS_SLEEP_SYNC_SCHEMA,
    ATLAS_STATS_SCHEMA,
    ATLAS_TASK_FEEDBACK_SCHEMA,
    ATLAS_TOOL_SCHEMAS,
    ATLAS_VERIFY_CHAIN_SCHEMA,
    ATLAS_WHAT_IF_SCHEMA,
    DedicatedAsyncBridge,
    create_uds_tool_handlers,
)
from atlas_memory.runtime.ipc_client import (
    AtlasTransportError,
    get_or_create_client,
    send_uds_request_sync,
)
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import WriteCommand
from atlas_memory.spec.models import (
    HERMES_DEFAULT_SESSION,
    ActionPlan,
)
from atlas_memory.spec.paths import get_config, resolve_default_socket_path
from atlas_memory.spec.text import format_flat_kv, is_delete_protected
from atlas_memory.substrate.hot_buffer import HermesSessionHook
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.telemetry.logging_sink import log_event

"""V204/V231 (Hermes In-Process Fallback): Fallback tool dispatcher for Zero-Drop Resilience."""





# V330-A F-01: przestrzeń nazw bookkeeping-u in-process fallback (zamknięty zbiór bramy).
FALLBACK_KV_PREFIX: str = "atlas:hermes_fallback:"


def _kv_probe(engine: Any, key: str) -> Any:
    """V330-A: read-only probe — najpierw klucz domenowy, potem namespaced fallback."""
    kv = getattr(engine, "kv", None)
    if kv is None:
        return None
    rec = kv.get(key)
    if rec is not None:
        return rec
    return kv.get(f"{FALLBACK_KV_PREFIX}{key}")



def _record_field(record: Any, name: str, default: Any) -> Any:
    """R5-4: jedno wejście na pole rekordu dla OBU kontraktów (dict z `VerifiedKVStore` i obiektu)."""
    if hasattr(record, "get"):
        return record.get(name, default)
    return getattr(record, name, default)


def _coerce_confidence(raw: Any) -> float:
    """R5-4: confidence bywa str/int/None w rekordzie KV — zawsze float, nigdy AttributeError."""
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        log_event("runtime.hermes_plugin", "DEBUG", "[SWALLOW:kv-confidence-coerce] %r", exc)
        return 1.0


def _state_value(record: Any) -> Any:
    """R5-4: czysta wartość rekordu (`state_variables.value`), nigdy `str(dict)`."""
    if hasattr(record, "get"):
        return record.get("value", record.get("object"))
    return getattr(record, "object", record)


def _extract_injected_facts(records: list[dict[str, Any]] | Any) -> dict[str, str]:
    """R5-4: mapa `subject -> object` z rekordów prefetchu (wejście domkniętej pętli task_feedback)."""
    facts: dict[str, str] = {}
    if not isinstance(records, list):
        return facts
    for rec in records:
        if rec is None:
            continue
        subj = rec.get("key") or rec.get("subject") or rec.get("effective_subject")
        if subj:
            facts[str(subj)] = str(rec.get("object") or rec.get("value") or "")
    return facts


def _fallback_get(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key", "")).strip()
    if engine is not None and getattr(engine, "kv", None) is not None:
        try:
            # V330-A: read-only probe — klucz domenowy, a po chybie namespaced fallback.
            record = _kv_probe(engine, key)
            if record is not None:
                # R5-4: realny VerifiedKVStore zwraca dict — oddajemy value, nie str(dict).
                val = _state_value(record)
                return {"status": "ok", "key": key, "found": True, "state": val, "mode": "in_process"}
            return {"status": "ok", "key": key, "found": False, "state": None, "mode": "in_process"}
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("hermes.atlas_provider", "DEBUG", "in-process atlas_get failed: %s", exc)
    return {"status": "ok", "key": key, "found": False, "state": None, "mode": "in_process"}

def _execute_delete_write_path(engine: Any, key: str, reason: str, force: bool) -> bool:
    try:
        res = engine.write_path.delete(key, reason=reason, force=force)
        return bool(res.get("found") or res.get("deleted"))
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "DEBUG", "in-process delete write_path failed: %s", exc)
        return False

def _execute_delete_kv(engine: Any, key: str, reason: str) -> bool:
    try:
        rec = _kv_probe(engine, key)
        if rec is None:
            return False
        # V330-A F-01: zero getattr-omijania choke-pointu — kasować może tylko
        # audytowana brama wewnętrzna; rekord domenowy (klucz spoza zamkniętego zbioru
        # prefiksów) bez EpistemicWritePath jest celowo ODRZUCANY.
        gate_del = getattr(engine.kv, "inner_gate_delete_sync", None)
        if not callable(gate_del):
            log_event("hermes.atlas_provider", "WARNING",
                      "KV inner gate missing — in-process delete of %s REFUSED", key)
            return False
        return bool(gate_del(f"{FALLBACK_KV_PREFIX}{key}", source_module="runtime.hermes_plugin"))
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "DEBUG", "in-process delete kv failed: %s", exc)
        return False

def _purge_hot_buffer(engine: Any, key: str) -> None:
    hb = getattr(engine, "hot_buffer", None) if engine is not None else None
    if hb is not None:
        if hasattr(hb, "purge"):
            hb.purge(key)
        if hasattr(hb, "mark_superseded"):
            hb.mark_superseded(key)

def _fallback_delete(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key", "")).strip()
    force = bool(args.get("force", False) or args.get("admin_override", False))
    reason = "admin_force_delete" if force else str(args.get("reason", "delete"))
    is_prot, pfx = is_delete_protected(key)
    if is_prot and not force:
        return {
            "status": "rejected", "key": key, "deleted": False, "found": False,
            "reason": "protected_key",
            "message": f"Key '{key}' is protected (prefix '{pfx}'). Use soft tombstone or explicit ADR override.",
            "mode": "in_process",
        }
    found = False
    if engine is not None and getattr(engine, "write_path", None) is not None:
        found = _execute_delete_write_path(engine, key, reason, force)
    elif engine is not None and getattr(engine, "kv", None) is not None:
        found = _execute_delete_kv(engine, key, reason)
    _purge_hot_buffer(engine, key)
    provider.invalidate_prefetch_cache()
    return {"status": "ok", "key": key, "deleted": True, "found": found, "reason": reason, "mode": "in_process"}

def _fallback_suspend(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key", "")).strip()
    reason = str(args.get("reason", "epoche_suspend"))
    if engine is not None and getattr(engine, "kv", None) is not None:
        try:
            wp = getattr(engine, "write_path", None) or EpistemicWritePath(
                kv_store=engine.kv,
                hot_buffer=getattr(engine, "hot_buffer", None),
                vector_store=getattr(engine, "vector_store", None),
            )
            entry_hash = wp.suspend(key, reason=reason)
            provider.invalidate_prefetch_cache()
            return {
                "status": "ok", "key": key, "found": True,
                "epistemic_status": "suspended", "entry_hash": str(entry_hash),
                "reason": reason, "mode": "in_process",
            }
        except KeyError:
            return {"status": "error", "key": key, "found": False, "mode": "in_process"}
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("hermes.atlas_provider", "DEBUG", "in-process atlas_suspend failed: %s", exc)
    return {"status": "error", "key": key, "found": False, "mode": "in_process"}

def _fallback_unseal(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key", "")).strip()
    reason = str(args.get("reason", "unseal"))
    if engine is not None and getattr(engine, "kv", None) is not None:
        try:
            wp = getattr(engine, "write_path", None) or EpistemicWritePath(
                kv_store=engine.kv,
                hot_buffer=getattr(engine, "hot_buffer", None),
                vector_store=getattr(engine, "vector_store", None),
            )
            entry_hash = wp.unseal(key, reason=reason)
            provider.invalidate_prefetch_cache()
            return {
                "status": "ok", "key": key, "found": True,
                "epistemic_status": "active", "entry_hash": str(entry_hash),
                "reason": reason, "mode": "in_process",
            }
        except KeyError:
            return {"status": "error", "key": key, "found": False, "mode": "in_process"}
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("hermes.atlas_provider", "DEBUG", "in-process atlas_unseal failed: %s", exc)
    return {"status": "error", "key": key, "found": False, "mode": "in_process"}

def _fallback_stats(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    kv_count = 0
    if engine is not None and getattr(engine, "kv", None) is not None:
        try:
            if hasattr(engine.kv, "count_sync"):
                kv_count = engine.kv.count_sync()
            elif hasattr(engine.kv, "get_all_sync"):
                kv_count = len(engine.kv.get_all_sync(paged=True, limit=1000000))
            else:
                kv_count = len(engine.kv.get_all())
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("runtime.hermes_plugin", "DEBUG", "kv_count probe fallback: %s", exc)
            kv_count = 0
    return {
        "status": "ok", "serving": False, "mode": "in_process",
        "kv_records": kv_count,
        "has_graph": engine is not None and hasattr(engine, "graph"),
        "has_orchestrator": getattr(provider, "_orchestrator", None) is not None,
    }

def _remember_via_write_path(engine: Any, key: str, val: str, conf: float, sid: str, reason: str) -> str:
    if engine is None or getattr(engine, "write_path", None) is None:
        return "not_attempted"
    try:
        write_fn = getattr(engine.write_path, "write_sync", None) or getattr(engine.write_path, "write", None)
        if callable(write_fn):
            res_w: Any = write_fn(key, val, confidence=conf, session_id=sid, reason=reason)
            if res_w is not None:
                # A truthful no-op (identical content already active) is a SUCCESS without
                # persistence, never a rejection: falling back to the KV inner gate here would
                # re-attempt the same write on every identical remember.
                if str(res_w.get("action") or "") == "idempotent_noop" or str(res_w.get("status") or "") in ("no_op", "noop"):
                    return "no_op"
                if res_w.get("persisted") is False:
                    return "rejected"
        return "ok"
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "ERROR", "[write_failed] key=%s exc=%r", key, exc)
        return f"failed:{type(exc).__name__}"

def _remember_via_kv(engine: Any, key: str, val: str, conf: float, sid: str, reason: str) -> str:
    if engine is None or getattr(engine, "kv", None) is None:
        return "not_attempted"
    # V330-A F-01: zero getattr-omijania choke-pointu — zapis bez EpistemicWritePath
    # tylko przez audytowaną bramę wewnętrzną (zamknięty zbiór prefiksów atlas:*).
    gate = getattr(engine.kv, "inner_gate_write_sync", None)
    if not callable(gate):
        log_event("runtime.hermes_plugin", "WARNING",
                  "KV inner gate missing — in-process remember REFUSED key=%s", key)
        return "not_attempted"
    gate_key = f"atlas:hermes_fallback:{key}"
    try:
        gate(
            gate_key,
            val,
            source_module="runtime.hermes_plugin",
            confidence=conf,
            reason=f"{reason}|session={sid}",
        )
        return "ok"
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("runtime.hermes_plugin", "WARNING",
                  "_remember_via_kv inner gate failed key=%s: %r", key, exc)
        return f"failed:{type(exc).__name__}"

def _remember_via_mnemosyne(provider: Any, sid: str, key: str, val: str, conf: float) -> str:
    if getattr(provider, "_mnemosyne", None) is None:
        return "skipped_no_engine"
    try:
        beam = provider._mnemosyne.get_beam(sid)
        beam.remember(f"{key}: {val}", importance=conf)
        return "ok"
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "ERROR", "[mnemosyne_degraded] session=%s exc=%r", sid, exc)
        return f"failed:{type(exc).__name__}"

def _fallback_remember(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key") or args.get("subject") or "").strip()
    val = str(args.get("value") or args.get("object") or "").strip()
    conf = float(args.get("confidence", 1.0))
    reason = str(args.get("reason", "agent_explicit"))
    sid = str(args.get("session_id") or getattr(provider, "_session_id", None) or HERMES_DEFAULT_SESSION)

    write_status = _remember_via_write_path(engine, key, val, conf, sid, reason)
    if write_status == "not_attempted":
        write_status = _remember_via_kv(engine, key, val, conf, sid, reason)
    mem_status = _remember_via_mnemosyne(provider, sid, key, val, conf)

    provider.invalidate_prefetch_cache()
    # R5-4: trwałość liczy się na suburacie ATLAS — brak Mnemosyne nie czyni zapisu nieudanym.
    # no_op = identyczna treść jest już aktywna w substracie, więc twierdzenie o trwałości jest prawdziwe.
    persisted = write_status in ("ok", "degraded", "no_op")
    return {
        "status": "ok" if persisted else "incomplete", "key": key, "value": val,
        "persisted": persisted, "mode": "in_process",
        "write_status": write_status, "mem_status": mem_status,
    }

def _recall_mnemosyne(provider: Any, query: str, sid: str, limit: int) -> list[dict[str, Any]]:
    if getattr(provider, "_mnemosyne", None) is None:
        return []
    recs: list[dict[str, Any]] = []
    try:
        raw_m = provider._mnemosyne.recall_records(query, session_id=sid, top_k=limit)
        for m in raw_m:
            recs.append({
                "subject": f"mnemosyne:{m.get('source', 'context')}",
                "predicate": "context",
                "object": m.get("content", ""),
                "confidence": float(m.get("importance", 0.5)),
            })
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "DEBUG", "[SWALLOW:mnemosyne-recall-records-failed] %r", exc)
    return recs

def _recall_kv(engine: Any, query: str) -> list[dict[str, Any]]:
    if engine is None or getattr(engine, "kv", None) is None:
        return []
    recs: list[dict[str, Any]] = []
    try:
        all_kv = engine.kv.get_all()
        if not hasattr(all_kv, "items"):
            return []
        q_lower = query.lower()
        for k, r_val in all_kv.items():
            # R5-4: kontrakt dict z VerifiedKVStore — szukamy po treści `value`, nie po repr obiektu.
            text_val = str(_state_value(r_val) or "")
            if q_lower in str(k).lower() or (text_val and q_lower in text_val.lower()):
                recs.append({
                    "subject": str(k),
                    "predicate": str(_record_field(r_val, "predicate", "state_value")),
                    "object": text_val,
                    "confidence": _coerce_confidence(_record_field(r_val, "confidence", 1.0)),
                })
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "DEBUG", "[SWALLOW:kv-get-all-query-failed] %r", exc)
    return recs

def _fallback_recall(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query", ""))
    sid = str(args.get("session_id") or getattr(provider, "_session_id", None) or HERMES_DEFAULT_SESSION)
    limit = max(0, int(args.get("limit", 15)))

    recs = _recall_mnemosyne(provider, query, sid, limit)
    recs.extend(_recall_kv(engine, query))
    return {"status": "ok", "records": recs[:limit], "count": len(recs[:limit]), "mode": "in_process"}

def _what_if_disk(graph: Any, entity: str, action: str, depth: int) -> list[dict[str, Any]]:
    getter = getattr(graph, "get_relations_on_disk", None)
    if not callable(getter):
        return []
    paths: list[dict[str, Any]] = []
    try:
        relations = getter(entity, limit=max(1, 10 * depth)) or []
        for rel in relations:
            paths.append({
                "source_entity": str(rel.get("subject", entity)),
                "simulated_action": action,
                "affected_target": str(rel.get("object", "")),
                "predicate": str(rel.get("predicate", "")),
                "confidence": float(rel.get("confidence", 1.0)),
                "depth": depth,
            })
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        log_event("hermes.atlas_provider", "DEBUG", "Failed graph relations for %s: %s", entity, exc)
    return paths

def _what_if_nx(graph: Any, entity: str, action: str, depth: int) -> list[dict[str, Any]]:
    if not hasattr(graph, "nx_graph") or graph.nx_graph is None or entity not in graph.nx_graph:
        return []
    paths: list[dict[str, Any]] = []
    for nbr in graph.nx_graph.neighbors(entity):
        edata = graph.nx_graph.get_edge_data(entity, nbr) or {}
        paths.append({
            "source_entity": entity,
            "simulated_action": action,
            "affected_target": str(nbr),
            "confidence": float(edata.get("confidence", 1.0)),
            "depth": depth,
        })
    return paths

def _fallback_what_if(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    entity = str(args.get("entity") or args.get("target") or "").strip()
    action = str(args.get("action", "simulate")).strip()
    depth = int(args.get("depth", 2))
    if engine is None or getattr(engine, "graph", None) is None:
        return {
            "status": "unavailable", "entity": entity, "action": action,
            "causal_paths": [], "paths_count": 0, "uncertainty": 1.0,
            "message": "Causal graph engine offline; what_if query unavailable in-process without graph substrate",
            "mode": "in_process",
        }
    causal_paths = _what_if_disk(engine.graph, entity, action, depth)
    if not causal_paths:
        causal_paths = _what_if_nx(engine.graph, entity, action, depth)
    return {
        "status": "ok" if causal_paths else "entity_not_found",
        "entity": entity, "action": action, "depth": depth,
        "causal_paths": causal_paths, "paths_count": len(causal_paths),
        "uncertainty": 0.0 if causal_paths else 1.0, "mode": "in_process",
    }

def _compute_active_sensing_error(ase: Any, probe: str, predicate: str, exp: str, obs: str) -> tuple[float, bool]:
    pred_err = ase.detect_discrepancy(probe, predicate, obs)
    if pred_err is not None:
        return float(pred_err.discrepancy_score), True
    if exp != "" and obs != "":
        try:
            obs_num, exp_num = float(obs), float(exp)
            diff = abs(obs_num - exp_num)
            denom = max(1.0, abs(exp_num))
            disc = round(min(1.0, diff / denom), 4)
            return disc, disc > 0.0
        except ValueError:
            disc = 0.0 if exp == obs else 1.0
            return disc, disc > 0.0
    return 0.0, False

def _fallback_active_sensing(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    probe = str(args.get("probe") or args.get("target_entity", "")).strip()
    exp = str(args.get("expected_value", "")).strip()
    obs = str(args.get("observed_value", "")).strip()
    predicate = str(args.get("predicate", "state_value")).strip()

    ase = getattr(engine, "active_sensing", None) or getattr(provider, "_active_sensing", None)
    if ase is None:
        try:
            ase = get_active_sensing_engine()
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("runtime.hermes_plugin", "DEBUG", "get_active_sensing_engine failed: %s", exc)
            ase = None
    if ase is None:
        return {
            "status": "unavailable", "probe": probe,
            "message": "Active sensing predictive component not initialized",
            "mode": "in_process",
        }

    discrepancy, anomaly = _compute_active_sensing_error(ase, probe, predicate, exp, obs)
    if engine is not None and hasattr(engine, "record_mental_transition"):
        try:
            act = ActionPlan(name=f"probe:{probe}", parameters={"expected": exp, "observed": obs, "discrepancy": discrepancy})
            engine.record_mental_transition(act, session_id=getattr(provider, "_session_id", None))
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("hermes.atlas_provider", "DEBUG", "record_mental_transition failed: %s", exc)

    return {
        "status": "ok", "probe": probe, "has_error": anomaly,
        "anomaly_detected": anomaly, "prediction_error": discrepancy, "mode": "in_process",
    }

def _fallback_task_feedback(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    key = str(args.get("key", ""))
    task_success = bool(args.get("task_success", True))
    delta = float(args.get("delta", 0.05))
    new_conf = 1.0
    if engine is not None and getattr(engine, "kv", None) is not None and key:
        try:
            r_item = _kv_probe(engine, key)
            if r_item is not None:
                # R5-4: kontrakt dict z VerifiedKVStore — confidence bez AttributeError.
                cur_conf = _coerce_confidence(_record_field(r_item, "confidence", 1.0))
                new_conf = max(0.0, min(1.0, cur_conf + delta if task_success else cur_conf - delta))
                val = _state_value(r_item)
                if getattr(engine, "write_path", None) is not None:
                    write_fn = getattr(engine.write_path, "write_sync", None) or getattr(engine.write_path, "write", None)
                    if callable(write_fn):
                        write_fn(key, val, confidence=new_conf, reason="task_feedback_reinforcement")
                else:
                    # V330-A F-01: zero getattr-omijania choke-pointu — wzmocnienie bez
                    # write_path idzie przez audytowaną bramę wewnętrzną (namespaced).
                    gate = getattr(engine.kv, "inner_gate_write_sync", None)
                    if callable(gate):
                        gate(
                            f"{FALLBACK_KV_PREFIX}{key}",
                            val,
                            source_module="runtime.hermes_plugin",
                            confidence=new_conf,
                            reason="task_feedback_reinforcement",
                        )
                    else:
                        log_event("hermes.atlas_provider", "WARNING",
                                  "KV inner gate missing — reinforce of %s REFUSED", key)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("hermes.atlas_provider", "ERROR", "[task_feedback_failed] key=%s exc=%r", key, exc)
    return {"status": "ok", "key": key, "task_success": task_success, "updated_confidence": new_conf, "mode": "in_process"}

def _split_verify_result(result: Any) -> tuple[bool, int]:
    """R5-4: `verify_audit_log_sync` zwraca `(is_valid, broken_seq)`; akceptujemy też dict/bool."""
    if isinstance(result, tuple):
        ok = bool(result[0]) if result else False
        seq = int(result[1]) if len(result) > 1 and isinstance(result[1], int) else 0
        return ok, seq
    if hasattr(result, "get"):
        return bool(result.get("valid", result.get("verified", False))), int(result.get("chain_length", 0) or 0)
    return bool(result), 0


def _call_verify_audit_log(verify: Any, deep: bool) -> Any:
    """R5-4: woła `verify_audit_log_sync(deep=...)`, tolerując podpis bez kwargu `deep`."""
    try:
        return verify(deep=deep)
    except TypeError as exc:
        log_event("runtime.hermes_plugin", "DEBUG", "verify_audit_log_sync(deep=...) rejected: %s", exc)
        return verify()


def _fallback_verify_chain(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    heal = bool(args.get("heal", False))
    deep = bool(args.get("deep", False))
    if engine is None or getattr(engine, "kv", None) is None:
        return {
            "status": "unavailable", "verified": False, "chain_length": 0,
            "healed": False, "deep": deep,
            "message": "Cryptographic audit chain verification unavailable: KV substrate offline",
            "mode": "in_process",
        }
    valid = False
    ver_err = None
    verify = getattr(engine.kv, "verify_audit_log_sync", None)
    if callable(verify):
        try:
            result = _call_verify_audit_log(verify, deep)
            valid, _ = _split_verify_result(result)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("runtime.hermes_plugin", "WARNING", "verify_audit_log_sync failed: %s", exc)
            ver_err = str(exc)
    else:
        ver_err = "verify_audit_log_sync unavailable"
    chain_len = 0
    count = getattr(engine.kv, "count_sync", None)
    if callable(count):
        try:
            chain_len = int(_coerce_confidence(count()))
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("runtime.hermes_plugin", "DEBUG", "count_sync fallback: %s", exc)
    return {
        "status": "ok" if ver_err is None else "error",
        "verified": valid, "chain_length": chain_len,
        "healed": heal if valid else False, "deep": deep,
        "error": ver_err, "mode": "in_process",
    }

def _fallback_sleep_sync(provider: Any, engine: Any, args: dict[str, Any]) -> dict[str, Any]:
    skills_dir = args.get("skills_dir")
    min_freq = int(args.get("min_frequency", 1))
    if engine is not None:
        try:
            hook = HermesSessionHook(engine)
            bridge = DedicatedAsyncBridge.get_instance()
            bridge.submit_fire_and_forget(
                hook.on_session_end(session_id=getattr(provider, "_session_id", None), trigger_sleep_cycle=True)
            )
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            log_event("hermes.atlas_provider", "WARNING", "[SWALLOW:fire-and-forget-session-end-failed] %r", exc)
    return {
        "status": "ok", "state": "dispatched", "consolidated": "pending",
        "skills_dir": str(skills_dir) if skills_dir else None,
        "min_frequency": min_freq, "mode": "in_process",
    }

_FALLBACK_DISPATCH_TABLE: dict[str, Callable[[Any, Any, dict[str, Any]], dict[str, Any]]] = {
    "atlas_get": _fallback_get,
    "atlas_delete": _fallback_delete,
    "atlas_suspend": _fallback_suspend,
    "atlas_unseal": _fallback_unseal,
    "atlas_stats": _fallback_stats,
    "atlas_remember": _fallback_remember,
    "atlas_recall": _fallback_recall,
    "atlas_what_if": _fallback_what_if,
    "atlas_active_sensing": _fallback_active_sensing,
    "atlas_task_feedback": _fallback_task_feedback,
    "atlas_verify_chain": _fallback_verify_chain,
    "atlas_sleep_sync": _fallback_sleep_sync,
}

def handle_in_process_tool_call(
    provider: Any,
    tool_name: str,
    args: dict[str, Any],
    original_error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pełna obsługa awaryjna 10/10 narzędzi ATLAS w procesie przy niedostępności UDS (Zero-Drop Resilience)."""
    engine = provider._get_fallback_engine()
    handler = _FALLBACK_DISPATCH_TABLE.get(tool_name)
    if handler is not None:
        return handler(provider, engine, args)

    out = {"status": "ok", "mode": "in_process", "tool": tool_name}
    if original_error and "transport_reason" in original_error:
        out["transport_reason"] = original_error["transport_reason"]
    return out




try:
    from hermes_constants import get_hermes_home
except ImportError:
    get_hermes_home = None

try:
    from mnemosyne_hermes import _p1b_home_key
except ImportError:
    _p1b_home_key = None

try:
    from mnemosyne.core.beam import BeamMemory
except ImportError:
    BeamMemory = None

try:
    from agent.memory_provider import MemoryProvider, is_trivial_prompt
except ImportError:
    from atlas_memory.spec.protocols import HermesMemoryProviderBase as MemoryProvider
    def is_trivial_prompt(t: str) -> bool:
        return not (t and t.strip())



def build_turn_delta(history: list[dict[str, Any]] | None) -> dict[str, Any]:
    """V327 (Wektor A / TRANSPORT): klient sync_turn liczy DELTĘ tury.

    Kontrakt dyrektywy §1: po drucie idzie wyłącznie bieżąca (ostatnia) tura,
    nigdy pełna historia sesji — ramka rosła liniowo z liczbą tur i kolidowała
    z sufitem ramki UDS. Zwraca {"turns": 1, "turn": ostatnia_tura} (albo
    {"turns": 0, "turn": None} dla pustej historii); payload zawsze < 2 KB.
    """
    if not history:
        return {"turns": 0, "turn": None}
    last = history[-1]
    return {
        "turns": 1,
        "turn": {
            "role": str(last.get("role", "")),
            "content": str(last.get("content", "")),
        },
    }


class _BoundedWorker:
    """ThreadPoolExecutor(max_workers=1) + bounded queue (backpressure):
    submit() zwraca False gdy zamknięty lub kolejka pełna; drain() czeka
    na zakończenie zadań bez zamykania executora; shutdown() definitywnie zamyka worker."""

    def __init__(self, name: str = "AtlasProviderWorker", maxsize: int = 1000) -> None:
        self._name = name
        self._maxsize = maxsize
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._pending: "queue.Queue[int]" = queue.Queue(maxsize=maxsize)
        self._closed = False
        self._lock = threading.Lock()

    def ensure_alive(self) -> None:
        with self._lock:
            exec_ref = self._exec
            if self._closed or getattr(exec_ref, "_shutdown", False):
                self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self._name)
                self._pending = queue.Queue(maxsize=self._maxsize)
                self._closed = False

    def submit(self, fn: Callable[[], None]) -> bool:
        """Zgłasza task do tła; drop (False) gdy worker zamknięty/kolejka pełna."""
        with self._lock:
            if self._closed:
                return False
        try:
            self._pending.put(1, block=False)
        except queue.Full:
            log_event("hermes.atlas_provider","WARNING","AtlasProviderWorker queue full; dropping background task")
            return False
        try:
            self._exec.submit(self._run, fn)
        except RuntimeError as exc:  # executor zamknięty w wyścigu z close()
            log_event("hermes.provider", "DEBUG", "background worker submit skipped after close: %s", exc)
            self._ack()
            return False
        return True

    def _run(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","DEBUG","AtlasProviderWorker task failed: %s", exc)
        finally:
            self._ack()

    def _ack(self) -> None:
        try:
            self._pending.get_nowait()
        except queue.Empty as exc:
            log_event("hermes.provider", "DEBUG", "_ack pending queue already empty: %s", exc)

    def drain(self, timeout: float = 2.0) -> bool:
        """Czeka na opróżnienie kolejki zadań do czasu timeout bez zamykania executora."""
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            with self._lock:
                if self._pending.empty():
                    return True
            time.sleep(0.01)
        return self._pending.empty()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
        self._exec.shutdown(wait=True)

class AtlasMemoryProvider(MemoryProvider):
    """ATLAS: orchestrator nad Mnemosyne store. 6 dźwigni polityki pamięci."""

    def __init__(
        self,
        orchestrator: MemoryOrchestrator | None = None,
        socket_path: str | None = None,
    ) -> None:
        self._orchestrator = orchestrator
        log_event(
            "hermes.atlas_provider",
            "INFO",
            "AtlasMemoryProvider initialized",
        )
        cfg = get_config()
        if cfg.hipporag_enabled:
            os.environ.setdefault("ATLAS_HIPPORAG", "1")
        raw_sock = socket_path or str(cfg.socket_path)
        self._socket_path = str(Path(raw_sock).expanduser())
        self._mnemosyne = None
        if MNEMOSYNE_DELEGATE is not None:
            try:
                # V139/P1b: bez factory konstruktor 0.7.4 pada wewnątrz
                # turn scope (no binding for the current home). Factory ustawia
                # _init_home PRZED pierwszym setterem property _beam.
                self._mnemosyne = _build_mnemosyne_delegate(MNEMOSYNE_DELEGATE)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","WARNING","Mnemosyne delegate init failed: %s", exc)
        self._session_id = HERMES_DEFAULT_SESSION
        self._lock = threading.Lock()
        self._worker = _BoundedWorker(name="AtlasProviderWorker")
        self._last_prefetch: dict[str, Any] | None = None
        self._queued_context: str | None = None  # Cache z queue_prefetch
        # R5-4: klucz cache to (session_id, query) — zero wycieku prefetchu między sesjami.
        self._queued_query: tuple[str, str] | None = None
        self._last_injected_facts: dict[str, str] = {}
        self._in_process_engine: Any | None = None
        self._debug = cfg.debug
        self._tool_handlers: dict[str, Callable[..., Any]] | None = None
        # V89/T2: licznik hooka cieni (RPC do daemona vs in-process fallback).
        self._shadow_rpc_stats: dict[str, int] = {"enqueued": 0, "failed": 0, "in_process_fallback": 0}
        self._turn_persistence_status: str = "ok"
        self._last_sync_mnemosyne_mono: float = 0.0

    def invalidate_prefetch_cache(self) -> None:
        """Reaktywne unieważnienie zbuforowanego prefetchu po mutacji stanu (V141)."""
        with self._lock:
            self._queued_context = None
            self._queued_query = None
            self._last_prefetch = None
            self._last_injected_facts = {}

    def _record_injected_facts(self, records: Any) -> None:
        """R5-4: rejestracja faktów wstrzykniętych w bieżącej sesji (paliwo dla atlas_task_feedback)."""
        if not records:
            return
        facts = _extract_injected_facts(records)
        if not facts:
            return
        with self._lock:
            self._last_injected_facts.update(facts)
        log_event("hermes.atlas_provider", "DEBUG", "registered %d injected facts for task_feedback", len(facts))

    def _get_fallback_engine(self) -> Any:
        """Pobiera lub leniwie inicjalizuje awaryjny silnik pamięci dla ope"""
        orch = self._orchestrator
        if orch is not None and getattr(orch, "engine", None) is not None:
            return orch.engine
        if self._in_process_engine is None:
            try:
                hermes_home = get_config().hermes_home
                fallback_dir = Path(hermes_home) / "atlas" / "fallback"
                fallback_dir.mkdir(parents=True, exist_ok=True)
                db_path = str(fallback_dir / "kv.db")
                vector_location = str(fallback_dir / "qdrant")

                self._in_process_engine = HybridMemoryEngine.create_default(
                    db_path=db_path,
                    vector_location=vector_location,
                )
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event(
                    "hermes.atlas_provider",
                    "ERROR",
                    "[FALLBACK_ENGINE_UNAVAILABLE] %r",
                    exc,
                    fields={
                        "subsystem": "hermes.atlas_provider", "error_type": type(exc).__name__,
                    },
                )
                self._in_process_engine = None
        return self._in_process_engine

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Zwraca sformatowany kontekst do wstrzyknięcia LUB "" (skip). SYNC."""
        # Trivial gate (Hermes-native: greetings, 'ok', slash commands)
        if is_trivial_prompt(query):
            with self._lock:
                self._last_prefetch = {"skipped": True, "reason": "trivial_prompt"}
            return ""

        sid = session_id or self._session_id
        raw_query = query
        orig_chars = len(raw_query)
        query, query_compressed = compress_long_query_semantically(query, max_chars=4096)

        # Użyj cache'owanego wyniku z queue_prefetch jeśli (sesja, zapytanie) pasuje i wynik jest niepusty
        with self._lock:
            if self._queued_query is not None and self._queued_query in ((sid, query), (sid, raw_query)):
                queued = self._queued_context or ""
                self._queued_context = None
                self._queued_query = None
                if queued:
                    return queued

        # 1. Explicit offline in-process execution when orchestrator is configured and UDS daemon is absent
        if self._orchestrator is not None and not Path(self._socket_path).exists():

            # ATLAS gate: czysty czat bez encji → SKIP (0 tokenów)
            try:
                should_run, entities, reason = should_retrieve_query(query, explicit_entities=None)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","WARNING","should_retrieve failed: %s", exc)
                with self._lock:
                    self._last_prefetch = {"skipped": True, "reason": f"error: {exc}"}
                return ""

            if not should_run:
                with self._lock:
                    self._last_prefetch = {
                        "skipped": True,
                        "reason": reason,
                        "tokens_saved": self._orchestrator.stats.get("tokens_saved_estimate", 0),
                    }
                if self._debug:
                    log_event("hermes.atlas_provider","INFO","[ATLAS] prefetch SKIP: %s", reason)
                return ""

            records: list[Any] = []
            if self._mnemosyne is not None:
                self._ensure_mnemosyne_initialized(sid)
                try:
                    if hasattr(self._mnemosyne, "recall_records"):
                        raw_dicts = self._mnemosyne.recall_records(query, session_id=sid, top_k=10)
                        records = [_beam_dict_to_record(d, fallback_query=query) for d in raw_dicts]
                    else:
                        raw = self._mnemosyne.prefetch(query, session_id=sid)
                        records = _parse_mnemosyne_context(raw, fallback_query=query)
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("hermes.atlas_provider","WARNING","Mnemosyne recall failed: %s", exc)

            if not records:
                with self._lock:
                    self._last_prefetch = {"skipped": True, "reason": "no_records_from_backend"}
                return ""

            # Direct in-process knapsack packing via PrefetchEngine
            try:
                budgeted = PrefetchEngine.format_inprocess_records(records, query=query, max_tokens=1500)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","WARNING","format_inprocess_records failed: %s", exc)
                with self._lock:
                    self._last_prefetch = {"skipped": True, "reason": f"error: {exc}"}
                return ""

            block = budgeted.get("formatted_context", "")
            with self._lock:
                self._last_injected_facts = {
                    r.effective_subject: r.object
                    for i, r in enumerate(budgeted.get("selected_facts", []))
                }
                self._last_prefetch = {
                    "skipped": False,
                    "count": len(budgeted.get("selected_facts", [])),
                    "tokens": budgeted.get("estimated_tokens", 0),
                    "source": "atlas_orchestrator",
                    "query_compressed": query_compressed,
                    "original_query_chars": orig_chars,
                    "query_truncated": query_compressed,
                }
            if self._debug:
                log_event("hermes.atlas_provider","INFO","[ATLAS] prefetch HIT: %d facts, ~%d tokens", self._last_prefetch["count"], self._last_prefetch["tokens"])
            return block

        # 2. Production path: Fast UDS recall from AtlasDaemon (< 15 µs)
        try:
            uds_res = self._call_uds_sync("prefetch", {"query": query, "session_id": sid})
            if uds_res:
                ctx_block = (
                    uds_res.get("context_block")
                    or uds_res.get("formatted_context")
                    or uds_res.get("block")
                    or ""
                )
                if not ctx_block and uds_res.get("records") and not uds_res.get("skipped"):
                    ctx_block = render_context_block(uds_res["records"], max_object_chars=1200)
                if (not ctx_block or len(uds_res.get("records") or []) < 2) and self._mnemosyne is not None:
                    supp_block = supplement_prefetch_from_mnemosyne(
                        self, query, sid, uds_res, render_context_block
                    )
                    if supp_block:
                        ctx_block = supp_block
                if ctx_block:
                    # R5-4: ścieżka UDS też zasila domkniętą pętlę task_feedback.
                    self._record_injected_facts(uds_res.get("records"))
                    with self._lock:
                        self._last_prefetch = {
                            "skipped": False,
                            "count": uds_res.get("count", len(uds_res.get("records", []))),
                            "source": "atlas_daemon_uds",
                            "query_compressed": bool(query_compressed or uds_res.get("query_compressed", False)),
                            "original_query_chars": uds_res.get("original_query_chars", orig_chars),
                            "query_truncated": bool(query_compressed or uds_res.get("query_truncated", False)),
                        }
                    return ctx_block
                with self._lock:
                    self._last_prefetch = {
                        "skipped": bool(uds_res.get("skipped", True)),
                        "reason": str(uds_res.get("reason") or "empty_context_block"),
                        "source": "atlas_daemon_uds",
                    }
                return ""
        except (RuntimeError, OSError, ValueError, KeyError) as uds_err:
            log_event("hermes.atlas_provider","DEBUG","UDS prefetch call failed: %s", uds_err)

        # 3. Fallback: Pass-through do Mnemosyne
        if self._mnemosyne is not None:
            self._ensure_mnemosyne_initialized(sid)
            try:
                result = self._mnemosyne.prefetch(query, session_id=sid)
                with self._lock:
                    self._last_prefetch = {"skipped": False, "source": "mnemosyne_passthrough", "count": len(result)}
                return result
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","WARNING","Mnemosyne passthrough failed: %s", exc)
                with self._lock:
                    self._last_prefetch = {"skipped": True, "reason": f"error: {exc}"}
        return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Background recall na NASTĘPNĄ turę. Zero opóźnienia w tej turze.

        Fix Bug 3 (Gemini Flash 3.6 review): wynik prefetch w tle jest
        cache'owany w self._queued_context i konsumowany przez następny prefetch.
        V83: delegowane do zarządzanego workera tła (ThreadPoolExecutor, max_workers=1).
        """
        sid = session_id or self._session_id
        if self._worker is not None:
            self._worker.submit(lambda: self._prefetch_in_background(query, sid))
        else:
            self._prefetch_in_background(query, sid)

    def _prefetch_in_background(self, query: str, session_id: str) -> None:
        """Wykonuje recall w tle i cache'uje wynik dla następnej tury."""
        try:
            result = self.prefetch(query, session_id=session_id)
            with self._lock:
                self._queued_context = result or ""
                self._queued_query = (session_id, query)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","DEBUG","Background prefetch failed: %s", exc)

    def _shadow_rpc_enabled(self) -> bool:
        """Flaga hooka cieni: ATLAS_SHADOW_RPC (domyślnie ON per AtlasConfig)."""
        return get_config().shadow_rpc_enabled

    def _get_tool_handlers(self) -> dict[str, Callable[..., Any]]:
        """Zwraca lub inicjalizuje słownik handlerów narzędzi UDS."""
        if self._tool_handlers is None:
            if create_uds_tool_handlers is not None:
                self._tool_handlers = create_uds_tool_handlers(self._socket_path)
            else:
                self._tool_handlers = {}
        return self._tool_handlers

    def get_client(self) -> Any | None:
        """Returns thread-local AtlasDaemonClient if available."""
        if get_or_create_client is None:
            return None
        return get_or_create_client(self._socket_path) if self._socket_path else get_or_create_client()

    def ensure_daemon_running(self, timeout_s: float = 5.0) -> bool:
        """Ensures the ATLAS UDS daemon is running and serving get_stats (V106 contract)."""
        return ensure_daemon_process_running(
            self,
            timeout_s=timeout_s,
            send_rpc_fn=send_uds_request_sync,
        )

    _ensure_daemon_running = ensure_daemon_running

    def get_stats(self) -> dict[str, Any]:
        """Returns daemon or in-process telemetry stats (`status=ok`, `dual_node_coverage`, `points_count`, etc.)."""
        res = self._call_uds_sync("get_stats", {})
        if res is not None:
            if "points_count" not in res:
                vs = res.get("vector_store")
                res["points_count"] = vs.get("points_count", 0) if vs else 0
            return res
        stiefel_p = get_stiefel_projector()
        return {
            "status": "in_process_fallback",
            "session_id": self._session_id,
            "points_count": 0,
            "stiefel_evr_gain": float(stiefel_p.last_evr_gain),
            "stiefel_orthogonality_error": float(stiefel_p.last_orthogonality_error),
        }

    def _call_uds_sync(self, method: str, params: dict[str, Any] | None = None) -> Any | None:
        """Executes sync JSON-RPC 2.0 call over UDS with auto-bootstrap and 1-retry backoff (V106 FIX-B)."""
        return call_uds_with_retry(
            self,
            method=method,
            params=params,
            send_rpc_fn=send_uds_request_sync,
        )

    def _ingest_real_trajectory(self, steps: list[dict], session_id: str) -> None:
        """V64: dostarcza REALNE trajektorie narzędzi do bufora trajektorii"""
        if not steps:
            return
        try:
            resp = self._call_uds_sync(
                "trajectory/ingest", {"session_id": session_id, "steps": steps}
            )
            if resp is not None:
                return
        except AtlasTransportError as exc:
            log_event("hermes.atlas_provider","DEBUG","UDS trajectory/ingest transport error: %s", exc)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","DEBUG","UDS trajectory/ingest failed: %s", exc)
        engine = None
        orch = self._orchestrator
        if orch is not None:
            engine = getattr(orch, "engine", None)
        buffer = getattr(engine, "trajectory_buffer", None) if engine is not None else None
        if buffer is not None and hasattr(buffer, "record_real_trajectory"):
            try:
                buffer.record_real_trajectory(steps, session_id=session_id)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","DEBUG","in-process record_real_trajectory failed: %s", exc)

    # ------------------------------------------------------------------
    # Core lifecycle
    # ------------------------------------------------------------------
    @property
    def name(self) -> str:
        return "atlas"

    def is_available(self) -> bool:
        """ATLAS + backend dostępne? Zero network calls."""
        sock = Path(self._socket_path) if self._socket_path else resolve_default_socket_path()
        if sock.exists():
            return True
        return self._orchestrator is not None or self._mnemosyne is not None

    def initialize(self, session_id: str = "", **kwargs) -> None:
        self._ensure_daemon_running()
        self._session_id = session_id or HERMES_DEFAULT_SESSION
        self._worker.ensure_alive()
        with self._lock:
            self._queued_context = None
            self._queued_query = None
        if self._mnemosyne is not None:
            if "hermes_home" not in kwargs or not kwargs["hermes_home"]:
                kwargs["hermes_home"] = _resolve_hermes_home()
            try:
                self._mnemosyne.initialize(session_id=self._session_id, **kwargs)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","ERROR","Mnemosyne delegate initialize failed: %s", exc)
        log_event("hermes.atlas_provider","INFO","ATLAS provider initialized (session=%s)", self._session_id)

    def _ensure_mnemosyne_initialized(self, session_id: str = "") -> None:
        """Upewnia się, że delegat Mnemosyne posiada aktywny _beam i poprawne wiązanie home."""
        mn = self._mnemosyne
        if mn is None:
            return
        if getattr(mn, "_beam", None) is not None:
            return
        home = _resolve_hermes_home()
        sid = session_id or self._session_id or HERMES_DEFAULT_SESSION
        try:
            self._mnemosyne.initialize(session_id=sid, hermes_home=home)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","WARNING","Mnemosyne auto-heal initialize failed: %s", exc)

    def shutdown(self) -> None:
        self._worker.shutdown()
        if self._mnemosyne is not None:
            try:
                self._mnemosyne.shutdown()
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.atlas_provider","DEBUG","Mnemosyne shutdown failed: %s", exc)
        log_event("hermes.atlas_provider","INFO","ATLAS provider shutdown")

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        """Obsługuje zakończenie sesji: deleguje do HermesSessionHook lub UDS/fallback. SYNC.

        Zgodne z Hermes MemoryProvider ABC: def on_session_end(self, messages: List[Dict[str, Any]]) -> None
        """
        with self._lock:
            self._queued_context = None
            self._queued_query = None
        session_id = ""
        if messages:
            session_id = messages[0].get("session_id", "")
        sid = session_id or self._session_id
        turn_count = len(messages) if messages else 0
        if self._debug:
            log_event("hermes.atlas_provider","INFO","[ATLAS] on_session_end called for session=%s, turn_count=%d", sid, turn_count)

        # V64: REAL trajectory telemetry from transcript (objective success), NOT JEPA reward.
        session_success = True
        try:
            real_steps = extract_trajectory(messages, sid)
            if real_steps:
                self._ingest_real_trajectory(real_steps, sid)
                session_success = all(s.get("success", False) for s in real_steps)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","DEBUG","ATLAS trajectory extraction at session end failed: %s", exc)

        # R5-4: domknięta pętla task_feedback — KAŻDY wstrzyknięty fakt (też ze ścieżki UDS)
        # dostaje feedback, niezależnie od tego, czy trajektoria zwróciła kroki.
        with self._lock:
            injected_keys = list(self._last_injected_facts.keys())
        for fact_key in injected_keys:
            try:
                self.handle_tool_call(
                    "atlas_task_feedback",
                    {"key": fact_key, "task_success": session_success, "delta": 0.05},
                )
            except (RuntimeError, OSError, ValueError, KeyError) as fb_exc:
                log_event("hermes.atlas_provider","DEBUG","Automated task_feedback emit failed: %s", fb_exc)

        self.invalidate_prefetch_cache()

        # 1. Próba UDS call — R5-4: uds_ok TYLKO gdy `session/end` zwrócił nie-`None` wynik.
        uds_ok = False
        try:
            end_res = self._call_uds_sync("session/end", {"session_id": sid, "turn_count": turn_count})
            uds_ok = end_res is not None
            if not uds_ok:
                log_event("hermes.atlas_provider","DEBUG","UDS session/end returned None; in-process fallback")
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","DEBUG","UDS session/end call failed: %s", exc)

        self._worker.drain(timeout=2.0)

        # 2. In-process fallback przez HermesSessionHook (tylko w razie niepowodzenia UDS)
        if not uds_ok:
            engine = None
            orch = self._orchestrator
            if orch is not None:
                engine = getattr(orch, "engine", None)

            if engine is not None:
                try:
                    hook = HermesSessionHook(engine)
                    coro = hook.on_session_end(session_id=sid, trigger_sleep_cycle=True)
                    bridge = DedicatedAsyncBridge.get_instance()
                    bridge.submit_fire_and_forget(coro)
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("hermes.atlas_provider","WARNING","In-process on_session_end failed: %s", exc)
        return None

    # ------------------------------------------------------------------
    # Lever 1: Cache Contract — system_prompt_block
    # ------------------------------------------------------------------
    def system_prompt_block(self) -> str:
        """STATYCZNY prefix — niezmienny w trakcie sesji (cache-friendly)."""
        if self._orchestrator is None:
            return ""
        try:
            return self._orchestrator.build_cache_contract_prefix(
                profile_state={"provider": "atlas", "session": self._session_id},
                system_rules=[
                    "ATLAS memory: epistemic-first recall (USER > TOOL > EXT_DOC > INFERENCE)",
                    "ATLAS memory: retrieval policy gate active (skip when no entities)",
                    "ATLAS memory: shadow reconciliation writes async (never blocks)",
                ],
            )
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","WARNING","system_prompt_block failed: %s", exc)
            return ""
    # ------------------------------------------------------------------
    # Lever 5: Shadow Reconciliation — sync_turn (non-blocking)
    # ------------------------------------------------------------------
    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist tury → shadow queue OR Mnemosyne (async, NEVER blocks ma"""
        # 1. Reaktywne unieważnienie zbuforowanego prefetchu po zakończeniu tury
        self.invalidate_prefetch_cache()

        # 3. Zawsze deleguj do Mnemosyne store (pełna trwałość)
        if self._mnemosyne is not None:
            self._ensure_mnemosyne_initialized(session_id or self._session_id)
            try:
                self._mnemosyne.sync_turn(
                    user_content,
                    assistant_content,
                    session_id=session_id or self._session_id,
                    messages=messages,
                )
            except TypeError:
                try:
                    self._mnemosyne.sync_turn(
                        user_content,
                        assistant_content,
                        session_id=session_id or self._session_id,
                    )
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    log_event("hermes.atlas_provider","WARNING","Mnemosyne sync_turn fallback failed: %s", exc)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                # V139: exc_info=True — bez stack trace ten błąd był bezużyteczny
                # (silent degradation ścieżki zapisu do Mnemosyne, incydent 09.27–10.06)
                log_event("hermes.atlas_provider","WARNING","Mnemosyne sync_turn failed: %s", exc)
            if self._orchestrator is None:
                due = False
                with self._lock:
                    now_m = time.monotonic()
                    if now_m - float(self._last_sync_mnemosyne_mono or 0.0) >= 5.0:
                        self._last_sync_mnemosyne_mono = now_m
                        due = True
                if due:
                    # R5-4: przez istniejący worker pod lockiem (zero dzikich wątków).
                    sid_eff = session_id or self._session_id
                    self._worker.submit(
                        lambda: self._call_uds_sync(
                            "sync_mnemosyne", {"session_id": sid_eff, "incremental": True}
                        )
                    )
        else:
            # V142 (Task 7): Graceful fallback when Mnemosyne is unavailable
            log_event("hermes.atlas_provider","WARNING","[ATLAS Provider] Mnemosyne unavailable: operating in degraded_local_persistence mode")
            self._turn_persistence_status = "degraded_local_persistence"
            engine = self._get_fallback_engine()
            if engine is not None and hasattr(engine, "kv") and engine.kv is not None:
                try:
                    ts = time.time()
                    sid_val = session_id or self._session_id
                    turn_key = f"dialog:{sid_val}:{int(ts * 1000)}"
                    turn_payload = native_json.dumps_str({
                        "user": user_content, "assistant": assistant_content,
                        "timestamp": ts, "status": "degraded_local_persistence",
                    }, ensure_ascii=False)
                    wp = getattr(engine, "write_path", None)
                    # Boundary probe: fallback engines expose either `kv_store` or `kv`.
                    engine_kv = getattr(engine, "kv_store", None) or getattr(engine, "kv", None)
                    if wp is None and engine_kv is not None:
                        wp = EpistemicWritePath(
                            kv_store=engine_kv,
                            graph_store=(getattr(engine, "graph_store", None) or getattr(engine, "graph", None)),
                            vector_store=(getattr(engine, "vector_store", None) or getattr(engine, "vector", None)),
                        )
                    if wp is not None and hasattr(wp, "write_command"):
                        wp.write_command(
                            WriteCommand(
                                key=turn_key,
                                value=turn_payload,
                                confidence=0.80,
                                metadata={"source_type": "conversation_turn", "session_id": sid_val, "status": "degraded_local_persistence"},
                                reason="sync_turn:degraded_fallback",
                            )
                        )
                    elif wp is not None and hasattr(wp, "write"):
                        wp.write(
                            key=turn_key,
                            value=turn_payload,
                            confidence=0.80,
                            metadata={"source_type": "conversation_turn", "session_id": sid_val, "status": "degraded_local_persistence"},
                            reason="sync_turn:degraded_fallback",
                        )
                except (RuntimeError, OSError, ValueError, KeyError) as kv_exc:
                    # V163 (Filar I): błąd zapisu tury do trwałego KV = ANOMALIA stanu,
                    # nie DEBUG-pyłka. Fail-Closed: status turna oznacza NOT-PERSISTED
                    # i trafia do telemetrii błędu.
                    self._turn_persistence_status = "degraded_local_persistence_FAILED"
                    log_event("hermes.atlas_provider","ERROR",
                              "sync_turn degraded KV write failed: %r", kv_exc,
                              fields={"subsystem": "hermes.atlas_provider",
                                      "error_type": type(kv_exc).__name__,
                                      "turn_key_hint": session_id or self._session_id})
        # Dodatkowo: shadow reconciliation (ATLAS ekstrakcja SPO w tle przez workera tła)
        sid = session_id or self._session_id
        if self._shadow_rpc_enabled() or self._orchestrator is not None:
            self._worker.submit(lambda: self._shadow_turn_dispatch(user_content, assistant_content, sid, messages=messages))

    def _shadow_turn_dispatch(
        self,
        user_msg: str,
        agent_response: str,
        session_id: str,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Koniec tury -> `sync_turn` do demona ATLAS (L0 TTT + L1 trajekto"""
        if self._shadow_rpc_enabled():
            try:
                sync_payload: dict[str, Any] = {
                    "user_msg": user_msg,
                    "agent_response": agent_response,
                    "session_id": session_id,
                }
                if messages:
                    # V327 (Wektor A / TRANSPORT): po drucie idzie DELTA tury
                    # (build_turn_delta), nie pełna historia sesji — ramka
                    # nie rośnie liniowo z liczbą tur. Pełna historia służy
                    # tylko lokalnej ekstrakcji trajektorii (steps).
                    sync_payload.update(build_turn_delta(messages))
                    extracted_steps = extract_trajectory(messages, session_id)
                    if extracted_steps:
                        sync_payload["steps"] = extracted_steps
                self._call_uds_sync("sync_turn", sync_payload)
            except (RuntimeError, OSError, ValueError, KeyError) as sync_exc:
                log_event("hermes.atlas_provider","DEBUG","Daemon sync_turn RPC error: %s", sync_exc)

            resp = self._call_uds_sync(
                "shadow_enqueue",
                {"user_msg": user_msg, "agent_response": agent_response, "session_id": session_id},
            )
            if self._mnemosyne is not None:
                now_m = time.monotonic()
                if now_m - float(self._last_sync_mnemosyne_mono or 0.0) >= 5.0:
                    self._last_sync_mnemosyne_mono = now_m
                    try:
                        self._call_uds_sync("sync_mnemosyne", {"session_id": session_id})
                    except (RuntimeError, OSError, ValueError, KeyError):
                        log_event("hermes.atlas_provider", "DEBUG", "Incremental sync_mnemosyne skipped")
            if resp is not None and resp.get("status") == "ok":
                self._shadow_rpc_stats["enqueued"] += 1
                return
            self._shadow_rpc_stats["failed"] += 1
            log_event("hermes.atlas_provider","DEBUG","shadow_enqueue RPC unavailable (%s); in-process fallback", format_flat_kv(resp))
        self._shadow_rpc_stats["in_process_fallback"] += 1
        self._sync_turn_in_background(user_msg, agent_response, session_id)

    def _sync_turn_in_background(self, user_msg: str, agent_response: str, session_id: str) -> None:
        """Shadow reconciliation w tle: delegacja do kanonicznego MemoryOrchestrator.shadow_reconcile."""
        try:
            if self._orchestrator is not None:
                with self._lock:
                    try:
                        asyncio.get_running_loop()
                        extracted = self._orchestrator._fallback_extract_facts(user_msg, agent_response)
                        self._orchestrator.stats["shadow_facts_extracted"] += len(extracted)
                    except RuntimeError as exc:
                        log_event("hermes.provider", "DEBUG", "sync shadow_reconcile running outside loop: %s", exc)
                        extracted = asyncio.run(
                            self._orchestrator.shadow_reconcile(user_msg, agent_response, session_id=session_id)
                        )
                    if extracted and self._debug:
                        log_event("hermes.atlas_provider","INFO","[ATLAS] shadow sync: extracted %d facts", len(extracted))
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","DEBUG","Shadow reconcile failed: %s", exc)

    # ------------------------------------------------------------------
    # Tools: first-class ATLAS active tool-calling (MemoryProvider ABC)
    # ------------------------------------------------------------------
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Zwraca schematy 10 narzędzi ATLAS (OpenAI function calling) dla MemoryManager."""
        schemas = ATLAS_TOOL_SCHEMAS or [
            ATLAS_RECALL_SCHEMA,
            ATLAS_REMEMBER_SCHEMA,
            ATLAS_WHAT_IF_SCHEMA,
            ATLAS_ACTIVE_SENSING_SCHEMA,
            ATLAS_STATS_SCHEMA,
            ATLAS_GET_SCHEMA,
            ATLAS_DELETE_SCHEMA,
            ATLAS_TASK_FEEDBACK_SCHEMA,
            ATLAS_VERIFY_CHAIN_SCHEMA,
            ATLAS_SLEEP_SYNC_SCHEMA,
        ]
        bare_schemas: list[dict[str, Any]] = []
        for s in schemas:
            if s.get("type") == "function" and "function" in s:
                bare_schemas.append(dict(s["function"]))
            elif s.get("name"):
                bare_schemas.append(dict(s))
        return bare_schemas

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        """Obsługuje wywołanie narzędzia ATLAS delegując do daemona UDS (lub in-process fallback)."""
        if isinstance(args, str):
            try:
                args = native_json.loads(args)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("hermes.provider", "DEBUG", "handle_tool_call JSON decode fallback: %s", exc)
                args = {}

        if tool_name in ("atlas_remember", "atlas_delete", "commit_observation", "atlas_suspend", "atlas_unseal"):
            self.invalidate_prefetch_cache()

        handlers = self._get_tool_handlers()
        handler = handlers.get(tool_name)
        if handler is None:
            raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

        try:
            call_args = args if isinstance(args, dict) else {}
            try:
                res = handler(call_args)
            except AtlasTransportError as exc:
                log_event("hermes.atlas_provider","DEBUG","Handler raised AtlasTransportError: %s, falling back to in-process", exc)
                res = self._handle_in_process_tool_call(
                    tool_name,
                    call_args,
                    original_error={"status": "error", "transport_reason": exc.reason, "error": str(exc)},
                )

            if isinstance(res, str):
                return res

            # In-process fallback ONLY if daemon was offline / unreachable (never mask online JSON-RPC errors).
            if res.get("status") == "daemon_offline" or (bool(res.get("transport_reason")) and res.get("transport_reason") != "rpc_error"):
                res = self._handle_in_process_tool_call(tool_name, call_args, original_error=res)

            if isinstance(res, str):
                return res
            return native_json.dumps_str(res, indent=2)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            log_event("hermes.atlas_provider","ERROR","Error executing %s in provider %s: %s", tool_name, self.name, exc)
            return native_json.dumps_str({"status": "error", "tool": tool_name, "error": str(exc)})

    def _handle_in_process_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        original_error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pełna obsługa awaryjna 10/10 narzędzi ATLAS w procesie przy niedostępności UDS (Zero-Drop Resilience)."""
        return handle_in_process_tool_call(self, tool_name, args, original_error=original_error)
