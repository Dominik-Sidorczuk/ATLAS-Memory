"""Ring 2 (substrate): belief revision — Popperian supersede wiring and the Doyle JTMS cascade.

Extracted from ``substrate/write_tx.py`` verbatim (Ring-2 cohesion + the v342 2000-LOC module cap).
These helpers *are* the belief-revision half of a write: they decide whether a supersede is
falsifier-driven, invalidate KV/graph/vector state for the defeated key, and cascade dependency
invalidation. ``write_tx`` keeps the transaction typestate and the saga projector; the cascade
lives here so it can be reasoned about (and tested) without the whole write context.
"""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Mapping
from typing import Any

from atlas_memory.spec.bus import ConfidenceUpdate, EpistemicStatus, stamp_epistemic_status
from atlas_memory.spec.errors import InvariantViolation
from atlas_memory.spec.models import ArbitrationResult, resolve_confidence
from atlas_memory.spec.protocols import (
    emit_log_event as log_event,
)
from atlas_memory.spec.protocols import get_telemetry_sink


def _check_popperian_falsifier(
    arb_res: ArbitrationResult, metadata: dict[str, Any], old_key: str, existing_items: dict[str, Any]
) -> tuple[bool, str]:
    is_popperian = False
    fulfilled_falsifier = ""
    if getattr(arb_res, "best_candidate", None) is not None:
        cand = arb_res.best_candidate
        if (
            getattr(cand, "conflict_type", None) == "popperian_falsification"
            or getattr(cand, "reason", None) == "falsification_fulfilled"
        ):
            is_popperian = True
            fulfilled_falsifier = str(
                cand.metadata.get("fulfilled_falsifier") or cand.metadata.get("falsifier") or cand.message
            )
    if not is_popperian and "falsifier" in metadata:
        is_popperian = True
        fulfilled_falsifier = str(metadata.get("fulfilled_falsifier") or metadata.get("falsifier"))
    if not fulfilled_falsifier and old_key in existing_items:
        old_item_peek = existing_items[old_key]
        old_m = old_item_peek.get("metadata") or {} if old_item_peek else {}
        if old_m.get("falsifier"):
            is_popperian = True
            fulfilled_falsifier = str(old_m.get("falsifier"))
    return is_popperian, fulfilled_falsifier

def _supersede_old_item_kv(
    write_path: Any,
    old_key: str,
    key: str,
    existing_items: dict[str, Any],
    is_popperian: bool,
    fulfilled_falsifier: str,
) -> dict[str, Any] | None:
    old_item = existing_items.get(old_key)
    if old_item is None and write_path.kv_store is not None and callable(getattr(write_path.kv_store, "get_sync", None)):
        old_item = write_path.kv_store.get_sync(old_key)
    if old_item is None:
        return None
    backup_old_item = dict(old_item)
    old_val = old_item.get("value", "")
    old_meta = dict(old_item.get("metadata") or {})
    prev_old_rev = int(old_meta.get("revision_count", old_item.get("revision_count", 0)) or 0)
    stamp_epistemic_status(old_meta, EpistemicStatus.SUPERSEDED)
    old_meta.update({
        "superseded_by": key, "superseded_at": time.time(),
        "revision_count": prev_old_rev + 1,
    })
    if is_popperian:
        old_meta.update({"is_falsified": True, "falsified_by": key, "fulfilled_falsifier": fulfilled_falsifier})
    if str(old_key) != str(key) and write_path.kv_store is not None and hasattr(write_path.kv_store, "set_sync"):
        try:
            write_path.apply_epistemic_update(
                old_key,
                old_val,
                confidence=float(old_item.get("confidence", 1.0)),
                metadata=old_meta,
                reason="superseded_by_belief_revision",
            )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive", "WARNING", "[WritePath] Error marking old key superseded in KV: %s", exc)
        # V344 (R2-4/T1): the old-key vector point is purged in exactly ONE place —
        # _purge_old_key_vector() inside wire_belief_revision_supersede() — so the SAGA
        # compensation has a single, restorable deletion to undo.
        if getattr(write_path, "hot_buffer", None) and hasattr(write_path.hot_buffer, "purge"):
            write_path.hot_buffer.purge(old_key)
    return backup_old_item

def _wire_supersede_graph_and_popperian(
    write_path: Any,
    key: str,
    old_key: str,
    confidence: float,
    session_id: str | None,
    is_popperian: bool,
    fulfilled_falsifier: str,
    metadata: dict[str, Any],
) -> None:
    if str(old_key) != str(key) and write_path.graph_store is not None and hasattr(write_path.graph_store, "add_relation"):
        try:
            eff_sess = (
                str(metadata.get("session_id") or session_id)
                if (metadata.get("session_id") or session_id)
                else None
            )
            for rel, s, o in (("SUPERSEDED_BY", str(old_key), str(key)), ("solves_conflict", str(key), str(old_key)), ("FALSIFIED", str(key), str(old_key))):
                write_path.graph_store.add_relation(s, rel, o, confidence=confidence, session_id=eff_sess)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ge:
            log_event("cognitive", "DEBUG", "[WritePath] Error wiring SUPERSEDED_BY/solves_conflict/FALSIFIED edge in graph: %s", ge)
    if is_popperian:
        metadata["is_falsified"] = True
        metadata["falsified_key"] = str(old_key)
        metadata["fulfilled_falsifier"] = fulfilled_falsifier
        log_event(
            "cognitive",
            "INFO",
            "[CORTEX:BELIEF_REVISION] Falsifier fulfilled for '%s': %s (by '%s', conf=%.2f)",
            str(old_key),
            fulfilled_falsifier,
            str(key),
            confidence,
        )
        log_event(
            "cortex",
            "INFO",
            "[CORTEX:BELIEF_REVISION] Falsifier fulfilled: %s",
            fulfilled_falsifier,
        )

def _purge_old_key_vector(write_path: Any, old_key: str, metadata: dict[str, Any]) -> None:
    if write_path.vector_store is None:
        return
    keys_to_purge = [str(old_key), f"kv:{old_key}"] if not str(old_key).startswith("kv:") else [str(old_key), str(old_key)[3:]]
    try:
        for k_purge in keys_to_purge:
            # Boundary probe: third-party/stub vector stores expose either delete API; single-level only.
            del_fn = getattr(write_path.vector_store, "delete_by_upsert_key_sync", None) or getattr(write_path.vector_store, "delete_sync", None)
            if callable(del_fn):
                del_fn(k_purge)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ve:
        log_event("cognitive", "WARNING", "[WritePath] Vector delete error for %s: %s", old_key, ve)
        metadata["vector_tombstone_pending"] = True

def _jtms_key_variants(key: str) -> tuple[str, ...]:
    """Returns exact JTMS premise key plus its ':note'-stripped or ':note'-suffixed equivalent."""
    clean = str(key or "").strip()
    if not clean:
        return ()
    if clean.endswith(":note"):
        base = clean[:-5]
        return (clean, base) if base else (clean,)
    return (clean, f"{clean}:note")


def _check_jtms_dependency(
    cand_key: str,
    curr_key: str,
    meta: dict[str, Any],
    env: dict[str, Any],
    graph: Any,
) -> tuple[bool, list[str]]:
    raw = meta.get("premises") or env.get("premises") or meta.get("derived_from") or env.get("derived_from") or []
    premises = [raw] if isinstance(raw, str) else (list(raw) if isinstance(raw, list) else [])
    curr_variants = set(_jtms_key_variants(str(curr_key)))
    prem_variants = {v for p in premises for v in _jtms_key_variants(str(p))}
    if curr_variants & prem_variants:
        return True, premises
    if graph is not None and callable(getattr(graph, "has_relation", None)):
        try:
            for variant in curr_variants:
                if graph.has_relation(cand_key, "depends_on", variant) or graph.has_relation(cand_key, "derived_from", variant):
                    return True, premises
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive.write_transaction", "DEBUG", "JTMS graph relation check skipped for %s->%s: %s", cand_key, curr_key, exc)
            return False, premises
    return False, premises


def _apply_jtms_invalidation(
    item: Any,
    cand_key: str,
    curr_key: str,
    premises: list[str],
    meta: dict[str, Any],
    env: dict[str, Any],
    is_popperian: bool,
    kv: Any,
    hot_buf: Any,
    vec_store: Any = None,
    graph: Any = None,
    write_path: Any = None,
) -> None:
    src = str(meta.get("source_type") or meta.get("source") or env.get("source") or "")
    if src not in ("agent_inference", "shadow_inference") and not meta.get("is_inference") and not premises:
        return
    conf = resolve_confidence(
        item.get("confidence") if isinstance(item, Mapping) else getattr(item, "confidence", None),  # Boundary parse: duck-typed store row (KV / hot buffer / dependents query)
        default=1.0,
    )
    meta_up = dict(meta)
    meta_up["jtms_stale_premise"] = curr_key
    meta_up["needs_revalidation"] = True
    stamp_epistemic_status(meta_up, EpistemicStatus.NEEDS_REVERIFICATION)
    new_conf = round(conf * 0.5, 4)
    if kv is not None and callable(getattr(kv, "set_sync", None)):
        apply_conf_fn = getattr(write_path, "apply_confidence_update", None)
        seam = getattr(write_path, "apply_epistemic_update", None)
        if not callable(apply_conf_fn) and not callable(seam):
            raise InvariantViolation(
                module="substrate.belief_revision",
                name="jtms_update_without_write_seam",
                observed=0,
                expected=1,
                hint=f"write_path must expose apply_confidence_update/apply_epistemic_update (key={cand_key})",
            )
        try:
            if callable(apply_conf_fn):
                upd = ConfidenceUpdate(
                    key=cand_key,
                    confidence=new_conf,
                    reason="jtms_needs_revalidation",
                    epistemic_status=EpistemicStatus.NEEDS_REVERIFICATION,
                    metadata_patch=(
                        ("jtms_stale_premise", curr_key),
                        ("needs_revalidation", True),
                    ),
                )
                try:
                    apply_conf_fn(upd, existing_record=item)
                except TypeError:
                    apply_conf_fn(upd)
            else:
                val = item.get("value") if isinstance(item, Mapping) else getattr(item, "value", None)  # Boundary parse: duck-typed store row
                seam(cand_key, val, confidence=new_conf, metadata=meta_up, reason="jtms_needs_revalidation")
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive", "WARNING", "[WritePath] KV supersede update failed for %s: %s", cand_key, exc)
    if hot_buf is not None and callable(getattr(hot_buf, "update", None)):
        val = item.get("value") if isinstance(item, Mapping) else getattr(item, "value", None)  # Boundary parse: duck-typed store row (KV / hot buffer / dependents query)
        try:
            hot_buf.update(
                key=cand_key,
                value=val,
                confidence=new_conf,
                metadata=meta_up,
                source_type=str(meta_up.get("source_type") or meta_up.get("source") or "user_explicit"),
            )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("cognitive", "WARNING", "[WritePath] HotBuffer JTMS refresh failed for %s: %s", cand_key, exc)


def propagate_jtms_invalidation(
    write_path: Any,
    defeated_key: str,
    is_popperian: bool = False,
    max_cascade_depth: int = 3,
) -> list[str]:
    """V237: Doyle Justification-Based Truth Maintenance System (JTMS) cascade.

    V344 (R2-4): dependent lookup is pushed down to SQLite through
    ``find_premise_dependents_sync``; the paginated ``get_all_sync`` full scan is
    kept only as a fallback for stub KV stores that do not expose that method.
    """
    if not defeated_key or max_cascade_depth <= 0:
        return []
    visited: set[str] = {str(defeated_key)}
    queue: list[tuple[str, int]] = [(str(defeated_key), 0)]
    cascaded_keys: list[str] = []
    kv = getattr(write_path, "kv_store", None)
    graph = write_path.graph_store
    hot_buf = getattr(write_path, "hot_buffer", None)
    vec_store = getattr(write_path, "vector_store", None)
    engine = getattr(write_path, "engine", None)
    proc_store = getattr(engine, "procedural_store", None) if engine is not None else None
    find_dependents = getattr(kv, "find_premise_dependents_sync", None) if kv is not None else None
    batch_get = getattr(kv, "get_states_sync", None) if kv is not None else None
    active_states: dict[str, Any] = {}
    if not callable(find_dependents) and kv is not None and callable(getattr(kv, "get_all_sync", None)):
        # Stub stores without the SQL premise index only: paginated full scan.
        offset = 0
        while True:
            page = kv.get_all_sync(limit=5000, offset=offset, paged=True) or {}
            if not page:
                break
            active_states.update(page)
            if len(page) < 5000:
                break
            offset += 5000
    while queue:
        curr_key, depth = queue.pop(0)
        if depth >= max_cascade_depth:
            continue
        if callable(find_dependents):
            # V344 (R2-4/T3): targeted premise lookup -> ONE batched confidence read
            # for the candidate dependents (zero get_sync / get_all_sync calls).
            try:
                found_deps: dict[str, Any] = {}
                for variant in _jtms_key_variants(curr_key):
                    raw_hit: Any = find_dependents(variant) or {}
                    if isinstance(raw_hit, Mapping):  # Boundary parse: duck-typed store row (KV / hot buffer / dependents query)
                        found_deps.update(raw_hit)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as dep_exc:
                log_event("cognitive.write_transaction", "WARNING", "JTMS premise lookup failed for %s: %s", curr_key, dep_exc)
                found_deps = {}
            cand_keys = [k for k in found_deps if k not in visited]
            dep_rows: dict[str, Any] = {}
            if cand_keys and callable(batch_get):
                try:
                    dep_rows_raw = batch_get(cand_keys) or {}
                    dep_rows = dict(dep_rows_raw) if dep_rows_raw else {}
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as batch_exc:
                    log_event("cognitive.write_transaction", "WARNING", "JTMS batched dependent read failed for %s: %s", curr_key, batch_exc)
                    dep_rows = {}
            candidates = {}
            for dep_key in cand_keys:
                dep_row = dep_rows.get(dep_key) or found_deps.get(dep_key)
                if dep_row is not None:
                    candidates[dep_key] = dep_row
        else:
            candidates = active_states
        for cand_key, item in list(candidates.items()):
            if cand_key in visited:
                continue
            meta = (item.get("metadata") if isinstance(item, Mapping) else getattr(item, "metadata", None)) or {}  # Boundary parse: duck-typed store row (KV / hot buffer / dependents query)
            env = meta.get("derivation_envelope") or {}
            is_dep, premises = _check_jtms_dependency(cand_key, curr_key, meta, env, graph)
            if is_dep:
                visited.add(cand_key)
                cascaded_keys.append(cand_key)
                _apply_jtms_invalidation(item, cand_key, curr_key, premises, meta, env, is_popperian, kv, hot_buf, vec_store, graph, write_path=write_path)
                queue.append((cand_key, depth + 1))
    jtms_cascade = getattr(write_path, "jtms_cascade", None)
    sop_falsified: list[str] = []
    if proc_store is not None and callable(getattr(jtms_cascade, "invalidate_fact", None)):
        sop_falsified = list(jtms_cascade.invalidate_fact(str(defeated_key), notify_procedural_store=proc_store) or [])
    if cascaded_keys:
        get_telemetry_sink().log_conflict(
            old_key=str(defeated_key), new_key="JTMS_CASCADE",
            resolution="cascade_falsified" if is_popperian else "needs_revalidation",
            details=f"affected {len(cascaded_keys)} keys",
        )
    if sop_falsified:
        log_event(
            "cognitive.write_transaction", "INFO",
            "JTMS->SOP: %s invalidated %d procedure(s): %s", str(defeated_key), len(sop_falsified), sop_falsified,
        )
    return cascaded_keys

def wire_belief_revision_supersede(
    write_path: Any,
    key: str,
    confidence: float,
    metadata: dict[str, str | int | float | bool | list[str] | dict[str, str | int | float | bool | list[str] | None] | None],
    session_id: str | None,
    arb_res: ArbitrationResult,
    existing_items: Mapping[str, str | int | float | bool | list[str] | dict[str, str | int | float | bool | list[str] | None] | None],
) -> tuple[dict[str, str | int | float | bool | list[str] | dict[str, str | int | float | bool | list[str] | None] | None] | None, str | None]:
    """Handles belief revision wiring: supersedes old key in KV, graph, hot buffer, and vector store."""
    old_key = arb_res.superseded_key or metadata.get("supersedes") or key
    # V251 (H3): same-key zapis (rebake sop:procedure:{id}) NIE wolno kasowac wlasnego
    # hot-wektora (auto-kanibalizm), ALE falsyfikacja tego samego klucza MUSI isc
    # pelna sciezka JTMS (kontrakt v237 Doyle) — guardy != ponizej decyduja o mutacjach.
    same_key_upsert = str(old_key) == str(key)
    metadata["is_belief_revision"] = True
    metadata["superseded_key"] = old_key
    is_popperian, fulfilled_falsifier = _check_popperian_falsifier(arb_res, metadata, old_key, existing_items)
    backup_old_item = _supersede_old_item_kv(write_path, old_key, key, existing_items, is_popperian, fulfilled_falsifier)
    _wire_supersede_graph_and_popperian(write_path, key, old_key, confidence, session_id, is_popperian, fulfilled_falsifier, metadata)
    if not same_key_upsert:
        write_path.hot_buffer.purge(old_key)
    if str(old_key) != str(key) and hasattr(write_path.hot_buffer, "mark_superseded"):
        write_path.hot_buffer.mark_superseded(str(old_key))
    if str(old_key) != str(key):
        _purge_old_key_vector(write_path, old_key, metadata)
    cascaded_keys = propagate_jtms_invalidation(write_path=write_path, defeated_key=str(old_key), is_popperian=is_popperian, max_cascade_depth=3)
    metadata["jtms_cascaded_keys"] = cascaded_keys
    get_telemetry_sink().log_conflict(old_key=str(old_key), new_key=str(key), resolution=EpistemicStatus.SUPERSEDED.value, details=f"purged hot_buffer & vector point | jtms_cascaded={len(cascaded_keys)}")
    return backup_old_item, old_key

