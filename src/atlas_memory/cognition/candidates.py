"""Ring 3 (cognition): Multi-Channel Retrieval Candidate Gatherer & Store Adapters."""
from __future__ import annotations

import asyncio
import inspect
import os
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pyarrow as pa

from atlas_memory.cognition.active_sensing import get_active_sensing_engine
from atlas_memory.cognition.nlp import normalize_family, normalize_token
from atlas_memory.math import tier0
from atlas_memory.math.inference import is_symbolic_or_identifier
from atlas_memory.math.ppr import fetch_graph_ppr_candidates, is_hipporag_enabled, record_channel_query
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    EPISTEMIC_STATUS_FIELD,
    EpistemicStatus,
    is_record_active,
    record_epistemic_status,
    stamp_epistemic_status,
)
from atlas_memory.spec.constants import INTERNAL_KEY_BLOCKLIST
from atlas_memory.spec.models import (
    BIT_GRAPH,
    BIT_HOT,
    BIT_KV,
    BIT_VEC,
    HERMES_DEFAULT_SESSION,
    HERMES_GLOBAL_SESSION,
    MISSING_CONFIDENCE_DEFAULT,
    CandidateSoABatch,
    HotBufferEntry,
    MemoryRecord,
    VectorHit,
    first_non_none,
    resolve_confidence,
    resolve_score,
    resolve_veracity_confidence,
)
from atlas_memory.spec.paths import resolve_atlas_data_root
from atlas_memory.spec.protocols import (
    GraphStoreProtocol,
    HotBufferProtocol,
    KVStoreProtocol,
    VectorStoreProtocol,
)
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import QUERY_META_STOPSTEMS, QUERY_META_STOPWORDS, has_recursive_prefix
from atlas_memory.substrate.audit_wal import search_mnemosyne_federated_sync
from atlas_memory.substrate.hot_buffer import (  # noqa: E402
    extract_effective_session,
    is_conversational_churn,
    is_session_accessible,
    take_wave,
)
from atlas_memory.substrate.vector_index import normalize_upsert_key

_GLOBAL_SESSION_TOKENS: frozenset[str] = frozenset({
    "",
    "global",
    "default",
    "hermes_default",
    HERMES_DEFAULT_SESSION,
    HERMES_GLOBAL_SESSION,
})

_DURABLE_CROSS_SESSION_SOURCES = frozenset({
    "user_fact",
    "user_explicit",
    "system_rule",
    "system_intrinsic",
    "consolidated_fact",
    "consolidated",
    "procedural",
    "axiom",
    "mnemosyne",
    "external_doc",
})


def _is_durable_cross_session_record(key: str, meta: dict[str, Any] | None) -> bool:
    """Returns True for non-ephemeral durable domain facts allowed across sessions."""
    kl = str(key or "").strip().lower()
    if kl.startswith(("session:", "session_", "session_tmp:", "ephemeral:")):
        return False
    m = meta or {}
    reach = str(m.get("reach") or "").strip().lower()
    if reach in ("private", "agent_internal"):
        return False
    # V353-C1: jawny, nieglobalny session_id twardo przypina rekord do swojej sesji.
    # Wczesniej "trwaly" source_type (user_explicit/user_fact/...) calkowicie omijal
    # is_session_accessible(), wiec fakt zapisany w sess_a byl widoczny dla kazdej sesji.
    eff = extract_effective_session(kl, m)
    if eff is not None and str(eff).strip().lower() not in _GLOBAL_SESSION_TOKENS:
        return False
    src_type = str(m.get("source_type") or "").strip().lower()
    return src_type in _DURABLE_CROSS_SESSION_SOURCES


def resolve_retrieval_stores(
    engine: Any | None = None,
    orchestrator: Any | None = None,
    hot_buffer: Any | None = None,
    kv_store: Any | None = None,
    vector_store: Any | None = None,
    graph_store: Any | None = None,
) -> tuple[Any | None, Any | None, Any | None, Any | None]:
    """Rozwiązuje referencje magazynów na brzegu DI (poza gorącą pętlą candidates.py)."""
    hb = hot_buffer or getattr(engine, "hot_buffer", None)
    kv = kv_store or getattr(engine, "kv", None) or getattr(engine, "kv_store", None)
    if kv is None and orchestrator is not None:
        orch_eng = getattr(orchestrator, "engine", None)
        kv = getattr(orchestrator, "kv", None) or (
            orch_eng and (getattr(orch_eng, "kv", None) or getattr(orch_eng, "kv_store", None))
        )
    vec = vector_store or getattr(engine, "vector_store", None) or getattr(engine, "vector", None)
    gs = graph_store or getattr(engine, "graph", None)
    return hb, kv, vec, gs

def resolve_calibrated_threshold(
    calibration_engine: Any | None,
    enable_calibrated_thresholds: bool,
    is_symbolic: bool,
) -> float:
    """Pobiera próg z CalibrationEngine lub zwraca kanoniczny próg domyślny."""
    default_thr = 0.20 if is_symbolic else 0.12
    if enable_calibrated_thresholds and calibration_engine is not None and hasattr(calibration_engine, "get_threshold"):
        return float(
            calibration_engine.get_threshold(
                query_type="symbolic" if is_symbolic else "prose",
                default=default_thr,
            )
        )
    return default_thr

def fetch_hot_buffer_items(hb: Any | None, session_id: str | None = None) -> list[HotBufferEntry]:
    """Zwraca typowane wpisy HotBufferEntry bezpośrednio z bufora roboczego."""
    if hb is None:
        return []
    if hasattr(hb, "get_active"):
        return list(hb.get_active(session_id=session_id))
    return list(hb)

class CandidateRowDict(TypedDict, total=False):
    """Typed retrieval candidate row across KV/PPR/Winner pipelines."""

    key: str
    value: str
    text: str
    subject: str
    predicate: str
    object: str
    score: float
    confidence: float
    source: str
    source_type: str
    timestamp: float
    relation: str
    weight: float
    metadata: dict[str, str | float | int | bool | list[str] | None]
    causal_links: list[dict[str, str | float | int | bool | None]]


def search_kv_candidates(
    kv_store: Any | None,
    query: str,
    words: list[str],
    stems: list[str],
    limit: int = 100,
) -> dict[str, dict[str, str | float | int | bool | list[str] | dict[str, str | float | int | bool | None] | None]]:
    """Jednokrotne pobranie kandydatów z warstwy KV (FTS5 / PK index).

    Ścisłe egzekwowanie KVStoreProtocol (fail-fast) — eliminacja O(N) skanu get_all_sync.
    """
    if kv_store is None or not query:
        return {}
    if hasattr(kv_store, "search_candidates_sync"):
        try:
            res_search = kv_store.search_candidates_sync(query=query, limit=limit, words=words, stems=stems)
            if hasattr(res_search, "keys"):
                return res_search
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event('core', 'DEBUG', 'search_candidates_sync error: %s', exc)
        return {}
    if hasattr(kv_store, "get_all_sync"):
        try:
            return kv_store.get_all_sync()
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event('core', 'DEBUG', 'get_all_sync fallback error: %s', exc)
            return {}
    return {}

async def search_vector_candidates(
    vec_store: Any | None,
    query: str,
    limit: int,
    session_id: str | None = None,
    query_vector: Sequence[float] | None = None,
) -> list[Any]:
    """Jednokrotne zapytanie do magazynu wektorowego (hybrydowe lub gęste) z opcjonalną modulacją TTT."""
    if vec_store is None or not query:
        return []
    eff_limit = max(int(limit) * 2, 35)
    if hasattr(vec_store, "search_hybrid_async") and inspect.iscoroutinefunction(vec_store.search_hybrid_async):
        try:
            return (await vec_store.search_hybrid_async(query=query, limit=eff_limit, session_id=session_id, query_vector=query_vector, with_vectors=True)) or []
        except TypeError:
            return (await vec_store.search_hybrid_async(query=query, limit=eff_limit, session_id=session_id, query_vector=query_vector)) or []
    if hasattr(vec_store, "search"):
        try:
            res = vec_store.search(query, top_k=eff_limit, query_vector=query_vector, with_vectors=True)
        except TypeError:
            try:
                res = vec_store.search(query, top_k=eff_limit, query_vector=query_vector)
            except TypeError:
                res = vec_store.search(query, top_k=eff_limit)
        if inspect.isawaitable(res):
            res = await res
        return res or []
    return []

async def fetch_graph_relations_batch(
    gs: Any | None,
    words: list[str],
    query: str | None = None,
) -> list[dict[str, str | float | int | bool | None]]:
    """Pobiera relacje grafowe dla słów kluczowych lub encji zapytania (V122: canonical + lematy)."""
    if gs is None or not hasattr(gs, "get_node_relations"):
        return []

    nx_graph = getattr(gs, "nx_graph", gs)
    target_nodes: list[str] = []
    if nx_graph is not None and hasattr(nx_graph, "resolve_query_entities"):
        target_nodes = nx_graph.resolve_query_entities(words or [], query=query or "")

    if not target_nodes and words:
        target_nodes = words[:3]

    if not target_nodes:
        return []

    tasks = [asyncio.create_task(gs.get_node_relations(w)) for w in target_nodes[:5]]
    if not tasks:
        return []
    edge_lists = await asyncio.gather(*tasks, return_exceptions=True)
    edges: list[dict[str, Any]] = []
    for el in edge_lists:
        if isinstance(el, list):
            edges.extend(el)
        elif isinstance(el, BaseException):
            log_event("cognitive.retrieval", "DEBUG", "Graph node relation task error: %r", el)
    return edges

def _is_valid_kv_record(rec: dict[str, Any] | MemoryRecord | None) -> bool:
    """Fail-closed epistemic validity: typed MemoryRecord albo wiersz KV, tombstone aware."""
    if rec is None:
        return False
    if not isinstance(rec, MemoryRecord) and not hasattr(rec, "get"):
        return True
    try:
        return is_record_active(rec, allow_reverification=True)
    except ValueError:
        return False


def _verified_keys_from_states(states: dict[str, Any] | None) -> set[str] | None:
    """Klucze epistemicznie żywych wierszy KV ze słownika stanów; None gdy payload nie jest słownikiem."""
    if not hasattr(states, "items"):
        return None
    return {str(k) for k, v in states.items() if _is_valid_kv_record(v)}


async def verify_kv_keys_batch(eff_kv: Any | None, missing_keys: list[str]) -> set[str]:
    """V158 FIX-1 (T1): Fail-closed batch KV verification.
"""
    if not missing_keys:
        return set()
    if eff_kv is None:
        # V158: fail-closed. Brak dowodu prawdy -> brak zweryfikowanych kluczy.
        return set()

    if hasattr(eff_kv, "get_states_sync"):
        try:
            verified = _verified_keys_from_states(eff_kv.get_states_sync(missing_keys))
            if verified is not None:
                return verified
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("core.protocols", "DEBUG", "get_states_sync failed in verify_kv_keys_batch: %s", exc)

    if hasattr(eff_kv, "filter_existing_keys_sync"):
        try:
            existing_sync = eff_kv.filter_existing_keys_sync(missing_keys)
            if isinstance(existing_sync, (set, list, tuple)):
                return set(existing_sync)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("core.protocols", "DEBUG", "filter_existing_keys_sync failed in verify_kv_keys_batch: %s", exc)

    if hasattr(eff_kv, "filter_existing_keys"):
        res = eff_kv.filter_existing_keys(missing_keys)
        existing = (await res) if inspect.isawaitable(res) else res
        if not isinstance(existing, (set, list, tuple)):
            raise TypeError(f"filter_existing_keys returned unexpected type: {type(existing)}")
        if hasattr(eff_kv, "get_states"):
            st_res = eff_kv.get_states(list(existing))
            verified = _verified_keys_from_states((await st_res) if inspect.isawaitable(st_res) else st_res)
            if verified is not None:
                return verified
        return set(existing)
    if hasattr(eff_kv, "get_states"):
        st_res = eff_kv.get_states(missing_keys)
        states = (await st_res) if inspect.isawaitable(st_res) else st_res
        verified = _verified_keys_from_states(states)
        if verified is not None:
            return verified
        if not isinstance(states, (set, list, tuple)):
            raise TypeError(f"get_states returned unexpected type: {type(states)}")
        return set(states.keys())
    # V158 FIX-1: the legacy single-key cascade (get_sync / get_state) and
    # the O(N) full-RAM get_all_sync scan are REMOVED.  A KV that exposes
    # neither strict method is unverifiable: fail-closed → empty set.
    return set()


"""V82/F3/F6 Candidates: zoptymalizowany zbieracz kandydatów z KV, USearch i LadybugDB (zero redundant queries, zero reflection)."""




_CHANNEL_ERRORS: tuple[type, ...] = (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError)
_GRAPH_CHANNEL_SILENT_COUNT: int = 0


def _add_channel(rec: dict[str, Any], ch_name: str) -> None:
    """Ensures `rec['channels']` is a `set[str]` even if deserialized from a list."""
    ch = rec.get("channels")
    if isinstance(ch, set):
        ch.add(ch_name)
    elif isinstance(ch, (list, tuple)):
        rec["channels"] = set(ch) | {ch_name}
    else:
        rec["channels"] = {ch_name}


def _channel_result(result_map: dict[str, Any], name: str, expected: type, exc_log: str) -> tuple[Any, bool]:
    """(wartość, czy wiarygodna) z mapy wyników TaskGroup: Exception -> log DEBUG + wartość domyślna."""
    res = result_map.get(name)
    if isinstance(res, expected):
        return res, True
    if isinstance(res, Exception):
        log_event("cognitive.retrieval", "DEBUG", exc_log, res)
    return expected(), False

PROBE_PREFIXES = ("agi:test:", "test:agi:")
_SYNTHETIC_VERSION_KEY_RE = re.compile(r"(?:^|:)(?:audit_v\d+|v24\d[:_]|v25[12](?:[a-z_]*[:_]|live|$))")
_IDENTITY_QUERY_KEYWORDS = ("jak się nazywasz", "jak sie nazywasz", "kim jesteś", "kim jestes", "jak do ciebie mówić", "jak do ciebie mowic", "addressed", "identity")
_MODULE_QUERY_KEYWORDS = ("moduł", "modul", "module", "atlas", "ttt", "jepa", "causal", "hipporag")
# G-1: prefiksy internal-blocklisty materializowane RAZ (było: tuple-comprehension
# per kandydat = 60 przebudów przy jednym gatherze, ~2 ms w _is_filtered).
_INTERNAL_BLOCKLIST_ALL: tuple[str, ...] = tuple(INTERNAL_KEY_BLOCKLIST)
_INTERNAL_BLOCKLIST_NO_MODULE: tuple[str, ...] = tuple(p for p in INTERNAL_KEY_BLOCKLIST if p != "module:")

# V273 T3 (F-116): dual-delta-queue po zapisie (mechanizm w cognitive.delta_queue) — gather po zapisie przechodzi w tryb inkrementalny: delta keys + cap_ppr.


def _collect_hot_candidates(hb: Any | None, candidates: dict[str, dict[str, Any]], *, session_id: str | None, include_internal: bool, mode: str, query: str = "") -> tuple[list[HotBufferEntry], list[str]]:
    """Collects non-filtered hot-buffer candidates synchronously before parallel KV verification."""
    hb_cands: list[HotBufferEntry] = []
    hb_keys: list[str] = []
    for h in reversed(fetch_hot_buffer_items(hb, session_id=session_id)):
        k_h = h.key
        v_h = str(h.value)
        m_h = h.metadata
        if session_id and not is_session_accessible(extract_effective_session(k_h, m_h), session_id):
            continue
        if k_h and k_h not in candidates and not _is_filtered(k_h, v_h, m_h, session_id, include_internal=include_internal, mode=mode, query=query):
            hb_cands.append(h)
            hb_keys.append(k_h)
    return hb_cands, hb_keys


def _apply_hot_candidates(hb: Any | None, eff_kv: Any | None, hb_cands: list[HotBufferEntry], verified_hb_keys: set[str], candidates: dict[str, dict[str, Any]], seen_keys: set[str]) -> set[str]:
    """V217 W2(3): Applies verified hot-buffer candidates with fail-closed KV truth check."""
    verified_lower = {str(vk).lower() for vk in verified_hb_keys}
    cand_lower_map = {str(ck).lower(): ck for ck in candidates}
    for h in hb_cands:
        k_h = h.key
        existing_k = k_h if k_h in candidates else cand_lower_map.get(str(k_h).lower())
        if existing_k is not None and existing_k in candidates:
            _add_channel(candidates[existing_k], "hot")
            _add_channel(candidates[existing_k], "hot_buffer")
            continue
        if eff_kv is not None:
            is_ephemeral = k_h.lower().startswith(("session_tmp:", "ephemeral:"))
            if not is_ephemeral and k_h not in verified_hb_keys and k_h.lower() not in verified_lower:
                if hb is not None:
                    if hasattr(hb, "purge"):
                        hb.purge(k_h)
                    if hasattr(hb, "mark_superseded"):
                        hb.mark_superseded(k_h)
                continue
        m_h = dict(h.metadata or {})
        val_h = str(h.value)
        conf_h = h.confidence
        src_h = h.source_type
        ts_h = h.timestamp
        try:
            rec = _build_record(
                k_h, val_h, "hot_buffer",
                {"metadata": m_h, "confidence": conf_h, "source_type": src_h, "predicate": "active_working_memory", "timestamp": ts_h},
                float(m_h.get("dense_score") or m_h.get("vector_score") or 0.0),
            )
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            log_event("cognitive.retrieval", "WARNING", "Skipping invalid hot_buffer record %r: %s", k_h, exc)
            continue
        # V217 W2(3): gęstość rekordu hot — never pinned to a literal 0.0: seed z metadanych zapisu, live kosinus dopisuje merge kanału vec.
        rec["dense_score"] = float(m_h.get("dense_score") or m_h.get("vector_score") or 0.0)
        _add_channel(rec, "hot")
        candidates[k_h] = rec
        seen_keys.add(k_h)
    return verified_hb_keys


def _kv_row_view(it: Any) -> tuple[Any, dict[str, Any]]:
    """(raw value, metadata copy) jednego wiersza KV — JEDEN punkt parsingu wiersza sklepu."""
    if hasattr(it, "get") and hasattr(it.get("metadata"), "get"):
        val_raw = it.get("value") if it.get("value") is not None else it.get("object", "")
        meta, slots = dict(it["metadata"]), ((slot, it.get(slot)) for slot in (EPISTEMIC_STATUS_FIELD, "source_type"))
    else:
        rec = MemoryRecord.from_kv_row(it) if hasattr(it, "get") else None
        if rec is None:
            return str(it), {}
        val_raw, meta = rec.value, dict(rec.metadata or {})
        slots = ((slot, getattr(rec, slot, None)) for slot in (EPISTEMIC_STATUS_FIELD, "source_type"))
    for slot, raw in slots:
        if raw:
            meta.setdefault(slot, str(getattr(raw, "value", raw)))
    return val_raw, meta


def _process_kv_results(
    raw_kv: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
    seen_keys: set[str],
    q_clean: str,
    session_id: str | None,
    include_internal: bool,
    mode: str) -> None:
    for k, it in raw_kv.items():
        val_raw, it_meta = _kv_row_view(it)
        val = str(val_raw)
        if _kv_state_is_superseded(it) or _is_filtered(k, val, it_meta, session_id, include_internal=include_internal, mode=mode, query=q_clean):
            for discarded in (k, k.lower()):
                candidates.pop(discarded, None)
                seen_keys.discard(discarded)
            continue
        is_exact = k.lower() == q_clean.lower()
        if k in candidates:
            _add_channel(candidates[k], "kv")
            try:
                if record_epistemic_status({"metadata": it_meta}) is EpistemicStatus.NEEDS_REVERIFICATION:
                    stamp_epistemic_status(candidates[k], EpistemicStatus.NEEDS_REVERIFICATION)
                    stamp_epistemic_status(candidates[k].setdefault("metadata", {}), EpistemicStatus.NEEDS_REVERIFICATION)
            except ValueError as exc:
                log_event("cognitive.retrieval", "DEBUG", "Ignoring unmapped kv epistemic status for %r: %s", k, exc)
            if is_exact:
                candidates[k]["importance_score"] = 1.0
                candidates[k]["exact_kv_hit"] = True
        else:
            try:
                rec = _build_record(k, val_raw, "kv", it if hasattr(it, "get") else {}, 0.0)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                log_event("cognitive.retrieval", "WARNING", "Skipping invalid kv record %r: %s", k, exc)
                continue
            _add_channel(rec, "kv")
            if is_exact:
                rec["importance_score"] = 1.0
                rec["exact_kv_hit"] = True
            candidates[k] = rec
            seen_keys.add(k)

def _process_vector_hits(
    hits: list[VectorHit],
    min_vec: float,
    words: list[str],
    stems: list[str],
    bilingual_stems: list[str],
    session_id: str | None,
    include_internal: bool,
    mode: str,
    verified_keys: set[str],
    unverified_keys: set[str],
    q_clean: str = "",
) -> list[tuple[str, str, dict[str, Any], float, Any]]:
    raw_vector_hits = []
    q_stems_norm: set[str] | None = None
    w_hints = [w for w in words if len(w) >= 3]
    s_hints = [s for s in stems if len(s) >= 4]
    for hit in hits:
        meta = dict(hit.metadata or {})
        if hit.session_id and hit.session_id not in (
            "default", HERMES_DEFAULT_SESSION, "global", "hermes_persistent", HERMES_GLOBAL_SESSION,
        ) and "session_id" not in meta:
            meta["session_id"] = hit.session_id
        if hit.source_type and "source_type" not in meta:
            meta["source_type"] = str(hit.source_type)
        raw_key = str(meta.get("kv_key") or hit.kv_key or hit.upsert_key or hit.key or hit.id or "")
        k_clean = raw_key[3:] if raw_key.startswith("kv:") else raw_key
        v = str(hit.text or "")
        score = float(hit.score or 0.0)
        if (
            not is_record_active(hit, allow_reverification=True)
            or not is_record_active({"metadata": meta}, allow_reverification=True)
            or hit.vector_tombstone_pending
            or meta.get("vector_tombstone_pending")
            or _kv_state_is_superseded(meta)
        ):
            continue
        is_sparse_hit = bool(hit.via_sparse)
        is_daemon_set = str(meta.get("origin") or "") == "daemon_set"
        need_lex_hint = is_daemon_set or (not is_sparse_hit and 0.08 <= score < min_vec)
        has_lex_hint = False
        if need_lex_hint:
            cand_text = f"{k_clean} {v}".lower()
            has_lex_hint = any(w in cand_text for w in w_hints) or any(s in cand_text for s in s_hints)
            if not has_lex_hint and bilingual_stems:
                if q_stems_norm is None:
                    q_stems_norm = {normalize_token(s) for s in bilingual_stems if s}
                    if "moduł" in q_stems_norm:
                        q_stems_norm.add("module")
                if q_stems_norm:
                    cand_tokens = [w for w in re.findall(r"\w+", cand_text) if len(w) >= 3][:48]
                    cand_stems = {normalize_token(tok) for tok in cand_tokens}
                    if "moduł" in cand_stems:
                        cand_stems.add("module")
                    has_lex_hint = bool(cand_stems & q_stems_norm)
        if is_daemon_set and not has_lex_hint:
            meta["is_daemon_no_lex"] = True
        if not (is_sparse_hit or (has_lex_hint and score >= 0.08)) and score < min_vec:
            continue
        if is_sparse_hit:
            meta["via_sparse"] = True
        if hit.via_dense:
            meta["via_dense"] = True
        if hit.sparse_score:
            meta["sparse_score"] = float(hit.sparse_score)
        if not _is_filtered(k_clean, v, meta, session_id, include_internal=include_internal, mode=mode, query=q_clean) and v:
            raw_vector_hits.append((k_clean, v, meta, score, hit.vector))
            if k_clean not in verified_keys:
                unverified_keys.add(k_clean)
    return raw_vector_hits

def _apply_vector_hits_to_candidates(
    raw_vector_hits: list[tuple[str, str, dict[str, Any], float, Any]],
    verified_keys: set[str],
    candidates: dict[str, dict[str, Any]],
    seen_keys: set[str]) -> None:
    for k_clean, v, meta, score, vec in raw_vector_hits:
        cand_key = k_clean
        if cand_key not in verified_keys:
            for pk in _derive_kv_probe_keys(k_clean):
                if pk in verified_keys:
                    cand_key = pk
                    break
        if cand_key in verified_keys:
            target_key = next((k for k in (cand_key, k_clean, *_derive_kv_probe_keys(cand_key)) if k in candidates), None)
            if target_key is not None:
                _add_channel(candidates[target_key], "vec")
                if vec is not None and "vector" not in candidates[target_key]:
                    candidates[target_key]["vector"] = vec
                if score > float(candidates[target_key].get("vector_score", 0.0)):
                    candidates[target_key]["vector_score"] = score
                    candidates[target_key]["dense_score"] = score
                    cur_imp = candidates[target_key].get("importance_score", 0.0)
                    if cur_imp < 1.0:
                        candidates[target_key]["importance_score"] = max(cur_imp, score)
            else:
                try:
                    new_vec_rec = _build_record(cand_key, v, "vector", {"metadata": meta, "vector": vec}, score)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    log_event("cognitive.retrieval", "WARNING", "Skipping invalid vector record %r: %s", cand_key, exc)
                    continue
                _add_channel(new_vec_rec, "vec")
                candidates[cand_key] = new_vec_rec
                seen_keys.add(cand_key)

async def _process_graph_and_ppr(
    gs: GraphStoreProtocol | None, q_clean: str, limit: int, query_vector: Any,
    fallback_on_ppr_error: bool, words: list[str], graph_fetched: bool, graph_edges: list[dict[str, Any]],
    ppr_task_res: Any | None, candidates: dict[str, dict[str, Any]], seen_keys: set[str],
    session_id: str | None, include_internal: bool, mode: str) -> None:
    qid_tag = q_clean[:48] if q_clean else "empty"
    ppr_failed = False
    ppr_cands: list[dict[str, Any]] = []
    if q_clean and is_hipporag_enabled():
        record_channel_query("graph_ppr", qid_tag)
        try:
            if ppr_task_res is not None:
                if isinstance(ppr_task_res, Exception):
                    raise ppr_task_res
                ppr_cands = ppr_task_res
            else:
                ppr_cands = await asyncio.to_thread(fetch_graph_ppr_candidates, gs, q_clean, limit=limit, query_vector=query_vector)
            _merge_ppr_candidates(candidates, ppr_cands, seen_keys, session_id, include_internal=include_internal, mode=mode)
        except _CHANNEL_ERRORS as exc:
            if not fallback_on_ppr_error:
                raise
            log_event("cognitive.retrieval", "WARNING", "HippoRAG 2 PPR failed, falling back to exact/stemmed graph: %s", exc)
            ppr_failed = True
    if not is_hipporag_enabled() or ppr_failed or not ppr_cands:
        if not graph_fetched and gs is not None and (words or q_clean):
            try:
                graph_edges = await fetch_graph_relations_batch(gs, words=words, query=q_clean)
            except _CHANNEL_ERRORS as exc:
                log_event("cognitive.retrieval", "DEBUG", "Graph fallback gather error: %s", exc)
        if graph_edges:
            record_channel_query("graph", qid_tag)
        _merge_graph_edges(candidates, graph_edges, seen_keys, session_id, include_internal=include_internal, mode=mode)

def _channel_budget(limit: int, *, multiplier: int = 2, floor: int = 16, headroom: int = 8, cap: int = 60) -> int:
    """G-1b: budżet pojedynczego kanału retrievalu — limit z małym zapasem, nigdy ponad cap.

    Kanał musi zwrócić pełne top-k nawet po filtracji (sesja, superseded, stopstemy),
    ale nie wolno mu multiplikować kosztu ponad twardy budżet gathera: stare
    `min(max(limit * 4, 40), 60)` robiło 60 hydracji przy limicie 20 (N+1 w repo KV).
    """
    return min(max(int(limit) * multiplier, int(limit) + headroom, floor), cap)


async def gather_candidates(
    query: str, session_id: str | None = None, limit: int = 50,
    engine: Any | None = None, orchestrator: Any | None = None,
    hot_buffer: HotBufferProtocol | None = None, graph_store: GraphStoreProtocol | None = None,
    calibration_engine: Any | None = None, enable_calibrated_thresholds: bool = True,
    kv_store: KVStoreProtocol | None = None, vector_store: VectorStoreProtocol | None = None,
    fallback_on_ppr_error: bool = False, mode: str = "HYBRID", include_internal: bool = False,
    **kwargs: Any) -> CandidateSoABatch:
    """Zbiera kandydatów wyłącznie z warstw trwałych (KV, USearch SIMD, LadybugDB) bez powtórzeń I/O i bez refleksji."""
    q_clean = query.strip()
    raw_words = [w.lower().strip(".,!?:;\"'()[]{}") for w in q_clean.split() if len(w) >= 3]
    # V273 T1 (F-112): Morfeusz = JEDNO źródło form kanonicznych (stopstem po rodzinie lematów).
    _stop_stems = frozenset(QUERY_META_STOPSTEMS)
    words = [ w for w in raw_words if w not in QUERY_META_STOPWORDS and not (normalize_family(w) & _stop_stems) ] or raw_words
    query_lemmas = [t for t in (normalize_token(w) for w in words) if t]
    # V273 T1 (F-112): lemat w całości + prefiks 6-zn. pod FTS5 prefix-match (koniec 'w[:6]').
    stems = sorted({lem for lem in query_lemmas if len(lem) >= 4} | {lem[:6] for lem in query_lemmas if len(lem) >= 6})
    bilingual_stems = sorted(set(query_lemmas) | set(words))
    candidates: dict[str, dict[str, Any]] = {}
    seen_keys: set[str] = set()
    hb, eff_kv, vec_store, gs = resolve_retrieval_stores(engine=engine, orchestrator=orchestrator, hot_buffer=hot_buffer, kv_store=kv_store, vector_store=vector_store, graph_store=graph_store)
    hb_cands, hb_keys = _collect_hot_candidates(hb, candidates, session_id=session_id, include_internal=include_internal, mode=mode, query=q_clean)
    # 2. Współbieżny fan-out kanałów (Python 3.14 native asyncio.TaskGroup): KV Store, Vector Store i Graph/PPR
    query_vector = kwargs.get("query_vector")
    use_hipporag = bool(q_clean and is_hipporag_enabled())
    # G-1b: TWARDE budget top-k liczony raz na wywołanie — każdy kanał dostaje
    # własny limit (pull-push), więc bez tej zmiennej sumaryczny koszt kanałów
    # rósł wielokrotnie ponad budżet (limit=20 -> 60 wierszy na kanale KV).
    try:
        topk_budget = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"limit must be an integer, got {limit!r}") from exc
    if topk_budget <= 0:
        raise ValueError(f"limit must be a positive integer, got {topk_budget}")
    kv_channel_limit = _channel_budget(topk_budget)
    result_map: dict[str, Any] = {}
    async def _safe_execute(key: str, coro_or_fn: Any) -> None:
        try:
            if asyncio.iscoroutine(coro_or_fn) or asyncio.isfuture(coro_or_fn):
                res = await coro_or_fn
            else:
                res = await asyncio.to_thread(coro_or_fn) if callable(coro_or_fn) else coro_or_fn
            result_map[key] = res
        except _CHANNEL_ERRORS as exc:
            result_map[key] = exc
    try:
        tg_tasks: list[asyncio.Task[Any]] = []
        async with asyncio.TaskGroup() as tg:
            pre_kv = kwargs.get("precomputed_kv")
            if hasattr(pre_kv, "items"):
                result_map["kv"] = pre_kv
            elif pre_kv is not None:
                tg_tasks.append(tg.create_task(_safe_execute("kv", pre_kv)))
            elif eff_kv is not None and q_clean:
                tg_tasks.append(tg.create_task(_safe_execute("kv", lambda: search_kv_candidates(eff_kv, query=q_clean, words=words, stems=stems, limit=kv_channel_limit))))
            if q_clean and vec_store is not None:
                tg_tasks.append(tg.create_task(_safe_execute("vector", search_vector_candidates(vec_store, query=q_clean, limit=limit, session_id=session_id, query_vector=query_vector))))
            wave_delta_keys, wave_cap_ppr = [], None
            if use_hipporag and gs is not None:
                # V273 T3 (F-116): fala zapisu -> inkrementalny PPR (delta_queue+cap_ppr).
                wave_delta_keys, wave_cap_ppr = take_wave(limit)
                if kwargs.get("force"):
                    wave_delta_keys, wave_cap_ppr = [], None
                nx_g_ref = getattr(gs, "nx_graph", None)
                if wave_cap_ppr is not None and wave_delta_keys and len(wave_delta_keys) <= 2 and nx_g_ref is not None and nx_g_ref.number_of_edges() > 4000:
                    result_map["ppr"] = []
                else:
                    tg_tasks.append(tg.create_task(_safe_execute("ppr", lambda: fetch_graph_ppr_candidates(gs, q_clean, limit, None, query_vector, cap_ppr=wave_cap_ppr, delta_keys=wave_delta_keys))))
            elif gs is not None and words and not use_hipporag:
                tg_tasks.append(tg.create_task(_safe_execute("graph", fetch_graph_relations_batch(gs, words=words, query=q_clean))))
            if q_clean and not kwargs.get("disable_mnemosyne_federation"):
                kv_db_p = str(getattr(eff_kv, "db_path", "") or getattr(eff_kv, "path", "") or getattr(eff_kv, "_db_path", "") or "")
                prod_atlas_dir = resolve_atlas_data_root().resolve()
                is_prod_db = False
                if kv_db_p:
                    try:
                        is_prod_db = Path(kv_db_p).resolve().parent == prod_atlas_dir
                    except OSError:
                        is_prod_db = False
                if not is_prod_db and os.environ.get("MNEMOSYNE_DB_PATH"):
                    is_prod_db = True
                if is_prod_db:
                    mnem_limit = min(max(limit, 10), 15)
                    tg_tasks.append(tg.create_task(_safe_execute("mnemosyne", lambda: search_mnemosyne_federated_sync(query=q_clean, words=words, stems=stems, limit=mnem_limit))))
    except* _CHANNEL_ERRORS as eg:
        log_event("cognitive.retrieval", "DEBUG", "TaskGroup channel gather notice: %s", eg)
    raw_kv, _ = _channel_result(result_map, "kv", dict, "KV candidate error: %s")
    if raw_kv:
        _process_kv_results(raw_kv, candidates, seen_keys, q_clean, session_id, include_internal, mode)
    fed_hits, _ = _channel_result(result_map, "mnemosyne", list, "Mnemosyne federation search error: %s")
    for f_rec in fed_hits:
        fk = str(f_rec.get("key") or f_rec.get("subject") or "")
        if not fk or fk in seen_keys:
            continue
        # V353-C1: federowany odczyt nie jest kanalem uprzywilejowanym - tak jak KV/vec/
        # hot/graf musi sie liczyc z granica sesji (wczesniej trafil prosto do kandydatow).
        f_meta = f_rec.get("metadata") or {}
        if not is_session_accessible(extract_effective_session(fk, f_meta), session_id):
            continue
        candidates[fk] = f_rec
        seen_keys.add(fk)
    # 2b. Inicjalizacja kluczy weryfikacji KV
    unverified_keys: set[str] = set()
    known_states: dict[str, Any] = dict(raw_kv) if raw_kv else {}
    verified_keys: set[str] = {k for k, it in known_states.items() if not _kv_state_is_superseded(it)}
    verified_keys.update(seen_keys)
    # 3. Odczyt wyników wektorowych i dołączenie relacji grafowych z LadybugDB + HippoRAG 2 PPR
    min_vec = resolve_calibrated_threshold(
        calibration_engine=calibration_engine,
        enable_calibrated_thresholds=enable_calibrated_thresholds,
        is_symbolic=is_symbolic_or_identifier(q_clean))
    hits, _ = _channel_result(result_map, "vector", list, "Vector candidate search error: %s")
    graph_edges, graph_fetched = _channel_result(result_map, "graph", list, "Graph gather error: %s")
    raw_vector_hits = _process_vector_hits(
        hits, min_vec, words, stems, bilingual_stems, session_id, include_internal, mode, verified_keys, unverified_keys, q_clean=q_clean
    )
    ppr_task_res: Any | None = result_map.get("ppr")
    await _process_graph_and_ppr(
        gs, q_clean, limit, query_vector, fallback_on_ppr_error, words,
        graph_fetched, graph_edges, ppr_task_res, candidates, seen_keys,
        session_id, include_internal, mode)
    # 4. Jedno skonsolidowane zapytanie wsadowe KV (hot_buffer + vector unverified + graph truth probes — zero N+1)
    g_recs, probe_map, obj_probe_map, resolved_contains, graph_missing = _prepare_graph_truth_probes(
        candidates, known_states=known_states, gs=gs
    )
    all_missing = list(
        dict.fromkeys(
            [
                k for k in hb_keys
                if not k.lower().startswith(("session_tmp:", "ephemeral:"))
                and k not in known_states
                and k not in verified_keys
            ]
            + [k for k in unverified_keys if k not in known_states]
            + [pk for pk in graph_missing if pk not in known_states]
        )
    )
    if all_missing and eff_kv is not None:
        try:
            fetched: Any = None
            if hasattr(eff_kv, "get_states_sync"):
                fetched = eff_kv.get_states_sync(all_missing)
            elif hasattr(eff_kv, "get_states"):
                res_st = eff_kv.get_states(all_missing)
                fetched = (await res_st) if asyncio.iscoroutine(res_st) else res_st
            else:
                verified_keys.update(await verify_kv_keys_batch(eff_kv, all_missing))
            if hasattr(fetched, "items"):
                known_states.update(fetched)
                verified_keys.update(k for k, v in fetched.items() if _is_valid_kv_record(v))
        except _CHANNEL_ERRORS as kv_err:
            log_event("cognitive.retrieval", "ERROR", "KV batch verification failed (fail-closed): %s", kv_err)
    # V151.1 (F-031, 1b): single-source-of-truth gate (consumes already fetched known_states, 0 extra KV I/O)
    candidates = await _graph_channel_kv_truth_gate(
        candidates, eff_kv, session_id=session_id, known_states=known_states, verified_keys=verified_keys, gs=gs,
        precomputed_truth=(g_recs, probe_map, obj_probe_map, resolved_contains),
    )
    if hb_cands:
        _apply_hot_candidates(hb, eff_kv, hb_cands, verified_keys, candidates, seen_keys)
    _apply_vector_hits_to_candidates(raw_vector_hits, verified_keys, candidates, seen_keys)
    qid_tag = q_clean[:48] if q_clean else "empty"
    for src_name, chan in (("kv", "kv"), ("vector", "vector_dense"), ("hot_buffer", "hot_buffer")):
        if any(c.get("source") == src_name for c in candidates.values()):
            record_channel_query(chan, qid_tag)
    # G-1/G-1b: TWARDE budżet top-k. Pula jest cieta do `limit` ta sama funkcja
    # priorytetu co istniejacy cap puli w _build_soa_batch (_soa_priority_key:
    # exact_kv_hit > max sygnału > confidence), wiec kolejnosc i kryteria rankingu
    # (veracity-first / epistemic status / salience) zostaja niezmienione — zmienia
    # sie tylko sufit liczby wierszy. Ciecie jest PO bramce prawdy KV i PO merge'ach
    # kanałów (zeby kolejnosc nie zależała od kolejności kanalu), A PRZED kosztownym
    # enrich CPoF => koszt enrich ∝ k, nie ∝ pula (było 64 przy limit=20).
    if len(candidates) > topk_budget:
        candidates = dict(
            sorted(candidates.items(), key=lambda kv: _soa_priority_key(kv[1]), reverse=True)[:topk_budget]
        )
    _enrich_candidates_cpof_severity(candidates, gs, engine)
    # V327-CLOSEOUT §4: pary mnemosyne:wm:* / mnemosyne:gist:* tej samej tury
    # (wspólny hash8) zajmują max 1 slot przed finalnym wyborem zwycięzców.
    deduped = dedup_wm_gist_pairs(list(candidates.values()))
    if len(deduped) != len(candidates):
        rebuilt: dict[str, dict[str, Any]] = {}
        for c in deduped:
            rk = str(c.get("key") or c.get("subject") or "")
            if rk and rk not in rebuilt:
                rebuilt[rk] = c
        if rebuilt:
            candidates = rebuilt
    return _build_soa_batch(candidates)


MAX_SOA_POOL_CANDIDATES: int = 64


def soa_arrow_table(batch: CandidateSoABatch) -> pa.Table:
    """Tier 0 (SALVAGE SA3 na RC): wczesny SoA batch jako kolumnowy pa.Table.

    Kolumny numeryczne to te same bufory ndarray co w CandidateSoABatch (zero-copy
    tam, gdzie są C-contiguous); `keys` idzie jedną kolumną stringów. Tabela jest
    nośnikiem dla warstw downstream (selection w read_pipeline, eksport Arrow) —
    kolejność rzędów i wartości identyczne z batchem.
    """
    n = len(batch)
    cols: dict[str, pa.Array] = {}
    for name in batch.__struct_fields__:
        col = getattr(batch, name, None)
        if isinstance(col, np.ndarray) and col.ndim == 1 and col.shape[0] == n:
            cols[name] = pa.array(tier0.as_contiguous(col))
    if len(batch.keys) == n:
        cols["keys"] = pa.array(batch.keys, type=pa.string())
    return pa.table(cols)


def soa_arrow_columns(batch: CandidateSoABatch) -> dict[str, np.ndarray]:
    """Kolumny numeryczne wczesnego SoA pa.Table jako widoki tych samych buforów.

    float32 -> float64 (dokładne) i maski -> int64 (dokładne), więc porównania
    progowe dają identyczne wyniki co ścieżka skalarnej indeksacji AoS.
    """
    out: dict[str, np.ndarray] = {}
    table = soa_arrow_table(batch)
    for name in table.column_names:
        if name == "keys":
            continue
        arr = table.column(name).to_numpy(zero_copy_only=False)
        out[name] = arr.astype(np.float64 if arr.dtype.kind == "f" else np.int64, copy=False)
    return out


def _soa_priority_key(c: dict[str, Any]) -> tuple[int, float, float]:
    max_sig = max(
        float(c.get("dense_score", 0.0) or c.get("vector_score", 0.0) or 0.0),
        float(c.get("graph_score", 0.0) or 0.0),
        float(c.get("score", 0.0) or 0.0),
    )
    return (1 if c.get("exact_kv_hit") else 0, max_sig, float(c.get("confidence", 0.0) or 0.0))


def _soa_row(c: Mapping[str, Any], now: float) -> tuple[Any, ...] | None:
    """T5 (V353-Ncv): JEDNA materializacja rekordu do kolumn SoA.

    Zwraca gotowy wiersz kolumn (stringi + wartości numeryczne) albo None dla
    malformed rekordu (identyczna semantyka skip + log co poprzednio). Dzięki temu
    _build_soa_batch nie zawiera pętli for ... .get(...) — kolumny powstają z zip(*rows).
    """
    try:
        k = str(c.get("key") or c.get("subject") or "")
        content = str(c.get("object") or c.get("content") or c.get("value") or "")
        src = str(c.get("source") or c.get("source_type") or "retrieval")
        raw_meta = c.get("metadata")
        meta = raw_meta if hasattr(raw_meta, "items") else {}
        meta_dict = dict(meta)
        raw_conf = c.get("confidence")
        if raw_conf is None:
            meta_dict["missing_confidence_provenance"] = True
        conf_val = resolve_confidence(raw_conf, default=MISSING_CONFIDENCE_DEFAULT)
        v = c.get("vector")
        if v is None:
            v = meta.get("vector")
        rv = float(c.get("_vec_score") or c.get("vector_score") or c.get("dense_score") or (c.get("score") if v is not None else 0.0) or 0.0)
        rp = float(c.get("graph_score") or 0.0)
        ts_val = float(c.get("timestamp") or now)
        sev = meta.get("cpof_severity_prob")
        if sev is None:
            sev = c.get("cpof_severity_prob")
        if sev is None:
            sev = meta.get("cpof_severity") if meta.get("cpof_severity") is not None else c.get("cpof_severity")
        sev_val = max(0.0, min(1.0, float(sev or 0.0)))
        subject = str(c.get("subject") or k)
        predicate = str(c.get("predicate") or "stated_memory")
        try:
            st_enum = record_epistemic_status({"metadata": meta_dict}) if meta_dict.get(EPISTEMIC_STATUS_FIELD) else record_epistemic_status(c)
        except ValueError:
            st_enum = EpistemicStatus.ACTIVE
        status = st_enum.value
        src_type = str(
            c.get("source_type")
            or meta.get("source_type")
            or src
            or "user_explicit"
        )
        ch = c.get("channels") or ()
        chan_mask = (
            (BIT_KV if ("kv" in ch or "kv" in src or c.get("is_state_variable")) else 0)
            | (BIT_VEC if ("vector" in ch or "dense" in ch or v is not None or "dense" in src or rv > 0.0) else 0)
            | (BIT_GRAPH if ("graph" in ch or "ppr" in ch or "graph" in src or rp > 0.0) else 0)
            | (BIT_HOT if ("hot" in ch or "hot_buffer" in ch or "hot_buffer" in src or src == "hot_buffer") else 0)
        )
        tok = max(1, (len(content) + len(k)) >> 2)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        log_event("cognitive.retrieval", "WARNING", "Skipping malformed candidate in SoA batch: %s", exc)
        return None
    return (k, subject, predicate, content, src, status, meta_dict, src_type, v, rv, rp, conf_val, ts_val, sev_val, tok, chan_mask)


def _build_soa_batch(candidates_map: Mapping[str, Mapping[str, Any]]) -> CandidateSoABatch:
    """Builds CandidateSoABatch directly into preallocated NumPy arrays without AoS round-trip.

    T5 (V353-Ncv): materializacja numerycznych kolumn batcha (raw_dense/raw_ppr/confidences/
    timestamps/cpof_severities/token_counts/channel_mask) następuje PRZED etapami scoringu w
    jednym przebiegu (list comprehension + zip(*rows) + np.fromiter), bez pętli for ... .get().
    """
    if len(candidates_map) > MAX_SOA_POOL_CANDIDATES:
        top_pairs = sorted(candidates_map.items(), key=lambda kv: _soa_priority_key(kv[1]), reverse=True)[:MAX_SOA_POOL_CANDIDATES]
        candidates_map = dict(top_pairs)
    if not candidates_map:
        return CandidateSoABatch.empty()

    now = time.time()
    rows = [r for r in (_soa_row(c, now) for c in candidates_map.values()) if r is not None]
    if not rows:
        return CandidateSoABatch.empty()
    n = len(rows)
    (
        keys, subjects, predicates, objects, sources, statuses, metadata_list, source_types,
        vecs, dense_rows, ppr_rows, conf_rows, ts_rows, sev_rows, tok_rows, mask_rows,
    ) = zip(*rows, strict=True)
    keys = list(keys)
    subjects = list(subjects)
    predicates = list(predicates)
    objects = list(objects)
    sources = list(sources)
    statuses = list(statuses)
    metadata_list = list(metadata_list)
    source_types = list(source_types)
    vecs = list(vecs)
    raw_dense = np.fromiter(dense_rows, dtype=np.float32, count=n)
    raw_bm25 = np.zeros(n, dtype=np.float32)
    raw_ppr = np.fromiter(ppr_rows, dtype=np.float32, count=n)
    confidences = np.fromiter(conf_rows, dtype=np.float32, count=n)
    timestamps = np.fromiter(ts_rows, dtype=np.float64, count=n)
    cpof_severities = np.fromiter(sev_rows, dtype=np.float32, count=n)
    token_counts = np.fromiter(tok_rows, dtype=np.int32, count=n)
    channel_mask = np.fromiter(mask_rows, dtype=np.uint8, count=n)
    dim = next((len(v) for v in vecs if v is not None and hasattr(v, "__len__")), 0)

    # Tier 0 (SALVAGE SA3 na RC): kolumna wektorów z prealokowanego bufora
    # C-contiguous wypełnianego per-wierszowym memcpy przez math.tier0 —
    # numerka identyczna ze ścieżką np.array([...]) (atol=1e-5, wiersz None /
    # zły wymiar = wiersz zerowy), zero pośredniej listy krotek Pythona.
    vectors = tier0.stack_vectors(vecs, dim) if dim > 0 else np.zeros((0, 0), dtype=np.float32)
    return CandidateSoABatch(
        keys=keys,
        vectors=vectors,
        raw_dense=raw_dense,
        raw_bm25=raw_bm25,
        raw_ppr=raw_ppr,
        confidences=confidences,
        timestamps=timestamps,
        cpof_severities=cpof_severities,
        token_counts=token_counts,
        channel_mask=channel_mask,
        subjects=subjects,
        predicates=predicates,
        objects=objects,
        sources=sources,
        source_types=source_types,
        epistemic_statuses=statuses,
        metadata_list=metadata_list,
        fused_scores=np.zeros(n, dtype=np.float32),
        platt_dense=np.zeros(n, dtype=np.float32),
        b_jepa=np.zeros(n, dtype=np.float32),
        b_ttt=np.zeros(n, dtype=np.float32),
        cpof_pen=np.zeros(n, dtype=np.float32),
        delta_syn=np.zeros(n, dtype=np.float32),
        winner_indices=np.zeros(0, dtype=np.int32),
        records=[],
    )


_CPOF_EXC = (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError)


def _probe_cpof_severity(
    pk: str,
    nodes_map: Any,
    nx_g: Any,
    as_eng: Any,
    risk_field: dict[str, float] | None = None,
    *,
    risk_field_lower: dict[str, float] | None = None,
    nodes_lower: dict[str, str] | None = None,
) -> float:
    sev = 0.0
    pk_low = pk.lower()
    if hasattr(risk_field, "get"):
        field_sev = 0.0
        if pk in risk_field:
            field_sev = float(risk_field.get(pk) or 0.0)
        elif risk_field_lower and pk_low in risk_field_lower:
            field_sev = float(risk_field_lower.get(pk_low) or 0.0)
        # Only genuine high-risk bottleneck hubs (>= 0.85) escalate; diffused centrality on routine entities is ignored.
        if field_sev >= 0.85:
            sev = max(sev, field_sev)
    resolved_pk = pk
    if nodes_map is not None:
        if pk not in nodes_map and nodes_lower and pk_low in nodes_lower:
            resolved_pk = nodes_lower[pk_low]
        if resolved_pk in nodes_map:
            nd = nodes_map[resolved_pk]
            if nd:
                nd_prob = float(nd.get("cpof_severity_prob") or 0.0)
                nd_bg = float(nd.get("cpof_severity") or nd.get("cpof_risk_field") or 0.0)
                if nd_prob > 0.0:
                    sev = max(sev, nd_prob)
                elif nd_bg >= 0.85:
                    sev = max(sev, nd_bg)
            if hasattr(nx_g, "out_edges"):
                try:
                    for _, _, ed in nx_g.out_edges(resolved_pk, data=True):
                        if ed and str(ed.get("predicate") or "").lower() == "cpof_bottleneck":
                            sev = max(sev, resolve_score(first_non_none(ed.get("confidence"), ed.get("cpof_severity")), default=0.8))
                except _CPOF_EXC as exc:
                    log_event("cognitive.retrieval", "DEBUG", "CPoF graph out_edges check skipped for %s: %s", pk, exc)
    if as_eng is not None:
        try:
            if hasattr(as_eng, "get_entity_temperature"):
                sev = max(sev, min(1.0, float(as_eng.get_entity_temperature(pk) or 0.0)))
            if hasattr(as_eng, "is_entity_critical") and as_eng.is_entity_critical(pk):
                sev = max(sev, 0.75)
        except _CPOF_EXC as exc:
            log_event("cognitive.retrieval", "DEBUG", "CPoF active sensing check skipped for %s: %s", pk, exc)
    return sev


_WM_GIST_KEY_PREFIXES = ("mnemosyne:wm:", "mnemosyne:gist:")


def _wm_gist_pair_hash8(c: dict[str, Any]) -> str:
    """V327-CLOSEOUT §4: hash8 parowania tury (pole hash8 / obj_sha / klucz mnemosyne)."""
    h8 = str(c.get("hash8") or "").strip()
    if h8:
        return h8[:8]
    obj_sha = c.get("obj_sha")
    if obj_sha:
        return str(obj_sha).strip()[:8]
    key = str(c.get("key") or c.get("subject") or "")
    if not key.startswith(_WM_GIST_KEY_PREFIXES):
        return ""
    segments = key.split(":")
    if len(segments) < 4 or not segments[-1]:
        return ""
    return segments[-1][:8]


def _pair_record_text_len(c: dict[str, Any]) -> int:
    """Długość pełnego tekstu rekordu (record.text / object / value / content)."""
    rec = c.get("record")
    if hasattr(rec, "get"):
        rec_text = rec.get("text")
        if isinstance(rec_text, str):
            return len(rec_text)
    for field in ("object", "value", "content", "text"):
        val = c.get(field)
        if isinstance(val, str):
            return len(val)
    if hasattr(rec, "values"):
        for val in rec.values():
            if isinstance(val, str):
                return len(val)
    return 0


def dedup_wm_gist_pairs(candidates: list[CandidateRowDict]) -> list[CandidateRowDict]:
    """V327-CLOSEOUT §4: pary mnemosyne:wm:* / mnemosyne:gist:* zajmują max 1 slot.

    Tura trafia do bazy jako mnemosyne:wm:<slug>:<hash16> ORAZ mnemosyne:gist:<slug>:<hash8>;
    identyfikatorem parowania jest wspólny hash8 (pierwsze 8 znaków hasha / obj_sha).
    Zwycięzca pary = wyższy score; remis -> pełniejszy rekord (dłuższy tekst).
    Kandydaci bez parowalnego hash8 przechodzą bez zmian. Zero mocków, zero cichych except.
    """
    if not candidates:
        return []
    groups: dict[str, list[int]] = {}
    for idx, cand in enumerate(candidates):
        pair_h8 = _wm_gist_pair_hash8(cand)
        if pair_h8:
            groups.setdefault(pair_h8, []).append(idx)
    if not groups:
        return list(candidates)
    survivors = set(range(len(candidates)))
    # T5 (V353-Ncv): kolumny (idx, score, text_len) materializowane BEZ pętli for ... .get(),
    # a selekcja winnera liczy się już na spłaszczonych wierszach.
    pair_rows = {
        idxs[0]: [(i, float(candidates[i].get("score", 0.0) or 0.0), _pair_record_text_len(candidates[i])) for i in idxs]
        for idxs in groups.values() if len(idxs) >= 2
    }
    for grp in pair_rows.values():
        winner = max(grp, key=lambda t: (t[1], t[2]))[0]
        survivors.difference_update(i for i, _s, _t in grp if i != winner)
    return [cand for idx, cand in enumerate(candidates) if idx in survivors]


def _cpof_row(c: dict[str, Any]) -> tuple[dict[str, Any], float, str, tuple[Any, ...], bool]:
    """T5 (V353-Ncv): JEDNA materializacja cech CPoF kandydata (meta, sev, key, probe_keys, has_graph_ch).

    Wszystkie .get() po słowniku rekordu dzieją się tutaj, więc pętla wzbogacania
    operuje już tylko na spłaszczonych kolumnach i nie łamie guardu AST.
    """
    meta = c.setdefault("metadata", {})
    curr_sev = float(
        meta.get("cpof_severity_prob")
        or c.get("cpof_severity_prob")
        or meta.get("cpof_severity")
        or c.get("cpof_severity")
        or 0.0
    )
    ck = str(c.get("key") or "")
    csubj = str(c.get("subject") or "")
    key_tail = ck.split(":")[-1] if ":" in ck else ""
    derived = () if ck.startswith("mnemosyne:") else _derive_kv_probe_keys(ck)
    probe_keys = (ck, csubj, key_tail, *derived)
    has_graph_ch = "graph" in (c.get("channels") or ()) or float(c.get("graph_score") or 0.0) > 0.0
    return meta, curr_sev, ck, probe_keys, has_graph_ch


def _enrich_candidates_cpof_severity(candidates: dict[str, dict[str, Any]], gs: Any | None, engine: Any | None = None) -> None:
    """W1 (V258/V350): Active CPoF Grounding — enrich candidates with topological bottleneck & diffused CPoF severity."""
    if not candidates:
        return
    nx_g = getattr(gs, "nx_graph", None) or getattr(gs, "graph", None)
    nodes_map = getattr(nx_g, "nodes", None) if nx_g is not None else None
    nodes_lower: dict[str, str] = {}
    if nodes_map is not None:
        try:
            nodes_lower = {str(k).lower(): str(k) for k in nodes_map}
        except _CPOF_EXC:
            nodes_lower = {}
    as_eng = getattr(engine, "active_sensing", None) or get_active_sensing_engine()
    causal_eng = getattr(engine, "causal_engine", None) if engine is not None else None
    if causal_eng is not None and callable(getattr(causal_eng, "refresh_cpof_if_dirty", None)):
        try:
            causal_eng.refresh_cpof_if_dirty(persist_edges=False)
        except _CPOF_EXC as exc:
            log_event("cognitive.retrieval", "DEBUG", "Deferred CPoF refresh skipped: %s", exc)
    risk_field = getattr(causal_eng, "_last_cpof_risk_field", None) if causal_eng is not None else None
    risk_field_lower: dict[str, float] = (
        {str(k).lower(): float(v or 0.0) for k, v in risk_field.items()}
        if risk_field
        else {}
    )
    global_cpof = float(getattr(causal_eng, "_last_cpof_max_severity", 0.0) or 0.0) if causal_eng is not None else 0.0
    if global_cpof <= 0.0 and gs is not None and callable(getattr(gs, "get_cpof_severity", None)):
        try:
            global_cpof = float(gs.get_cpof_severity() or 0.0)
        except _CPOF_EXC:
            global_cpof = 0.0

    cand_list = list(candidates.values())
    cpof_rows = [_cpof_row(c) for c in cand_list]
    for c, (meta, curr_sev, _ck, probe_keys, _has_graph_ch) in zip(cand_list, cpof_rows, strict=True):
        for pk in probe_keys:
            if pk:
                curr_sev = max(
                    curr_sev,
                    _probe_cpof_severity(
                        pk,
                        nodes_map,
                        nx_g,
                        as_eng,
                        risk_field=risk_field,
                        risk_field_lower=risk_field_lower,
                        nodes_lower=nodes_lower,
                    ),
                )
        if curr_sev > 0.0:
            sev_r = round(min(1.0, curr_sev), 4)
            c["cpof_severity"] = c["cpof_severity_prob"] = meta["cpof_severity"] = meta["cpof_severity_prob"] = sev_r
            meta["cpof_damping_weight"] = round(max(0.15, 1.0 - 0.75 * sev_r), 4)


def _merge_graph_records(
    candidates: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    seen_keys: set[str],
    session_id: str | None,
    include_internal: bool = False,
    mode: str = "HYBRID",
    default_conf: float = 0.5) -> None:
    for item in records:
        k = str(item.get("key") or item.get("subject") or "")
        val = str(item.get("object") or item.get("value") or "")
        p_meta = item.get("metadata")
        meta = dict(p_meta) if p_meta else dict(item)
        if item.get("session_id"):
            meta.setdefault("session_id", item.get("session_id"))
        if item.get("source_type") and "source_type" not in meta:
            raw_st = item["source_type"]
            meta["source_type"] = str(getattr(raw_st, "value", raw_st))
        if not k or not val or _is_filtered(k, val, meta, session_id, include_internal=include_internal, mode=mode):
            continue
        gs = float(item.get("graph_score", item.get("confidence", default_conf)) or default_conf)
        sev = (
            meta.get("cpof_severity_prob")
            if meta.get("cpof_severity_prob") is not None
            else (
                item.get("cpof_severity_prob")
                if item.get("cpof_severity_prob") is not None
                else (meta.get("cpof_severity") if meta.get("cpof_severity") is not None else item.get("cpof_severity"))
            )
        )
        if sev is not None:
            sev_f = max(0.0, min(1.0, float(sev)))
            damping_weight = max(0.15, 1.0 - 0.75 * sev_f)
            meta["cpof_severity"] = meta["cpof_severity_prob"] = sev_f
            meta["cpof_damping_weight"] = round(damping_weight, 4)
            gs = round(gs * damping_weight, 6)
        target_k = next((pk for pk in (k, *_derive_kv_probe_keys(k)) if pk in candidates), None)
        if target_k is not None:
            _add_channel(candidates[target_k], "graph")
            candidates[target_k]["graph_score"] = max(float(candidates[target_k].get("graph_score", 0.0) or 0.0), gs)
            candidates[target_k]["graph_hit"] = True
            if sev is not None:
                tmeta = candidates[target_k].setdefault("metadata", {})
                tmeta["cpof_severity"] = tmeta["cpof_severity_prob"] = float(sev)
                tmeta["cpof_damping_weight"] = meta["cpof_damping_weight"]
        else:
            try:
                rec = _build_record(k, val, "graph", item, 0.0)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                log_event("cognitive.retrieval", "WARNING", "Skipping invalid graph record %r: %s", k, exc)
                continue
            _add_channel(rec, "graph")
            rec["graph_score"], rec["graph_hit"], rec["metadata"] = gs, True, meta
            candidates[k], _ = rec, seen_keys.add(k)

def _merge_ppr_candidates(candidates: dict[str, dict[str, Any]], ppr_cands: list[dict[str, Any]], seen_keys: set[str], session_id: str | None, include_internal: bool = False, mode: str = "HYBRID") -> None:
    _merge_graph_records(candidates, ppr_cands, seen_keys, session_id, include_internal, mode, default_conf=0.0)

def _merge_graph_edges(candidates: dict[str, dict[str, Any]], graph_edges: list[dict[str, Any]], seen_keys: set[str], session_id: str | None, include_internal: bool = False, mode: str = "HYBRID") -> None:
    _merge_graph_records(candidates, graph_edges, seen_keys, session_id, include_internal, mode, default_conf=0.5)

# V151.1 (F-031, 1b) + V189 (F9, INV-6): bramka read-path — KV = źródło prawdy, widoki projekcyjne.

_KV_NAMESPACE_SEGMENTS = frozenset({"fact", "kv", "rule", "pref", "sop", "concept", "hermes"})
_DOMAIN_TRUTH_PREFIXES = ("fact:", "concept:", "hermes:")
_STATE_VALUE_SLOT_SUFFIX = "_value"

def _derive_kv_probe_keys(raw_key: Any) -> list[str]:
    """Kanoniczne klucze zapytań do KV dla surowego klucza widoku (USearch/LadybugDB)."""
    canon = normalize_upsert_key(str(raw_key or ""))
    if not canon:
        return []
    probes, parts = [canon], [p for p in canon.split(":") if p]
    if parts and parts[0] in _KV_NAMESPACE_SEGMENTS:
        probes.extend([":".join(parts[1:]), f"fact:{':'.join(parts[1:])}", f"concept:{':'.join(parts[1:])}"])
    elif parts:
        probes.extend([f"fact:{canon}", f"concept:{canon}"])
    if len(parts) >= 2 and parts[-1].endswith(_STATE_VALUE_SLOT_SUFFIX) and len(parts[-1]) > len(_STATE_VALUE_SLOT_SUFFIX):
        base_parts, slot_head = parts[:-1], parts[-1][:-len(_STATE_VALUE_SLOT_SUFFIX)]
        aliased = ":".join(base_parts + [slot_head])
        probes.extend([aliased, ":".join(base_parts)])
        if base_parts[0] not in _KV_NAMESPACE_SEGMENTS:
            probes.extend([f"fact:{aliased}", f"fact:{':'.join(base_parts)}"])
    if len(parts) >= 3 and parts[-1].endswith(_STATE_VALUE_SLOT_SUFFIX):
        probes.append(":".join(parts[1:-1]))
    return list(dict.fromkeys(p for p in probes if p))


def _row_dict_is_superseded(row: Mapping[str, Any]) -> bool:
    meta = row.get("metadata") or {}
    try:
        st_enum = record_epistemic_status(row)
    except ValueError:
        return True
    if st_enum in (EpistemicStatus.SUPERSEDED, EpistemicStatus.SUSPENDED):
        return True
    if not is_record_active(row, allow_reverification=True):
        return True
    is_active_falsifier_winner = bool(
        st_enum is EpistemicStatus.ACTIVE
        and (meta.get("falsified_key") or row.get("falsified_key"))
        and not meta.get("falsified_by")
    )
    is_self_falsified = bool(
        (meta.get("is_falsified") or row.get("is_falsified"))
        and not is_active_falsifier_winner
    )
    return bool(
        is_self_falsified
        or meta.get("falsified_by")
        or meta.get("vector_tombstone_pending")
        or row.get("falsified_by")
        or row.get("vector_tombstone_pending")
    )


def _kv_state_is_superseded(state: dict[str, Any] | MemoryRecord | None) -> bool:
    """Jednolity warunek wykluczenia epistemicznego (superseded / suspended / falsified / tombstone)."""
    if state is None:
        return False
    if isinstance(state, MemoryRecord):
        meta_m = state.metadata or {}
        try:
            st_m = record_epistemic_status(state)
        except ValueError:
            return True
        if st_m in (EpistemicStatus.SUPERSEDED, EpistemicStatus.SUSPENDED):
            return True
        if not is_record_active(state, allow_reverification=True):
            return True
        win_m = bool(st_m is EpistemicStatus.ACTIVE and meta_m.get("falsified_key") and not meta_m.get("falsified_by"))
        return bool((meta_m.get("is_falsified") and not win_m) or meta_m.get("falsified_by") or meta_m.get("vector_tombstone_pending"))
    return _row_dict_is_superseded(state)

def _extract_domain_keys_from_text(text: Any) -> list[str]:
    """Extracts any domain keys (`fact:*`, `concept:*`, `hermes:*`) embedded in an object string."""
    s = str(text or "").strip()
    if not s:
        return []
    found: list[str] = []
    if s.lower().startswith(_DOMAIN_TRUTH_PREFIXES) and " " not in s:
        found.append(s)
    for tok in s.split():
        clean_tok = tok.strip(".,!?;:\"'()[]{}")
        if clean_tok.lower().startswith(_DOMAIN_TRUTH_PREFIXES) and clean_tok not in found:
            found.append(clean_tok)
    return found

def _collect_graph_probes(graph_recs: list[dict[str, Any]]) -> tuple[dict[int, list[str]], dict[int, list[list[str]]], set[str]]:
    probe_map = {id(r): list(dict.fromkeys(p for raw in (r.get("key"), r.get("subject"), r.get("canonical_entity_id")) if raw for p in _derive_kv_probe_keys(raw))) for r in graph_recs}
    obj_probe_map = {id(r): [_derive_kv_probe_keys(odk) for odk in _extract_domain_keys_from_text(r.get("object") or r.get("value")) if odk] for r in graph_recs}
    all_probes = set().union(*probe_map.values(), *(p for grps in obj_probe_map.values() for p in grps))
    return probe_map, obj_probe_map, all_probes


def _find_banned_graph_rec_ids(graph_recs: list[dict[str, Any]], probe_map: dict[int, list[str]], obj_domain_probe_map: dict[int, list[list[str]]], states: dict[str, Any], session_id: str | None) -> set[int]:
    states_lower = {str(k).lower(): v for k, v in states.items()}
    def _lookup(pk: str) -> Any: return states.get(pk) or states_lower.get(pk.lower())
    banned: set[int] = set()
    for rec in graph_recs:
        rec_id, probes, found = id(rec), probe_map.get(id(rec), []), False
        for pk in probes:
            st = _lookup(pk)
            if st:
                found = True
                meta = dict(st.get("metadata") or {})
                if st.get("source_type") and "source_type" not in meta:
                    raw_st = st["source_type"]
                    meta["source_type"] = str(getattr(raw_st, "value", raw_st))
                if (not _is_durable_cross_session_record(str(pk), meta) and not is_session_accessible(extract_effective_session(str(pk), meta), session_id)) or _kv_state_is_superseded(st):
                    banned.add(rec_id)
                break
        if not found or any(any(_kv_state_is_superseded(_lookup(pk)) or not _lookup(pk) for pk in grp) for grp in obj_domain_probe_map.get(rec_id, [])):
            banned.add(rec_id)
    return banned

def _resolve_contains_parent_keys(gs: Any, raw_candidates: list[Any]) -> list[str]:
    """V315: Resolves entity-only graph node names to parent Passage KV `source_key` via CONTAINS edges."""
    if gs is None:
        return []
    nx_g = getattr(gs, "nx_graph", None) or getattr(gs, "_nx_graph", None)
    if nx_g is None or not hasattr(nx_g, "in_edges") or not hasattr(nx_g, "has_node"):
        return []
    resolved: list[str] = []
    nodes_view = getattr(nx_g, "nodes", None)
    # T5: jednorazowa materializacja kolumny nazw węzłów (str strip) — pętla iteruje po liście, nie po raw_candidates.
    node_strs = [str(name).strip() for name in raw_candidates if name]
    for node_str in node_strs:
        if not node_str or not nx_g.has_node(node_str):
            continue
        try:
            in_edges = list(nx_g.in_edges(node_str, data=True))
        except (TypeError, KeyError, AttributeError):
            in_edges = []
        for parent_id, _, edata in in_edges:
            pred = str((edata or {}).get("predicate") or (edata or {}).get("relation") or "").strip().upper()
            p_attrs = nodes_view[parent_id] if (nodes_view is not None and parent_id in nodes_view) else {}
            if pred == "CONTAINS" or str(p_attrs.get("type", "")).lower() == "passage":
                skey = str(p_attrs.get("source_key") or "").strip()
                if skey and skey not in resolved:
                    resolved.append(skey)
    return resolved


def _prepare_graph_truth_probes(
    candidates: dict[str, dict[str, Any]],
    known_states: dict[str, Any] | None = None,
    gs: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[int, list[str]], dict[int, list[list[str]]], int, list[str]]:
    """Collects graph candidate KV probes & CONTAINS parent keys without performing KV I/O."""
    for key, rec in candidates.items():
        rec.setdefault("key", str(key))
    graph_recs = [
        r for r in candidates.values()
        if (r.get("source") == "graph" or r.get("graph_hit")) and not r.get("is_mnemosyne_federated")
    ]
    if not graph_recs:
        return [], {}, {}, 0, []
    probe_map, obj_domain_probe_map, _all_probes = _collect_graph_probes(graph_recs)
    resolved_via_contains = 0
    if gs is not None:
        for rec in graph_recs:
            raw_names = [rec.get("key"), rec.get("subject"), rec.get("canonical_entity_id")]
            parent_keys = _resolve_contains_parent_keys(gs, raw_names)
            if parent_keys:
                resolved_via_contains += 1
                existing_probes = probe_map.setdefault(id(rec), [])
                for pk in parent_keys:
                    for expanded in _derive_kv_probe_keys(pk):
                        if expanded not in existing_probes:
                            existing_probes.append(expanded)
    states_map = known_states or {}
    missing_probes: list[str] = []
    for rec in graph_recs:
        pks = probe_map.get(id(rec), [])
        if any(pk in states_map for pk in pks):
            continue
        for pk in pks:
            if pk not in states_map:
                missing_probes.append(pk)
    for grps in obj_domain_probe_map.values():
        for grp in grps:
            if any(pk in states_map for pk in grp):
                continue
            for pk in grp:
                if pk not in states_map:
                    missing_probes.append(pk)
    return graph_recs, probe_map, obj_domain_probe_map, resolved_via_contains, list(dict.fromkeys(missing_probes))


async def _graph_channel_kv_truth_gate(
    candidates: dict[str, dict[str, Any]],
    kv: Any | None,
    session_id: str | None = None,
    known_states: dict[str, Any] | None = None,
    verified_keys: set[str] | None = None,
    gs: Any | None = None,
    precomputed_truth: tuple[list[dict[str, Any]], dict[int, list[str]], dict[int, list[list[str]]], int] | None = None) -> dict[str, dict[str, Any]]:
    """V151.1 F-031(1b) + V189 (F9, INV-6) + V315: odrzuć rekordy kanału grafowego bez żyjącego pokrycia w KV (batched only)."""
    if kv is None or not candidates:
        return candidates
    states: dict[str, Any] = dict(known_states) if known_states else {}
    if precomputed_truth is not None:
        graph_recs, probe_map, obj_domain_probe_map, resolved_via_contains = precomputed_truth
        missing_probes: list[str] = []
    else:
        graph_recs, probe_map, obj_domain_probe_map, resolved_via_contains, missing_probes = _prepare_graph_truth_probes(
            candidates, known_states=states, gs=gs
        )
    if not graph_recs:
        return candidates
    try:
        if missing_probes:
            if hasattr(kv, "get_states_sync"):
                states.update(kv.get_states_sync(missing_probes))
            elif hasattr(kv, "get_states"):
                states.update(await kv.get_states(missing_probes))
            elif hasattr(kv, "filter_existing_keys_sync") or hasattr(kv, "filter_existing_keys"):
                found_keys = await verify_kv_keys_batch(kv, missing_probes)
                for fk in found_keys:
                    states.setdefault(fk, {"key": fk, EPISTEMIC_STATUS_FIELD: EpistemicStatus.ACTIVE.value})
    except _CHANNEL_ERRORS as exc:
        log_event("cognitive.retrieval", "ERROR", "KV truth gate probe failed (fail-closed): %s", exc)
        graph_ids = {id(r) for r in graph_recs}
        return {k: v for k, v in candidates.items() if id(v) not in graph_ids}
    banned = _find_banned_graph_rec_ids(graph_recs, probe_map, obj_domain_probe_map, states, session_id)
    states_lower = {str(k).lower(): v for k, v in states.items()}
    for rec in graph_recs:
        if id(rec) in banned:
            continue
        for pk in probe_map.get(id(rec), []):
            st = states.get(pk) or states_lower.get(pk.lower())
            if st:
                kv_raw = st.get("value") if st.get("value") is not None else (st.get("text") or st.get("object"))
                deref_text = _unwrap_structured_value(kv_raw)
                cur_obj = str(rec.get("object") or "")
                if deref_text and (len(deref_text) > len(cur_obj) or _looks_like_dict_repr(cur_obj)):
                    rec["object"] = deref_text
                    rec["value"] = deref_text
                    rec["content"] = deref_text
                    rec.setdefault("metadata", {})["dereferenced_from_kv"] = True
                    rec["metadata"]["source_kv_key"] = str(pk)
                if ":" in str(pk) and (not rec.get("key") or ":" not in str(rec.get("key"))):
                    rec["key"] = str(pk)
                break
    global _GRAPH_CHANNEL_SILENT_COUNT
    if graph_recs and len(banned) == len(graph_recs):
        _GRAPH_CHANNEL_SILENT_COUNT += 1
        log_event(
            "cognitive.retrieval",
            "WARNING",
            "graph_channel_silent: all %d graph candidates lacked active KV grounding",
            len(graph_recs),
            fields={"graph_channel_silent": _GRAPH_CHANNEL_SILENT_COUNT, "dropped_count": len(banned)},
        )
    # T5 (V353-Ncv): kolumny (id→key, id→graph_score) materializowane JEDNYM przebiegiem;
    # pętla merge'u czyta już tylko ze spłaszczonych map, zero .get() po słownikach kandydatów.
    rec_keys: dict[int, str] = {id(rec): str(rec.get("key") or "") for rec in candidates.values()}
    rec_gscores: dict[int, float] = {id(rec): float(rec.get("graph_score", 0.0) or 0.0) for rec in candidates.values()}
    for orig_key, rec in list(candidates.items()):
        if id(rec) in banned:
            candidates.pop(orig_key, None)
            continue
        rid = id(rec)
        resolved_key = rec_keys[rid] if rid in rec_keys else ""
        if resolved_key and resolved_key != orig_key and resolved_key in candidates and candidates[resolved_key] is not rec:
            existing = candidates[resolved_key]
            existing["graph_hit"] = True
            eid = id(existing)
            existing["graph_score"] = max(
                rec_gscores[eid] if eid in rec_gscores else 0.0,
                rec_gscores[rid] if rid in rec_gscores else 0.0,
            )
            rec_gscores[eid] = existing["graph_score"]
            candidates.pop(orig_key, None)
    if resolved_via_contains > 0:
        log_event(
            "cognitive.retrieval",
            "INFO",
            "graph_channel_silent_resolved: rescued=%d via CONTAINS parent Passage",
            resolved_via_contains,
            fields={"graph_channel_silent_resolved": resolved_via_contains},
        )
    return candidates

def _is_filtered(
    key: str | dict[str, Any],
    val: str = "",
    meta: dict[str, Any] | None = None,
    sess: str | None = None,
    include_internal: bool = False,
    mode: str = "HYBRID",
    query: str = "") -> bool:
    if hasattr(key, "get"):
        if _kv_state_is_superseded(key):
            return True
        k_str = str(key.get("key") or key.get("subject") or "")
        v_str = str(key.get("value") or key.get("object") or val or "")
        m_raw = key.get("metadata")
        m_dict = dict(m_raw) if m_raw else dict(key)
        return _is_filtered(k_str, v_str, m_dict, sess, include_internal=include_internal, mode=mode, query=query)
    kl, m = str(key).lower(), meta or {}
    if (
        any(kl.startswith(p) for p in PROBE_PREFIXES)
        or is_conversational_churn(str(key), val)
        or kl.startswith(("fact:conversation", "conversation:"))
        or has_recursive_prefix(kl)
    ):
        return True
    if not include_internal and (kl.startswith("sense:temp:") or "sense:temp:" in kl):
        return True
    reach = m.get("reach")
    if not include_internal and mode != "SYMBOLIC":
        q_low = str(query or "").lower()
        if kl.startswith(("user:addressed_agent", "user:addressed_", "agentalias", "atlas:identity")):
            if not any(kw in q_low for kw in _IDENTITY_QUERY_KEYWORDS):
                return True
        is_module_query = any(kw in q_low for kw in _MODULE_QUERY_KEYWORDS)
        # G-1 (cost-only): prekomputowane krotki bloklisty zamiast per-kandydackiego
        # tuple-comprehension po INTERNAL_KEY_BLOCKLIST (60x na jeden gather);
        # semantyka identyczna: "module:" wypada iff jest to module-query.
        blocked_prefixes = _INTERNAL_BLOCKLIST_NO_MODULE if is_module_query else _INTERNAL_BLOCKLIST_ALL
        if (
            any(kl.startswith(p) for p in blocked_prefixes)
            or bool(_SYNTHETIC_VERSION_KEY_RE.search(kl))
            or kl.startswith(("bench:", "probe:"))
            or any(seg in ("bench", "probe") for seg in kl.split(":")[:-1])
            or m.get("watermark") is not None
            or m.get("addressed_as") is not None
        ):
            return True
        if str(val).strip().lower() in ("primary", "ready_to_assist", "fałszywym", "is primary", "local") and (kl in ("atlas", "atlas_daemon", "fact:atlas:is", "fact:cpu:uses") or kl.endswith((":is", ":uses"))):
            return True
    is_user_hermes_doc = kl.startswith(("hermes:memory_md:", "hermes:user_md:"))
    if (not is_user_hermes_doc and (reach == "agent_internal" or kl.startswith("hermes:")) and not include_internal and mode != "SYMBOLIC") or _kv_state_is_superseded(m):
        return True
    if _is_durable_cross_session_record(str(key), m):
        return False
    return not is_session_accessible(extract_effective_session(str(key), m), sess)

def _parse_fact_dict(text: str) -> Any:
    """Deterministyczny parser stringa faktu {'subject': ...} (hot buffer / payload vec).

    V353-C1: ast-eval na goracej sciezce recall zostal usuniety - JSON z jawnym
    fallbackiem na surowy tekst jest przewidywalny i nie reinterpretuje Python-repra.
    """
    try:
        return native_json.loads(text)
    except (ValueError, TypeError, UnicodeDecodeError):
        stripped = str(text or "").strip()
        return stripped or None


def _looks_like_dict_repr(text: Any) -> bool:
    s = str(text or "").strip()
    return s.startswith("{") and s.endswith("}")


def _unwrap_fact_envelope(raw: Any) -> tuple[Any, str]:
    """Rozpakowuje obwiednię KV {'key', 'value', ...} i stringified dict faktu."""
    inner: Any = raw
    if hasattr(inner, "get") and "value" in inner and ("key" in inner or "timestamp" in inner):
        inner = inner.get("value")
    if isinstance(inner, str):
        stripped = inner.strip()
        if _looks_like_dict_repr(stripped):
            parsed = _parse_fact_dict(stripped)
            if parsed is not None:
                return parsed, stripped
        return inner, stripped
    return inner, ""


def _unwrap_structured_value(raw: Any) -> str:
    """V282: Rozpakowuje JSON/repr słownika do czytelnej, samowystarczalnej treści tekstowej."""
    if raw is None:
        return ""
    inner, stripped = _unwrap_fact_envelope(raw)
    if isinstance(inner, str):
        return stripped
    if hasattr(inner, "items"):
        for body_key in ("object", "value", "description", "text", "summary", "content", "rule", "details"):
            val = inner.get(body_key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if hasattr(val, "items"):
                nested = _unwrap_structured_value(val)
                if nested:
                    return nested
        skip_keys = {"timestamp", "vector", "metadata", "session_id", EPISTEMIC_STATUS_FIELD}
        parts = [f"{k}: {v}" for k, v in inner.items() if k not in skip_keys and v not in (None, "", [], {})]
        if parts:
            return "; ".join(parts)
    return str(inner or "").strip()


def _build_record(k: str, v: Any, src: str, data: dict[str, Any], vec_score: float) -> dict[str, Any]:
    m = dict(data.get("metadata") or {})
    if "cpof_severity" in data and "cpof_severity" not in m:
        m["cpof_severity"] = float(data["cpof_severity"])
    ch_set = set(data.get("channels") or []) | {src}
    # V273 T2 (F-115): gdy wartość KV jest faktem {subject, predicate, object}, semantyką rekordu jest fakt — klucz pozostaje w 'key' (tożsamość/URI).
    subject = k
    predicate = data.get("predicate", "stated_memory")
    inner, _ = _unwrap_fact_envelope(v)
    if hasattr(inner, "get"):
        v_subj = inner.get("subject")
        v_pred = inner.get("predicate")
        if isinstance(v_subj, str) and v_subj.strip():
            subject = v_subj.strip()
        if isinstance(v_pred, str) and v_pred.strip():
            predicate = v_pred.strip()
    clean_obj = _unwrap_structured_value(inner) or str(v)
    clean_content = _unwrap_structured_value(data.get("content")) or clean_obj
    raw_ts = data.get("timestamp") or m.get("timestamp") or 0.0
    try:
        ts_val = float(raw_ts)
    except (ValueError, TypeError):
        ts_val = 0.0
    raw_conf = first_non_none(data.get("confidence"), data.get("veracity"))
    if raw_conf is None:
        m["missing_confidence_provenance"] = True
    try:
        ep_enum = record_epistemic_status(data)
    except ValueError:
        ep_enum = EpistemicStatus.ACTIVE
    if ep_enum is EpistemicStatus.NEEDS_REVERIFICATION:
        stamp_epistemic_status(m, EpistemicStatus.NEEDS_REVERIFICATION)
    rec = {
        "key": k, "subject": subject, "predicate": predicate,
        "object": clean_obj, "content": clean_content, "source": src,
        "channels": ch_set, "vector_score": vec_score, "dense_score": vec_score if src == "vector" else 0.0,
        "importance_score": 1.0 if vec_score >= 1.0 else vec_score,
        "confidence": resolve_veracity_confidence(raw_conf, default=MISSING_CONFIDENCE_DEFAULT),
        EPISTEMIC_STATUS_FIELD: ep_enum.value,
        "source_type": str(data.get("source_type") or m.get("source_type") or "user_explicit"),
        "metadata": m, "timestamp": ts_val,
    }
    if data.get("vector") is not None:
        rec["vector"] = data["vector"]
    return rec


_CAUSAL_LINK_PREDICATES = frozenset({
    "CAUSES", "INHIBITS", "DEPENDS_ON", "REQUIRES", "MITIGATES",
    "TRIGGERS", "ENABLES", "BLOCKS", "PREVENTS", "AFFECTS", "FAILS_CAUSES",
})


def enrich_winners_with_causal_links(winners: list[CandidateRowDict], gs: Any | None, max_links_per_record: int = 4, max_winners: int = 8) -> None:
    """V282/V283: O(1) RAM-only wzbogacenie top-3 zwycięzców o sąsiedztwo przyczynowe z AtlasMultiDiGraph (<0.05ms)."""
    if not winners or gs is None:
        return
    nx_g = getattr(gs, "nx_graph", None) or getattr(gs, "graph", None)
    if nx_g is None or not hasattr(nx_g, "out_edges"):
        return
    has_in_edges = hasattr(nx_g, "in_edges")
    for rec in winners[:max_winners]:
        if not hasattr(rec, "get"):
            continue
        meta = rec.setdefault("metadata", {})
        if rec.get("causal_links") or meta.get("causal_links"):
            continue
        probes: list[str] = []
        for raw_id in (meta.get("subject"), rec.get("subject"), rec.get("key"), meta.get("source_kv_key")):
            if not raw_id:
                continue
            s_id = str(raw_id).strip()
            if s_id and s_id not in probes:
                probes.append(s_id)
            if ":" in s_id:
                tail = s_id.split(":", 1)[-1].strip()
                if tail and tail not in probes:
                    probes.append(tail)
        links: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        for node_id in probes:
            if node_id not in nx_g:
                continue
            edge_iter = []
            try:
                edge_iter.extend(nx_g.out_edges(node_id, data=True))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                log_event("cognitive.retrieval", "DEBUG", "out_edges skipped for %s: %s", node_id, exc)
            if has_in_edges:
                try:
                    edge_iter.extend(nx_g.in_edges(node_id, data=True))
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    log_event("cognitive.retrieval", "DEBUG", "in_edges skipped for %s: %s", node_id, exc)
            for u, v, ed in edge_iter:
                if not ed:
                    continue
                pred_raw = str(ed.get("predicate") or "").strip()
                pred_up = pred_raw.upper()
                if not pred_raw or pred_up in ("SUPERSEDED_BY", "CONTAINS", "STATED_MEMORY", "STATE_IS"):
                    continue
                if pred_up not in _CAUSAL_LINK_PREDICATES and "CAUS" not in pred_up and "DEPEND" not in pred_up:
                    continue
                sig = (str(u), pred_up, str(v))
                if sig in seen_edges:
                    continue
                seen_edges.add(sig)
                conf = resolve_confidence(ed.get("confidence"), default=MISSING_CONFIDENCE_DEFAULT)
                risk = ed.get("cpof_severity") or ed.get("risk") or (round(1.0 - conf, 2) if conf < 1.0 else 0.0)
                links.append({
                    "source": str(u),
                    "predicate": pred_up,
                    "target": str(v),
                    "confidence": round(conf, 2),
                    "risk": round(float(risk or 0.0), 2),
                })
                if len(links) >= max_links_per_record:
                    break
            if len(links) >= max_links_per_record:
                break
        if links:
            rec["causal_links"] = links
            meta["causal_links"] = links


gather = gather_candidates



