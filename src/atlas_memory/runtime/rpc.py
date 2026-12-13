"""Ring 5 (runtime): JSON-RPC 2.0 Dispatcher & Memory RPC Controller."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from collections import deque
from collections.abc import Callable, Coroutine
from typing import Any

import msgspec
from pydantic import ValidationError

from atlas_memory.cognition.active_sensing import ActiveSensingEngine, get_active_sensing_engine
from atlas_memory.cognition.candidates import resolve_retrieval_stores
from atlas_memory.cognition.ingest import (
    DEFAULT_HERMES_MEMORY_MD_PATH,
    MnemosyneIngestEngine,
    sync_mnemosyne_payload,
)
from atlas_memory.cognition.read_pipeline import PrefetchEngine, compress_long_query_semantically
from atlas_memory.math.causal_bn import compile_causal_bayes_net, rank_oed_experiments
from atlas_memory.math.manifolds import project_vector_orthonormal
from atlas_memory.runtime.hermes_bridge import extract_trajectory
from atlas_memory.runtime.rpc_feedback import (
    DEFAULT_FEEDBACK_DELTA,
    bool_flag,
    coerce_feedback_delta,
    coerce_task_success,
    feedback_applied_response,
    feedback_key_candidates,
    feedback_noop_response,
    resolve_feedback_record,
    task_success_flag,
)
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    BUS_TOPOLOGY,
    BusTopology,
    CausalEdge,
    ConfidenceUpdate,
    EpistemicStatus,
    OedObservationResult,
    WriteCommand,
    WriteReceipt,
    recall_receipt_to_wire,
    resolve_epistemic_status,
    write_receipt_to_wire,
)
from atlas_memory.spec.constants import MAX_QUERY_CHARS, MAX_QUERY_PAYLOAD_BYTES, MAX_UDS_FRAME_CEILING_BYTES
from atlas_memory.spec.models import (
    _RPC_DECODER,
    DEFAULT_SOCKET_PATH,
    HERMES_DEFAULT_SESSION,
    ActionPlan,
    JSONRPCError,
    JSONRPCRequest,
    JSONRPCResponse,
    MemoryRecord,
    RetrievalHit,
    clamp_conf,
    first_non_none,
)
from atlas_memory.spec.protocols import current_request_context, request_context_scope
from atlas_memory.spec.text import (
    DELETE_PROTECTED_PREFIXES,
    MAX_KEY_LENGTH,
    KeyPath,
    canonical_key_read_variants,
    compose_entity_predicate_key,
    format_flat_kv,
    has_visible_content,
    is_delete_protected,
    normalize_stored_text,
)
from atlas_memory.substrate.arrow_causal import causal_edges_to_arrow
from atlas_memory.substrate.audit_wal import get_mnemosyne_federated_searcher
from atlas_memory.substrate.lakehouse import CognitiveLakehouse
from atlas_memory.substrate.write_path import EpistemicWritePath
from atlas_memory.telemetry.logging_sink import log_event, log_rpc
from atlas_memory.telemetry.pipeline import _emit_metrics_record, _homeostasis_update, flush_metrics_ring
from atlas_memory.telemetry.verifier import build_daemon_stats_payload, clamp_rpc_limit

RpcHandler = Callable[[dict[str, Any]], Coroutine[Any, Any, Any]]


class JsonRpcDispatcher:
    """Dispatches and executes JSON-RPC 2.0 requests with structured logging and error handling."""

    def __init__(self, handlers: dict[str, RpcHandler] | None = None) -> None:
        self.handlers: dict[str, RpcHandler] = dict(handlers or {})

    async def dispatch(self, req_raw: Any) -> JSONRPCResponse | None:
        """Dispatches raw request dictionary, JSON string, or JSONRPCRequest to appropriate handler."""
        match req_raw:
            case JSONRPCRequest():
                req = req_raw
                is_notification = (req.id is None)
            case bytes() | str():
                try:
                    req = _RPC_DECODER.decode(req_raw) if isinstance(req_raw, bytes) else JSONRPCRequest.model_validate_json(req_raw)
                    is_notification = (req.id is None)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as j_err:
                    log_event("server.dispatcher", "WARNING", "RPC parse error: %s", j_err)
                    _homeostasis_update("parse_error")
                    return JSONRPCResponse(id=None, error=JSONRPCError.parse_error(str(j_err)))
            case dict():
                is_notification = (req_raw.get("id") is None)
                req_id = req_raw.get("id")
                try:
                    req = JSONRPCRequest.model_validate(req_raw)
                except (sqlite3.Error, OSError, RuntimeError, ValueError, TypeError) as exc:
                    log_event("server.dispatcher", "WARNING", "RPC request validation failed: %s", exc)
                    _homeostasis_update("validation_error")
                    if is_notification:
                        return None
                    return JSONRPCResponse(id=req_id, error=JSONRPCError.invalid_request(str(exc)))
            case _:
                _homeostasis_update("invalid_request")
                return JSONRPCResponse(id=None, error=JSONRPCError.invalid_request("Request must be a JSON object"))

        handler = self.handlers.get(req.method)
        if handler is None:
            _homeostasis_update("method_not_found")
            if is_notification:
                return None
            return JSONRPCResponse(
                id=req.id,
                error=JSONRPCError.method_not_found(req.method),
            )

        params = req.params or {}
        cur_ctx = current_request_context()
        raw_sid = str(params.get("session_id") or "").strip()
        if raw_sid:
            req_sid = raw_sid
        elif cur_ctx.session_id and cur_ctx.session_id != "boot":
            req_sid = cur_ctx.session_id
        else:
            req_sid = "hermes_default"
        with request_context_scope(session_id=req_sid):
            try:
                t0 = time.perf_counter()
                result = await handler(params)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                is_ok = True
                res_map = result if hasattr(result, "get") else {}
                if str(res_map.get("status", "")).lower() in ("error", "rejected", "failed"):
                    is_ok = False
                    if not (req.method == "query_graph" and res_map.get("error_kind") == "client_query_syntax"):
                        _homeostasis_update(f"rpc_{res_map.get('status')}")

                if not is_notification:
                    sig: dict[str, Any] = {
                        k: v for k, v in res_map.items() if k in (
                            "status", "found", "count", "total", "ingested",
                            "consolidated_records", "baked_sops_count", "valid",
                            "iterations", "updated_edges", "converged",
                            "probe", "sensed", "deleted", "key", "reason",
                            "subject", "predicate", "eav", "action",
                            "edges_added", "conflict", "warning", "vector_points_deleted",
                            "cpof_count", "cpof_severity", "epistemic_status",
                            "repro_p_hat", "stale_derivations_flagged",
                            "graph_edges_deleted", "materialization_ratio",
                        ) and not isinstance(v, list) and not hasattr(v, "items")
                    }
                    if "baked_sops_count" in res_map:
                        sig["baked_sops_count"] = res_map.get("baked_sops_count", 0)
                    if isinstance(res_map.get("baked_sops"), list):
                        sig["sops"] = len(res_map["baked_sops"])
                    log_rpc(req.method, dt_ms, is_ok=is_ok, sig=sig)
                    return JSONRPCResponse(id=req.id, result=result)
                return None
            except (ValueError, TypeError, KeyError, ValidationError) as param_err:
                dt_ms = (time.perf_counter() - t0) * 1000.0 if "t0" in locals() else 0.0
                _homeostasis_update("invalid_params")
                log_rpc(req.method, dt_ms, is_ok=False, sig={"error": str(param_err)})
                log_event('server.controllers', 'WARNING', 'Invalid params in RPC method %s: %s', req.method, param_err)
                if is_notification:
                    return None
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError.invalid_params(str(param_err)),
                )
            except (sqlite3.Error, OSError, RuntimeError, AttributeError, LookupError, ArithmeticError, UnicodeError) as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0 if "t0" in locals() else 0.0
                _homeostasis_update("internal_error")
                log_rpc(req.method, dt_ms, is_ok=False, sig={"error": str(exc)})
                log_event('server.controllers', 'EXCEPTION', 'Error executing RPC method %s: %s', req.method, exc)
                if is_notification:
                    return None
                return JSONRPCResponse(
                    id=req.id,
                    error=JSONRPCError.internal_error(str(exc)),
                )





try:
    import watchfiles
except ImportError:
    watchfiles = None

# V327 (Wektor A / TRANSPORT): limit wartosci zrownywany z kanonicznym sufitem
# ramki UDS (16 MB) — wczesniej 512 KB ucinalo ramki, ktore transport i banner
# kontraktowo dopuszczaja (pojedyncze zrodlo prawdy zamiast lokalnego literału).
MAX_VALUE_LENGTH = MAX_UDS_FRAME_CEILING_BYTES
MAX_SESSION_ID_LENGTH = 256
MAX_RPC_FRAME_BYTES = 512 * 1024  # 512 KB DoS ceiling (F-66 / R41)
HARD_QUERY_CEILING_CHARS = 524288  # 512 KB hard ceiling (F-66 / R40)

def validate_and_sanitize_kv_params(
    key: Any,
    val: Any,
    session_id: Any = None,
    *,
    allow_empty_value: bool = False,
) -> tuple[str, str, str]:
    """Validates input lengths, KeyPath invariants, and encoding to prevent traversal and state pollution."""
    k_path = KeyPath.validate(key)
    if len(k_path) > MAX_KEY_LENGTH:
        raise ValueError(f"Key length ({len(k_path)}) exceeds maximum allowed ({MAX_KEY_LENGTH})")

    v_str = str(val if val is not None else "")
    if len(v_str) > MAX_VALUE_LENGTH:
        raise ValueError(f"Value length ({len(v_str)}) exceeds maximum allowed ({MAX_VALUE_LENGTH})")

    k_norm = normalize_stored_text(str(k_path))
    k_clean = k_path if k_norm == str(k_path) else KeyPath.validate(k_norm)
    v_clean = normalize_stored_text(v_str)
    if not allow_empty_value and not has_visible_content(v_clean):
        raise ValueError("Value must be non-empty")

    try:
        str(k_clean).encode("utf-8")
        v_clean.encode("utf-8")
    except UnicodeEncodeError as uee:
        raise ValueError(f"Unencodable unicode surrogate in parameters: {uee}") from uee

    s_clean = str(session_id or HERMES_DEFAULT_SESSION).strip()
    if len(s_clean) > MAX_SESSION_ID_LENGTH:
        raise ValueError(f"Session ID length ({len(s_clean)}) exceeds maximum allowed ({MAX_SESSION_ID_LENGTH})")
    try:
        s_clean.encode("utf-8")
    except UnicodeEncodeError as uee:
        raise ValueError(f"Unencodable unicode surrogate in session_id: {uee}") from uee

    return str(k_clean), v_clean, s_clean

_validate_and_sanitize_kv_params = validate_and_sanitize_kv_params

def truncate_long_query_head_tail(query: str) -> tuple[str, bool]:
    """V282: Semantic Head-Tail Anchor Compression for queries > 4096 chars without '...' destruction."""
    return compress_long_query_semantically(query, max_chars=4096)


def prepare_vector_record(
    key: str,
    value: Any,
    confidence: float,
    write_path: Any,
    engine: Any,
    session_id: str | None = None,
) -> tuple[MemoryRecord | None, list[float] | None]:
    """Pre-encodes vector embedding and constructs MemoryRecord for state writes."""
    vector_record = None
    vector_store = getattr(write_path, "vector_store", None) or (
        getattr(engine, "vector_store", None) if engine else None
    )
    if vector_store is not None and getattr(write_path, "vector_store", None) is None:
        write_path.vector_store = vector_store

    text = value if isinstance(value, str) else native_json.dumps_str(value, ensure_ascii=False, default=str)
    enc_vec = None
    if vector_store is not None and text and text.strip():
        # V353-C1: pre-budowany vector_record MUSI niesc jawna sesje - wczesniej
        # commit_vector_embedding uzywal go as-is i payload USearch tracil session_id.
        record_meta: dict[str, Any] = {"kv_key": str(key), "origin": "daemon_set"}
        if session_id:
            record_meta["session_id"] = str(session_id)
        record = MemoryRecord(
            subject=f"kv:{key}",
            predicate="state_is",
            object=text,
            confidence=float(confidence if isinstance(confidence, (int, float)) else 1.0),
            timestamp=time.time(),
            is_state_variable=True,
            metadata=record_meta,
        )
        clean_key = str(key).replace(":", " ").replace("_", " ")
        embed_text = f"{clean_key}: {text}" if clean_key not in text else text
        if hasattr(vector_store, "_encode_text") and hasattr(vector_store, "dimension"):
            try:
                enc_vec = vector_store._encode_text(embed_text)
                if enc_vec is not None and len(enc_vec) == vector_store.dimension:
                    # Contract: MemoryRecord.vector is list[float] | None — convert the
                    # float32 ndarray exactly once at the struct boundary (never
                    # assign ndarray into the typed record).
                    record.vector = enc_vec.tolist()
            except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as enc_err:
                log_event("server.controllers.memory", "DEBUG", "vector pre-encoding failed: %s", enc_err)
        vector_record = record
    return vector_record, enc_vec


def update_hot_buffer(
    hot_buf: Any,
    key: str,
    value: Any,
    confidence: float,
    metadata: dict[str, Any],
    session_id: str,
    res: dict[str, Any],
) -> None:
    """Updates L1 hot buffer following successful write persistence."""
    if not (
        hasattr(res, "get")
        and res.get("status") in ("ok", "success")
        and res.get("persisted", True) is not False
    ):
        return
    if hot_buf is None:
        return
    hb_meta = dict(metadata or {})
    if session_id and "session_id" not in hb_meta:
        hb_meta["session_id"] = session_id
    for ep_fld in ("falsifier", "reach", "derivation_envelope"):
        if res.get(ep_fld) is not None and ep_fld not in hb_meta:
            hb_meta[ep_fld] = res[ep_fld]
    eff_key = str(res.get("key") or key)
    if hasattr(hot_buf, "update"):
        hot_buf.update(
            key=eff_key,
            value=str(value),
            confidence=confidence,
            metadata=hb_meta,
            source_type=hb_meta.get("source_type", "user_explicit"),
        )
    else:
        hot_buf.append(
            {
                "key": eff_key,
                "value": str(value),
                "timestamp": time.time(),
                "confidence": confidence,
                "metadata": hb_meta,
                "source_type": hb_meta.get("source_type", "user_explicit"),
            }
        )



def _decode_wire_struct(obj: Any) -> Any:
    """Wire boundary decode: a frozen bus struct becomes a plain JSON-ready dict.

    The single ``asdict`` site of this module. Handlers read typed struct attributes and
    only this gate turns an envelope into a mapping, so no dict ping-pong inside the RPC;
    tuple fields (``closed_ids``) become JSON arrays instead of leaking a tuple type.
    """
    if isinstance(obj, msgspec.Struct):
        wire = msgspec.structs.asdict(obj)
        return {key: list(value) if isinstance(value, tuple) else value for key, value in wire.items()}
    return obj


def _coerce_oed_result(raw: Any) -> OedObservationResult:
    """Boundary decode: the OED closure envelope, typed struct or its mapping form.

    Downstream code reads struct attributes only; a callee that still answers with the
    mapping form is converted ONCE here (unknown keys dropped) instead of being probed.
    """
    if isinstance(raw, OedObservationResult):
        return raw
    return msgspec.convert(raw, OedObservationResult)


class MemoryController:
    """Standalone domain controller providing memory, KV store, prefetch, and audit RPC handlers."""

    _DELETE_PROTECTED_PREFIXES = DELETE_PROTECTED_PREFIXES
    _daemon: Any | None = None

    def __init__(
        self,
        engine: Any | None = None,
        write_path: Any | None = None,
        prefetch_engine: Any | None = None,
        hot_buffer: Any | None = None,
        calibration_engine: Any | None = None,
        orchestrator: Any | None = None,
        enable_calibrated_thresholds: bool = False,
        daemon: Any | None = None,
    ) -> None:
        self.engine, self.write_path = engine, write_path
        if self.write_path is None:
            self.write_path = getattr(engine, "write_path", None) if engine is not None else None
        self.hot_buffer = hot_buffer
        self.calibration_engine, self.orchestrator = calibration_engine, orchestrator
        self.enable_calibrated_thresholds = enable_calibrated_thresholds
        self._daemon = daemon
        self._sync_mnemosyne_lock = asyncio.Lock()
        self._last_memory_md_sync_check: float = 0.0
        self._last_memory_md_mod_time: float = 0.0
        self._last_memory_md_mtime: float = 0.0
        self._memory_md_watch_stop: asyncio.Event | None = None
        self.socket_path: str = ""
        self._serving: bool = False
        self._last_sync_mnemosyne_ts: float = 0.0
        self._last_mnemosyne_stat: tuple[int, int] | None = None
        # C2: the ingest engine is stateful only w.r.t. resolved source paths, so it is
        # built once per controller and reused across sync_mnemosyne calls (142 calls in
        # a 25 h production run no longer rebuild it).
        self._mnemosyne_ingester: Any | None = None
        self._hot_kv_buffer: Any | None = None
        self.prefetch_engine: Any | None = prefetch_engine
        self.graph_client: Any | None = None
        self._fallback_prefetch_engine: Any | None = None
        self.causal_engine: Any | None = None

    def _check_and_sync_memory_md(self, min_interval: float = 5.0) -> None:
        """Auto-sync all markdown files in ~/.hermes/memories/ if modification timestamp has changed."""
        now = time.monotonic()
        last_check = self._last_memory_md_sync_check
        if now - last_check < min_interval:
            return
        self._last_memory_md_sync_check = now

        daemon_ref = self._daemon
        daemon_sock_path = getattr(daemon_ref, "socket_path", None)
        sock_path = daemon_sock_path or self.socket_path or None
        if sock_path and str(sock_path) != str(DEFAULT_SOCKET_PATH):
            return
        memories_dir = DEFAULT_HERMES_MEMORY_MD_PATH.parent
        if not memories_dir.exists():
            return
        try:
            md_files = [f for f in memories_dir.glob("*.md") if not f.name.endswith(".lock")]
            if not md_files:
                return
            cur_mod_time = max(os.path.getmtime(str(f)) for f in md_files)
            prev_mod_time = self._last_memory_md_mod_time
            if prev_mod_time <= 0.0:
                self._last_memory_md_mod_time = cur_mod_time
                return
            if cur_mod_time > prev_mod_time:
                self._last_memory_md_mod_time = cur_mod_time
                engine = self.eff_engine
                if engine is not None:
                    ingester = MnemosyneIngestEngine()
                    total_records = 0
                    for md_path in md_files:
                        try:
                            sync_res = ingester.sync_memory_md_into_engine(engine, path=str(md_path))
                            total_records += sync_res.get("sections_imported", sync_res.get("ingested", 0))
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as file_exc:
                            log_event("server.controllers.memory", "DEBUG", "Failed syncing %s: %s", md_path.name, file_exc)
                    if total_records > 0:
                        log_event(
                            "server.controllers.memory",
                            "INFO",
                            "Auto-synced %d memories from ~/.hermes/memories/ (mtime: %s)",
                            total_records,
                            cur_mod_time,
                        )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.memory", "DEBUG", "Auto-sync memories.md check failed: %s", exc)

    def _memory_md_watcher_alive(self) -> bool:
        """Liveness truth for the memories/*.md watcher.

        The daemon owns the serving flag; MemoryController's own copy is never flipped
        by the daemon lifecycle, so a dead controller field must not gate the watcher
        when the controller is wired to a live daemon.
        """
        daemon_ref = self._daemon
        daemon_flag = getattr(daemon_ref, "_serving", None)
        if daemon_flag is None:
            return True
        return bool(daemon_flag)

    async def _start_memory_md_watcher(self) -> None:
        """V220 W4: watcher ~/.hermes/memories/*.md — kernel inotify (`watchfiles.awatch`)
        zamiast pollingu sleep(10.0)+glob. Realny zapis triggeruje sync natychmiast
        (to_thread, throttling zostaje w `_check_and_sync_memory_md`). Degradacja:
        bez watchfiles (ImportError) albo przy nieistniejącym katalogu — zostaje
        throttled polling (15.0 s)."""
        daemon_ref = self._daemon
        daemon_sock_path = getattr(daemon_ref, "socket_path", None)
        sock_path = daemon_sock_path or self.socket_path or None
        if sock_path and str(sock_path) != str(DEFAULT_SOCKET_PATH):
            return

        def _alive() -> bool:
            return self._memory_md_watcher_alive()

        mem_dir = DEFAULT_HERMES_MEMORY_MD_PATH.parent
        if watchfiles is None or not mem_dir.exists():
            while _alive():
                try:
                    await asyncio.sleep(15.0)
                    with request_context_scope(session_id="memory_md_watcher"):
                        await asyncio.to_thread(self._check_and_sync_memory_md, 8.0)
                except asyncio.CancelledError:
                    return
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("server.controllers.memory", "DEBUG", "Memory MD watcher iteration failed: %s", exc)
            return
        try:  # seed baseline: pierwszy zapis dopiero potem triggeruje full sync
            md_files = [f for f in mem_dir.glob("*.md") if not f.name.endswith(".lock")]
            if md_files:
                self._last_memory_md_mtime = max(os.path.getmtime(str(f)) for f in md_files)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.memory", "DEBUG", "Initial memory md mtime scan failed: %s", exc)

        stop_event = asyncio.Event()
        self._memory_md_watch_stop = stop_event

        def _md_only_filter(_watch_obj: Any, path: str) -> bool:
            return str(path).endswith(".md")

        try:
            async for _changes in watchfiles.awatch(
                str(mem_dir), watch_filter=_md_only_filter, stop_event=stop_event,
            ):
                if not _alive():
                    break
                with request_context_scope(session_id="memory_md_watcher"):
                    await asyncio.to_thread(self._check_and_sync_memory_md, 0.0)
        except asyncio.CancelledError:
            return
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event(
                "server.controllers.memory", "ERROR",
                "[REPORTED SWALLOW] memory.md watchfiles watcher failed: %s", exc,
            )
        finally:
            stop_event.set()

    _memory_md_watcher_loop = _start_memory_md_watcher

    async def _handle_sync_memory_file(self, params: dict[str, Any]) -> dict[str, Any]:
        """Syncs Hermes MEMORY.md file into ATLAS Vault."""
        path = params.get("path")
        ingester = MnemosyneIngestEngine()
        engine = self.eff_engine
        if engine is not None:
            res = ingester.sync_memory_md_into_engine(engine, path=path)
            log_event("server.controllers.memory", "INFO", "[RPC] sync_memory_file -> %s", format_flat_kv(res))
            return res
        return {"status": "error", "error": "no_engine_available"}

    async def _handle_task_feedback(self, params: dict[str, Any]) -> dict[str, Any]:
        """Dedicated RPC handler for closed-loop task feedback (G8). Updates record confidence."""
        # G3 (wave 2/4): clients speak four payload dialects — {key}, {record_key},
        # {subject, predicate, value} (triple) and {subject} alone; the pure normalisation
        # lives in runtime/rpc_feedback.py so all dialects resolve to one stored record.
        key, candidates = feedback_key_candidates(params)
        if not candidates:
            return {"status": "error", "error": "empty_key", "message": "Key cannot be empty"}

        task_success = coerce_task_success(params)
        delta = coerce_feedback_delta(params.get("delta", DEFAULT_FEEDBACK_DELTA))

        engine = self.eff_engine
        if engine is None or not hasattr(engine, "kv") or engine.kv is None:
            return {"status": "error", "error": "no_kv_available"}

        get_sync = engine.kv.get_sync if hasattr(engine.kv, "get_sync") else None
        key, existing = resolve_feedback_record(
            get_sync, candidates, self._resolve_canonical_key_sync, engine.kv, params.get("predicate"),
        )
        if not existing:
            # Feedback is fire-and-forget telemetry: an unknown record is an acknowledged
            # no-op (applied=False), never an RPC error the client must retry.
            key = key or candidates[0]
            log_event(
                "server.controllers.memory",
                "WARNING",
                "[COG:FEEDBACK] key not found, feedback acknowledged as no-op: key='%s'",
                key,
            )
            return feedback_noop_response(key, task_success)

        existing_conf = float(existing.get("confidence", 1.0))
        val = existing.get("value", "")
        meta = dict(existing.get("metadata") or {})
        signed_delta = abs(delta) if task_success else -abs(delta)
        sess_id = str(params.get("session_id") or HERMES_DEFAULT_SESSION)
        fb_reason = "task_feedback:success" if task_success else "task_feedback:failure"
        conf_update = ConfidenceUpdate(
            key=key, delta=signed_delta, source_id=str(meta.get("source_type") or "user_explicit"),
            reason=fb_reason, session_id=sess_id,
            metadata_patch=(("task_feedback", "success" if task_success else "failure"),),
            task_success=bool(task_success),
        )
        fb_receipt = await self._persist_state_variable(
            key=key, value=val, session_id=sess_id, confidence=existing_conf, metadata=meta,
            source_type=meta.get("source_type", "user_explicit"), reason=fb_reason,
            task_success=task_success, task_success_boost=signed_delta, action_name="task_feedback",
            action_params={"key": key, "task_success": task_success}, confidence_update=conf_update,
        )
        new_conf = clamp_conf(
            float(fb_receipt.confidence if fb_receipt.confidence is not None else existing_conf + signed_delta),
            allow_out_of_range=True,
        )
        post_state = engine.kv.get_sync(key) if hasattr(engine.kv, "get_sync") else None
        if post_state and "confidence" in post_state:
            new_conf = float(post_state["confidence"])

        pt = getattr(engine, "precision_tensor", None)
        if pt is not None and hasattr(pt, "record_prediction_error"):
            src_t = meta.get("source_type", "user_explicit")
            delta_err = 0.0 if task_success else 1.0
            pt.record_prediction_error(src_t, delta_err, kv_store=engine.kv)

        pe = self.prefetch_engine or self._fallback_prefetch_engine or getattr(engine, "prefetch_engine", None)
        if pe is not None and hasattr(pe, "record_conformal_feedback"):
            pe.record_conformal_feedback(covered=bool(task_success))

        # V330-C S2 (F-12a): symetryczny closed-loop S2E na ścieżce weryfikacji.
        # Dotąd rejestr temperatury ActiveSensingEngine miał tylko producentów błędów
        # (detect_discrepancy), a record_success/cool_entity były martwe (zero call-site).
        # Kontrakt active sensing (prediction_error.py:432/:450): potwierdzona weryfikacja
        # -> record_success(entity, predicate) chłodzi budżet niespodzianki; stale-błąd
        # (task_success=False) -> cool_entity oddaje budżet atencji knapsacka 0/762
        # (korekcją samego faktu zajmuje się write path / precision tensor powyżej).
        as_eng = getattr(engine, "active_sensing", None)
        if not isinstance(as_eng, ActiveSensingEngine):
            as_eng = get_active_sensing_engine()
        if isinstance(as_eng, ActiveSensingEngine):
            fb_predicate = str(meta.get("predicate") or params.get("predicate") or "task_success")
            try:
                if task_success:
                    as_eng.record_success(key, fb_predicate)
                else:
                    as_eng.cool_entity(key, factor=0.5)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as s2e_exc:
                log_event("server.controllers.memory", "DEBUG", "S2E symmetric cooling hook failed: %s", s2e_exc)

        log_event(
            "server.controllers.memory",
            "INFO",
            "[COG:FEEDBACK] key='%s' success=%s conf=%.2f->%.2f",
            key,
            task_success,
            existing_conf,
            new_conf,
        )
        return feedback_applied_response(key, existing_conf, new_conf, signed_delta, task_success)

    async def _handle_session_start(self, params: dict[str, Any]) -> dict[str, Any]:
        """V330-C S2 (F-12b): inicjalizacja sesji po stronie daemona (zamknięcie pętli).

        Watchdog klienta (plugin_hooks.on_session_start) po socket-checku dowodzi
        realnego inicjalizatora: daemonowy HermesSessionHook.on_session_start
        (atlas_daemon.session_hook) wykonuje cleanup stale sessions, boundary reset
        L0/L1 (gamma=0.90/0.85) i buduje prefix guard. Kontrakt idempotentny:
        re-init tej samej aktywnej sesji zwraca replay bez ponownego resetu granic.
        """
        session_id = str(params.get("session_id") or HERMES_DEFAULT_SESSION).strip() or HERMES_DEFAULT_SESSION
        daemon_ref = self._daemon
        hook = getattr(daemon_ref, "session_hook", None)
        if hook is None:
            return {"status": "error", "error": "no_session_hook", "session_id": session_id}
        if session_id in getattr(hook, "active_sessions", {}):
            # Idempotentny replay — sesja już zainicjalizowana na tym daemonie.
            return {"status": "ok", "session_id": session_id, "replay": True}
        summary = await hook.on_session_start(
            session_id=session_id,
            active_entities=params.get("active_entities"),
            system_rules=params.get("system_rules"),
        )
        summary = dict(summary) if summary else {}
        summary["status"] = "ok"
        summary["session_id"] = session_id
        summary["replay"] = False
        return summary

    async def _handle_sync_mnemosyne(self, params: dict[str, Any]) -> dict[str, Any]:
        """Syncs all external Mnemosyne SQLite databases into ATLAS Vault + refreshes live FTS5 federation."""
        lock = self._sync_mnemosyne_lock
        if lock.locked():
            return {"status": "ok", "debounced": True, "skipped": True, "federated_refreshed": 0}

        async with lock:
            force = bool_flag(params, "force")
            now_mono = time.monotonic()
            last_ts = float(self._last_sync_mnemosyne_ts or 0.0)
            if not force and last_ts > 0.0 and (now_mono - last_ts) < 5.0:
                return {"status": "ok", "debounced": True, "skipped": True, "federated_refreshed": 0}

            searcher = get_mnemosyne_federated_searcher()
            db_stat: tuple[int, int] | None = None
            db_p = getattr(searcher, "db_path", None)
            if db_p and os.path.exists(db_p):
                try:
                    st = os.stat(db_p)
                    db_stat = (int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    db_stat = None
            if not force and db_stat is not None and db_stat == self._last_mnemosyne_stat:
                self._last_sync_mnemosyne_ts = now_mono
                return {"status": "ok", "unchanged": True, "skipped": True, "federated_refreshed": 0}

            fed_added = await asyncio.to_thread(searcher.refresh_incremental)
            engine = self.eff_engine
            if engine is not None:
                if self._mnemosyne_ingester is None:
                    self._mnemosyne_ingester = MnemosyneIngestEngine()
                res = await sync_mnemosyne_payload(engine, self._mnemosyne_ingester)
                self._last_sync_mnemosyne_ts = time.monotonic()
                if db_stat is not None:
                    self._last_mnemosyne_stat = db_stat
                if res.get("status") == "error":
                    res["federated_refreshed"] = int(fed_added or 0)
                    log_event("server.controllers.memory", "WARNING", "[RPC] sync_mnemosyne -> %s", format_flat_kv(res))
                    return res
                res["federated_refreshed"] = int(fed_added)
                log_event("server.controllers.memory", "INFO", "[RPC] sync_mnemosyne -> %s", format_flat_kv(res))
                return res
            return {"status": "error", "error": "no_engine_active"}

    async def _handle_get_stats(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return real-time counts and memory vault status."""
        return await build_daemon_stats_payload(self._daemon, params)

    async def _handle_sync_turn(self, params: dict[str, Any]) -> dict[str, Any]:
        """RPC wejscia sync_turn — zawsze zostawia FIZYCZNY artefakt trajektorii w bajtach.

        V330-B (F-04/m8,m9): flush trajectories.parquet nastepuje na KAZDEJ sciezce — rowniez
        gdy payload jest pusty albo record_real_trajectory rzucil. Bez pliku substrat nie ma
        zadnego dowodu na to, co deklaruje odpowiedz RPC, a 'brak artefaktu' nie moze byc
        stanem, ktorego telemetria nie da sie zweryfikowac.
        """
        engine = self.eff_engine
        tb = getattr(engine, "trajectory_buffer", None) if engine is not None else None
        try:
            return await self._sync_turn_record(params)
        finally:
            if tb is not None and hasattr(tb, "sync_to_default_parquet"):
                try:
                    tb.sync_to_default_parquet(getattr(engine, "base_dir", None))
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as flush_exc:
                    log_event("server.controllers.memory", "WARNING", "[RPC] sync_turn parquet flush failed: %s", flush_exc)

    async def _sync_turn_record(self, params: dict[str, Any]) -> dict[str, Any]:
        """Sync conversation turn: records mental transition and multi-step turn trajectory into TrajectoryBuffer.

        V330-B F-04: truth-in-bytes — błędy ścieżki sync zwracają JAWNY status błędu RPC
        (zero cichych DEBUG-ów z ok=True); fantomowe kroki fallbacku (prefetch/reason/verify
        success=True bez realnych danych) są nielegalne — ok=true wyłącznie, gdy co najmniej
        jeden krok został REALNIE zapisany do trajektorii.
        """
        session_id = str(params.get("session_id") or HERMES_DEFAULT_SESSION)
        engine = self.eff_engine
        tb = getattr(engine, "trajectory_buffer", None) if engine is not None else None
        if tb is None or not hasattr(tb, "record_real_trajectory"):
            log_event("server.controllers.memory", "WARNING", "[RPC] sync_turn session=%s -> no trajectory buffer available", session_id)
            return {"status": "error", "error": "no_trajectory_buffer", "synced": False, "steps_recorded": 0, "session_id": session_id}

        user_msg = params.get("user_msg") or params.get("user_message") or params.get("turn_text")
        agent_response = params.get("assistant_msg") or params.get("agent_response") or params.get("response")
        turn_text = " ".join(p for p in (str(user_msg or "").strip(), str(agent_response or "").strip()) if p)

        mental_transition_fn = getattr(engine, "record_mental_transition", None)
        mental_error: str | None = None
        if mental_transition_fn is not None:
            try:
                act_params: dict[str, Any] = {"session_id": session_id}
                if turn_text:
                    act_params["turn_text"] = turn_text[:512]
                action = ActionPlan(name="sync_turn", parameters=act_params)
                if turn_text:
                    vs = getattr(engine, "vector_store", None)
                    if vs is None:
                        daemon_ref = self._daemon
                        vs = getattr(daemon_ref, "vector_store", None)
                    vs_enc = getattr(vs, "encoder", None) if vs is not None else None
                    if vs_enc is not None and hasattr(vs_enc, "encode"):
                        raw_turn_vec = vs_enc.encode(turn_text[:1024])
                        if raw_turn_vec is not None and len(raw_turn_vec) >= 32:
                            # Contract: latent_projection lives on S^31 — a Stiefel projection,
                            # never a silent head-truncation of the encoder's native width.
                            action.latent_projection = [
                                float(x) for x in project_vector_orthonormal(raw_turn_vec, target_dim=32)
                            ]
                mental_transition_fn(action, session_id=session_id)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                mental_error = str(exc)
                log_event("server.controllers.memory", "WARNING", "Daemon sync_turn record_mental_transition error: %s", exc)

        raw_steps = params.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            msgs = params.get("messages")
            if isinstance(msgs, list) and msgs:
                raw_steps = extract_trajectory(msgs, session_id)
        if not isinstance(raw_steps, list) or not raw_steps:
            turn_steps: list[dict[str, Any]] = []
            if user_msg:
                turn_steps.append({
                    "tool_name": "user_turn",
                    "parameters": {
                        "session_id": session_id,
                        "content_chars": len(str(user_msg)),
                        "content_sha8": hashlib.sha256(str(user_msg).encode("utf-8")).hexdigest()[:8],
                    },
                    "success": True,
                })
            if agent_response:
                turn_steps.append({
                    "tool_name": "agent_turn",
                    "parameters": {
                        "session_id": session_id,
                        "content_chars": len(str(agent_response)),
                        "content_sha8": hashlib.sha256(str(agent_response).encode("utf-8")).hexdigest()[:8],
                    },
                    "success": mental_error is None,
                })
            if turn_steps:
                turn_steps.append({
                    "tool_name": "mental_transition",
                    "parameters": {"session_id": session_id},
                    "success": mental_error is None,
                })
                raw_steps = turn_steps
            else:
                log_event("server.controllers.memory", "WARNING", "[RPC] sync_turn session=%s -> no valid steps supplied", session_id)
                return {"status": "error", "error": "no_valid_steps", "synced": False, "steps_recorded": 0, "session_id": session_id}

        try:
            recorded_steps = int(tb.record_real_trajectory(raw_steps, session_id=session_id))
            if hasattr(tb, "sync_to_default_parquet"):
                tb.sync_to_default_parquet(getattr(engine, "base_dir", None))
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as tb_exc:
            # F-04: wyjątek trajektorii = jawny błąd RPC, nie DEBUG z ok=True i steps=0
            log_event("server.controllers.memory", "WARNING", "Daemon sync_turn trajectory record error: %s", tb_exc)
            return {"status": "error", "error": f"trajectory_record_failed: {tb_exc}", "synced": False, "steps_recorded": 0, "session_id": session_id}

        if recorded_steps <= 0:
            log_event("server.controllers.memory", "WARNING", "[RPC] sync_turn session=%s -> 0 steps recorded from %d supplied", session_id, len(raw_steps))
            return {"status": "error", "error": "no_steps_recorded", "synced": False, "steps_recorded": 0, "steps_supplied": len(raw_steps), "session_id": session_id}

        log_event("server.controllers.memory", "INFO", "[RPC] sync_turn session=%s -> mental transition + %d steps recorded", session_id, recorded_steps)
        resp: dict[str, Any] = {"status": "ok", "synced": True, "extracted_facts": 0, "steps_recorded": recorded_steps, "session_id": session_id}
        if mental_error is not None:
            resp["warning"] = f"record_mental_transition_failed: {mental_error}"
        return resp

    async def _handle_checkpoint_wal(self, params: dict[str, Any]) -> dict[str, Any]:
        """Executes controlled WAL checkpoint for main and audit databases."""
        engine = self.eff_engine
        if engine is None or not hasattr(engine, "kv") or engine.kv is None:
            return {"status": "error", "error": "no_engine_available"}
        truncate = bool_flag(params, "truncate", default=True)
        try:
            res = await engine.kv.checkpoint_wal(truncate=truncate)
            if hasattr(engine, "_persist_l0_step_counter"):
                try:
                    engine._persist_l0_step_counter()
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as pe:
                    log_event("server.controllers.memory", "DEBUG", "L0 step counter persist on WAL checkpoint: %s", pe)
            return {"status": "ok", "result": res}
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.memory", "WARNING", "RPC checkpoint_wal failed: %s", exc)
            return {"status": "error", "error": str(exc)}

    async def _handle_verify_audit_log(self, params: dict[str, Any]) -> dict[str, Any]:
        """Verify cryptographic integrity of SHA-256 audit log."""
        engine = self.eff_engine
        if engine is None or not hasattr(engine, "kv") or engine.kv is None:
            return {"status": "error", "error": "no_engine_available", "valid": False, "checked_entries": 0}

        deep = bool_flag(params, "deep", default=True)
        kv = engine.kv
        if not hasattr(kv, "verify_audit_log") and not hasattr(kv, "verify_audit_log_chain_sync"):
            return {"status": "error", "error": "verify_audit_log_not_supported", "valid": False, "checked_entries": 0}

        loop = asyncio.get_running_loop()
        daemon_ref = self._daemon
        read_exec = getattr(daemon_ref, "_read_rpc_executor", None) if daemon_ref is not None else None

        def _run_verify() -> tuple[Any, int]:
            if hasattr(kv, "verify_audit_log_chain_sync"):
                v_res = kv.verify_audit_log_chain_sync(deep=deep)
            else:
                v_res = kv.verify_audit_log(deep=deep)
            cnt = 0
            if hasattr(kv, "count_audit_log_rows_sync"):
                try:
                    cnt = int(kv.count_audit_log_rows_sync())
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as c_err:
                    log_event(
                        "server.controllers.memory",
                        "DEBUG",
                        "Failed to count state_audit_log entries via count_audit_log_rows_sync: %s",
                        c_err,
                    )
            return v_res, cnt

        if hasattr(kv, "verify_audit_log_chain_sync") or not asyncio.iscoroutinefunction(getattr(kv, "verify_audit_log", None)):
            try:
                res, count = await asyncio.wait_for(loop.run_in_executor(read_exec, _run_verify), timeout=5.0)
            except asyncio.TimeoutError:
                return {
                    "status": "timeout",
                    "valid": False,
                    "broken_at_seq": 0,
                    "checked_entries": 0,
                    "deep": deep,
                    "timed_out": True,
                }
            if asyncio.iscoroutine(res):
                res = await res
        else:
            res = await kv.verify_audit_log(deep=deep)
            count = int(kv.count_audit_log_rows_sync()) if hasattr(kv, "count_audit_log_rows_sync") else 0

        broken_seq = 0
        if isinstance(res, tuple):
            is_valid = bool(res[0])
            if is_valid:
                if count == 0 and len(res) > 1 and res[1] is not None and int(res[1]) > 0:
                    count = int(res[1])
            else:
                if len(res) > 1 and res[1] is not None:
                    broken_seq = int(res[1])
        elif isinstance(res, bool):
            is_valid = res
        elif hasattr(res, "get"):
            is_valid = bool(res.get("valid", True))
            if "checked_entries" in res and count == 0:
                count = int(res["checked_entries"])
            if "broken_seq" in res:
                broken_seq = int(res["broken_seq"])
            elif "tampered_seq" in res:
                broken_seq = int(res["tampered_seq"])
        elif isinstance(res, int):
            is_valid = True
            if count == 0:
                count = res
        else:
            is_valid = bool(res)

        if count == 0:
            log_event(
                "server.controllers.memory",
                "INFO",
                "[RPC] verify_audit_log (deep=%s) -> empty_chain (checked_entries=0)",
                deep,
            )
            return {
                "status": "empty_chain",
                "valid": False,
                "checked_entries": 0,
                "tampered": False,
                "message": "Audit log chain is empty; no cryptographic entries verified.",
            }

        tampered = not is_valid
        log_event(
            "server.controllers.memory",
            "INFO",
            "[RPC] verify_audit_log (deep=%s) -> valid=%s, checked_entries=%d, tampered=%s, broken_seq=%d",
            deep,
            is_valid,
            count,
            tampered,
            broken_seq,
        )
        response: dict[str, Any] = {
            "status": "ok",
            "valid": is_valid,
            "checked_entries": count,
            "tampered": tampered,
            "broken_seq": broken_seq,
            "heal_supported": False,
        }
        if tampered and broken_seq:
            response["tampered_seq"] = broken_seq
        if params.get("heal") and not is_valid:
            response["heal_supported"] = False
            log_event(
                "server.controllers.memory",
                "WARNING",
                "Audit log chain is broken at sequence %d; healing is not supported",
                broken_seq,
            )

        return response

    @property
    def eff_engine(self) -> Any:
        eng = self.engine
        if eng is not None:
            return eng
        daemon_ref = self._daemon
        return getattr(daemon_ref, "engine", None) if daemon_ref is not None else None

    @property
    def eff_hot_buffer(self) -> Any:
        hb = self._hot_kv_buffer or self.hot_buffer
        if hb is not None:
            return hb
        daemon_ref = self._daemon
        return (
            getattr(daemon_ref, "_hot_kv_buffer", None)
            or getattr(daemon_ref, "hot_buffer", None)
            if daemon_ref is not None
            else None
        )

    @property
    def eff_write_path(self) -> Any:
        wp = self.write_path
        if wp is not None:
            return wp
        daemon_ref = self._daemon
        if daemon_ref is not None:
            wp = getattr(daemon_ref, "write_path", None)
            if wp is not None:
                return wp
        eng = self.eff_engine
        return getattr(eng, "write_path", None) if eng is not None else None

    @property
    def all_hot_buffers(self) -> list[Any]:
        buffers = []
        hb = self.eff_hot_buffer
        if hb is not None:
            buffers.append(hb)
        wp = self.eff_write_path
        if wp is not None and hasattr(wp, "hot_buffer") and wp.hot_buffer not in buffers:
            buffers.append(wp.hot_buffer)
        return buffers

    def get_handlers(self) -> dict[str, Any]:
        """Returns standard RPC handlers mapping for memory operations."""
        return {
            "ping": self._handle_ping,
            "prefetch": self._handle_prefetch,
            "prefetch_context": self._handle_prefetch,  # V327-CLOSEOUT §5: alias nazwy narzędzia dla RED suite
            "atlas_recall": self._handle_atlas_recall,
            "recall": self._handle_atlas_recall,
            # V330-C S2 (F-12b): zamknięcie otwartej pętli inicjalizacji sesji —
            # watchdog plugin_hooks dowodzi po tym handlerze realnego inicjalizatora
            # (daemonowy HermesSessionHook.on_session_start: cleanup stale, boundary
            # reset L0/L1, prefix guard), a nie tylko sprawności socketa.
            "session_start": self._handle_session_start,
            "commit_observation": self._handle_commit_observation,
            "set": self._handle_set,
            "set_state": self._handle_set,
            "atlas_remember": self._handle_set,
            "remember": self._handle_set,
            "suspend": self._handle_suspend,
            "unseal": self._handle_unseal,
            "get": self._handle_get,
            "atlas_get": self._handle_atlas_get,
            "delete": self._handle_delete,
            "sync_memory_file": self._handle_sync_memory_file,
            "sync_mnemosyne": self._handle_sync_mnemosyne,
            "sync_turn": self._handle_sync_turn,
            "verify_audit_log": self._handle_verify_audit_log,
            "checkpoint_wal": self._handle_checkpoint_wal,
            "task_feedback": self._handle_task_feedback,
            "get_epistemic_frontier": self._handle_get_epistemic_frontier,
            "get_source_trust": self._handle_get_source_trust,
            "get_stats": self._handle_get_stats,
        }

    async def _handle_get_source_trust(self, params: dict[str, Any]) -> dict[str, Any]:
        """Returns persisted Beta(alpha_s, beta_s) provenance trust record(s)."""
        engine = self.eff_engine
        kv = engine.kv if engine is not None and hasattr(engine, "kv") else None
        if kv is None or not hasattr(kv, "get_source_trust_sync"):
            return {"status": "error", "error": "source_trust_unavailable"}
        sid = str((params or {}).get("source_id") or "").strip()
        if sid:
            rec = kv.get_source_trust_sync(sid)
            return rec.to_dict()
        records = [r.to_dict() for r in kv.list_source_trust_sync()]
        return {"status": "ok", "sources": records, "count": len(records)}

    async def _handle_get_epistemic_frontier(self, params: dict[str, Any]) -> dict[str, Any]:
        """Returns open epistemic frontier inquiries + pyAgrum OED ranking over Lakehouse Arrow subgraph."""
        eff_eng = self.eff_engine
        sensing = getattr(eff_eng, "active_sensing", None) or get_active_sensing_engine()
        items = sensing.get_open_frontier()
        items_wire = [
            {
                "inquiry_id": env.inquiry_id, "uncertainty_type": env.uncertainty_type,
                "missing_or_conflicting_entities": list(env.missing_or_conflicting_entities),
                "expected_info_gain_nats": float(env.expected_info_gain_nats),
                "disambiguating_probe": env.disambiguating_probe, "query": env.query, "status": env.status, "created_at": float(env.created_at),
            }
            for env in items
        ]
        oed_recs: list[dict[str, Any]] = []
        eng = self.eff_engine
        gs = self.graph_client or (getattr(eng, "graph", None) if eng is not None else None)
        target = str((params or {}).get("target") or "").strip()
        oed_timed_out = False
        if gs is not None:
            loop = asyncio.get_running_loop()
            daemon_ref = self._daemon
            read_exec = getattr(daemon_ref, "_read_rpc_executor", None) if daemon_ref is not None else None

            def _compute_oed() -> list[dict[str, Any]]:
                arrow_sub = CognitiveLakehouse(graph_store=gs).export_causal_subgraph_arrow(min_confidence=0.20, limit=128, causal_only=True)
                if arrow_sub.num_rows <= 0:
                    return []
                # The lakehouse export already carries the canonical causal Arrow schema
                # (source/target/weight/predicate/polarity), so the same table goes straight
                # to the Bayes-net compiler: no row tuples, no second serialization pass,
                # and the predicate (hence the polarity) is never dropped on the way in.
                bn = compile_causal_bayes_net(arrow_sub)
                src_names = [str(n) for n in arrow_sub.column("source").to_numpy(zero_copy_only=False)]
                dst_names = [str(n) for n in arrow_sub.column("target").to_numpy(zero_copy_only=False)]
                graph_nodes = set(src_names) | set(dst_names)
                eff_target = target if (target and target in graph_nodes) else dst_names[0]
                out_deg: dict[str, int] = {}
                in_deg: dict[str, int] = {}
                adj_parents: dict[str, list[str]] = {}
                for src_n, dst_n in zip(src_names, dst_names, strict=True):
                    out_deg[src_n] = out_deg.get(src_n, 0) + 1
                    in_deg[dst_n] = in_deg.get(dst_n, 0) + 1
                    adj_parents.setdefault(dst_n, []).append(src_n)
                frontier_probes = [
                    str(e)
                    for it in items
                    for e in it.missing_or_conflicting_entities
                    if str(e) and not str(e).startswith("self:") and str(e) in graph_nodes and str(e) != eff_target
                ]
                ancestors: list[str] = []
                q_anc = deque(adj_parents.get(eff_target, ()))
                seen_anc = {eff_target}
                while q_anc and len(ancestors) < 10:
                    cur_n = q_anc.popleft()
                    if cur_n in seen_anc:
                        continue
                    seen_anc.add(cur_n)
                    ancestors.append(cur_n)
                    q_anc.extend(adj_parents.get(cur_n, ()))
                fallback_nodes = src_names
                probes = list(dict.fromkeys(frontier_probes + ancestors + fallback_nodes))[:8]
                if not probes:
                    return []
                costs = {
                    p: round(1.0 + 0.35 * out_deg.get(p, 0) + (0.0 if p in adj_parents.get(eff_target, ()) else 0.75), 3)
                    for p in probes
                }
                hazards: dict[str, float] = {}
                ce = getattr(eng, "causal_engine", None) if eng is not None else None
                for p in probes:
                    base_h = min(0.85, 0.08 * out_deg.get(p, 0) + 0.04 * in_deg.get(p, 0))
                    if ce is not None and callable(getattr(ce, "get_entity_cpof_risk", None)):
                        try:
                            base_h = max(base_h, float(ce.get_entity_cpof_risk(p) or 0.0))
                        except (ValueError, TypeError, RuntimeError) as cpof_exc:
                            log_event("server.controllers.memory", "DEBUG", "OED CPoF risk probe fallback for %s: %s", p, cpof_exc)
                            base_h = float(base_h)
                    hazards[p] = round(base_h, 4)
                return [r.to_wire() for r in rank_oed_experiments(bn, target=eff_target, candidate_probes=probes, costs=costs, hazards=hazards)]

            try:
                oed_recs = await asyncio.wait_for(loop.run_in_executor(read_exec, _compute_oed), timeout=3.0)
            except asyncio.TimeoutError:
                oed_timed_out = True
                log_event("server.controllers.memory", "WARNING", "get_epistemic_frontier OED ranking timed out (>3s)")
            except (ValueError, RuntimeError, TypeError, KeyError, AttributeError) as oed_exc:
                log_event("server.controllers.memory", "DEBUG", "get_epistemic_frontier OED ranking skipped: %s", oed_exc)
        return {
            "status": "ok",
            "open_count": len(items_wire),
            "frontier": items_wire,
            # V362-T6: addytywny alias — wyrocznia czyta `inquiries` (test_v362_audit
            # L290); sam klucz `frontier` czynił asercję próżniową (vacuous pass).
            "inquiries": items_wire,
            "oed_recommendations": oed_recs,
            "oed_timed_out": oed_timed_out,
            "drift_monitor": sensing.drift_monitor.snapshot() if hasattr(sensing, "drift_monitor") else {},
        }

    async def _handle_ping(self, params: dict[str, Any]) -> dict[str, Any]:
        """Simple ping/pong heartbeat method."""
        return {"status": "ok"}

    async def _handle_prefetch(self, params: dict[str, Any]) -> dict[str, Any]:
        """Prefetch memory records for query/session with semantic head+tail anchor compression (F-66 / R41)."""
        params_dict = dict(params)
        raw_query = str(params_dict.get("query") or "")
        orig_chars = len(raw_query)
        query = raw_query
        query_bytes = len(query.encode("utf-8"))

        is_degenerate_flood = (
            len(set(query[:128])) == 1
            and self.prefetch_engine is None
            and self.engine is None
        )
        if query_bytes > MAX_RPC_FRAME_BYTES or (is_degenerate_flood and query_bytes > MAX_QUERY_PAYLOAD_BYTES):
            raise ValueError(
                f"Query payload ({query_bytes} bytes) exceeds maximum allowed limit ({MAX_RPC_FRAME_BYTES} bytes)"
            )
        if len(query) > HARD_QUERY_CEILING_CHARS or (is_degenerate_flood and len(query) > MAX_QUERY_CHARS):
            raise ValueError(
                f"Query length ({len(query)} chars) exceeds maximum allowed limit ({HARD_QUERY_CEILING_CHARS} chars)"
            )

        query_compressed = False
        if len(query) > 4096:
            query, query_compressed = truncate_long_query_head_tail(query)
            params_dict["query"] = query
            log_event(
                "server.controllers.memory",
                "INFO",
                "[COG:PREFETCH:COMPRESSED] query_chars=%d -> %d (head=1536, tail=2560)",
                orig_chars,
                len(query),
            )
        query_truncated = bool(query_compressed or orig_chars > len(query))

        params_dict["limit"] = clamp_rpc_limit(params_dict.get("limit", 10))
        prefetch_eng = self.prefetch_engine
        engine = self.eff_engine
        hot_buffer = self.eff_hot_buffer
        orchestrator = self.orchestrator
        graph_store = self.graph_client or (
            engine.graph if engine and hasattr(engine, "graph") else None
        )
        cal_engine = self.calibration_engine

        if prefetch_eng is not None:
            res = await prefetch_eng.execute(
                params=params_dict,
                engine=engine,
                orchestrator=orchestrator,
                hot_buffer=hot_buffer,
                graph_store=graph_store,
                calibration_engine=cal_engine,
            )
        else:
            # V217 W4: build lazy fallback PrefetchEngine only when storage channels exist; fail closed otherwise.
            fb_engine = self._fallback_prefetch_engine
            if fb_engine is None:
                hb_fb, kv_fb, vec_fb, gs_fb = resolve_retrieval_stores(
                    engine=engine, hot_buffer=hot_buffer, graph_store=graph_store,
                )
                if kv_fb is not None or vec_fb is not None or gs_fb is not None or hb_fb is not None:
                    fb_engine = PrefetchEngine()
                    self._fallback_prefetch_engine = fb_engine
            if fb_engine is None:
                return {
                    "status": "error", "error": "no_prefetch_engine",
                    "query_truncated": query_truncated, "query_compressed": query_compressed,
                    "original_query_chars": orig_chars,
                }
            res = await fb_engine.execute(
                params=params_dict,
                engine=engine,
                orchestrator=orchestrator,
                hot_buffer=hot_buffer,
                graph_store=graph_store,
                calibration_engine=cal_engine,
            )

        if res is None:
            return {
                "status": "error", "error": "invalid_prefetch_result",
                "query_truncated": query_truncated, "query_compressed": query_compressed,
                "original_query_chars": orig_chars,
            }

        res_wire = recall_receipt_to_wire(res)
        raw_recs = res_wire.get("records") or []
        normalized_hits: list[dict[str, Any]] = []
        for r in raw_recs:
            if isinstance(r, RetrievalHit):
                d = {
                    "key": r.key,
                    "subject": r.subject,
                    "predicate": r.predicate,
                    "object": r.object,
                    "value": r.value,
                    "content": r.content,
                    "score": r.score,
                    "dense_score": r.dense_score,
                    "sparse_score": r.sparse_score,
                    "graph_score": r.graph_score,
                    "confidence": r.confidence,
                    "raw_confidence": r.raw_confidence,
                    "epistemic_status": r.epistemic_status,
                    "claim_source": r.claim_source,
                    "source": r.source,
                    "cpof_severity": r.cpof_severity,
                    "channel_contributions": r.channel_contributions,
                    "timestamp": r.timestamp,
                    "metadata": r.metadata,
                }
                d["match_type"] = r.source
                normalized_hits.append(d)
            elif hasattr(r, "get"):
                obj_v = str(r.get("object") or r.get("content") or r.get("value") or "")
                src_v = str(r.get("source") or "retrieval")
                d = {
                    **r,
                    "object": obj_v,
                    "content": str(r.get("content") or obj_v),
                    "value": str(r.get("value") or obj_v),
                    "source": src_v,
                    "match_type": str(r.get("match_type") or src_v),
                }
                if isinstance(d.get("channels"), set):
                    d["channels"] = sorted(d["channels"])
                normalized_hits.append(d)

        res_wire["records"] = normalized_hits
        res_wire["hits"] = normalized_hits
        ctx_block = str(res_wire.get("context_block") or res_wire.get("formatted_context") or res_wire.get("block") or "")
        res_wire["context_block"] = ctx_block
        res_wire["formatted_context"] = ctx_block
        res_wire["status"] = res_wire.get("status") or "ok"
        res_wire["query_compressed"] = query_compressed
        res_wire["original_query_chars"] = orig_chars
        res_wire["query_truncated"] = query_compressed
        return res_wire

    async def _handle_atlas_recall(self, params: dict[str, Any]) -> dict[str, Any]:
        """Canonical recall alias preserving hard limit and full gate diagnostic fields."""
        params_dict = dict(params or {})
        top_k = params_dict.get("top_k")
        if top_k is not None and "limit" not in params_dict:
            params_dict["limit"] = top_k
        eff_limit = clamp_rpc_limit(params_dict.get("limit", 15))
        params_dict["limit"] = eff_limit
        res = await self._handle_prefetch(params_dict)
        if not res or res.get("status") == "error":
            return res or {"status": "error", "error": "no_prefetch_result"}
        pool_diag = res.get("pool_diagnostics") or {}
        decision_state = str(
            res.get("decision_state")
            or pool_diag.get("epistemic_decision")
            or ("ABSTAIN_UNKNOWN" if res.get("skipped") else "ADMIT")
        )
        hits = list(res.get("hits") or res.get("records") or [])
        if decision_state != "CONFLICT_ESCALATE" and len(hits) > eff_limit:
            hits = hits[:eff_limit]
        gate_reason = str(
            res.get("gate_reason")
            or res.get("reason")
            or res.get("threshold_selection_reason")
            or ("accepted" if not res.get("skipped") else "skipped")
        )
        resp_out: dict[str, Any] = {
            "status": "ok",
            "query": params_dict.get("query", ""),
            "records": hits,
            "hits": hits,
            "context_block": res.get("context_block", ""),
            "count": len(hits),
            "query_truncated": bool(res.get("query_truncated", False)),
            "skipped": bool(res.get("skipped", False)),
            "reason": res.get("reason", gate_reason),
            "gate_reason": gate_reason,
            "decision_state": decision_state,
            "threshold": res.get("threshold"),
            "threshold_selection_reason": res.get("threshold_selection_reason"),
            "diag_epistemic_decision": decision_state,
            "diag_gate_reason": gate_reason,
            "diag_gate_threshold": res.get("threshold"),
        }
        for opt_k in ("pool_diagnostics", "top_near_miss", "epistemic_inquiry", "oed_next_probe", "latency_ms", "spans_ms", "coherence_score", "u_contra_nats", "u_epist_nats", "conflict_count", "mcts_simulations"):
            if opt_k in res:
                resp_out[opt_k] = res[opt_k]
        if pool_diag:
            for src_k, diag_k in (
                ("u_alea_nats", "diag_u_alea_nats"),
                ("u_epist_nats", "diag_u_epist_nats"),
                ("u_contra_nats", "diag_u_contra_nats"),
                ("query_lemma_coverage", "diag_query_lemma_coverage"),
            ):
                if src_k in pool_diag:
                    resp_out[diag_k] = pool_diag[src_k]
        # Boundary parse: pass optional structured RPC wire sub-map cleanly to client.
        if isinstance(res.get("fields"), dict):
            resp_out["fields"] = res["fields"]
        # S2E cooling deliberately NOT re-applied here: PrefetchEngine._s2e_confirm()
        # already cools admitted hits and is skipped for skipped/CONFLICT_ESCALATE
        # responses, so an unconditional loop here would bypass CONFLICT_ESCALATE
        # and cool the very entity whose contradiction triggered escalation.
        flush_metrics_ring()
        return resp_out

    async def _persist_state_variable(
        self,
        key: str,
        value: Any,
        session_id: str,
        confidence: float,
        metadata: dict[str, Any],
        source_type: str | None = None,
        reason: str = "rpc_set",
        task_success: bool = False,
        task_success_boost: float | None = None,
        action_name: str = "remember",
        action_params: dict[str, Any] | None = None,
        confidence_update: ConfidenceUpdate | None = None,
    ) -> WriteReceipt:
        """Unified choke point for persisting state variables via ``WriteCommand -> WriteReceipt``."""
        engine = self.eff_engine
        if task_success:
            reason = "task_feedback:success"
            metadata["task_feedback"] = "success"
        eff_boost = task_success_boost if task_success_boost is not None else (0.05 if task_success else None)

        write_path = self.eff_write_path
        if write_path is None:
            kv_store = getattr(engine, "kv", None) if engine is not None else None
            if kv_store is None:
                raise RuntimeError("no_write_path")
            write_path = EpistemicWritePath(
                kv_store=kv_store, graph_store=getattr(engine, "graph", None),
                hot_buffer=self.eff_hot_buffer, vector_store=getattr(engine, "vector_store", None),
            )
            self.write_path = write_path
            log_event("server.controllers.memory", "WARNING", "[MemoryController] write_path lazily wired from engine.kv (controller had none)")

        if hasattr(write_path, "jepa_buffer") and write_path.jepa_buffer is None and engine is not None:
            write_path.jepa_buffer = getattr(engine, "latent", None)
        if hasattr(write_path, "ttt_layer") and write_path.ttt_layer is None and engine is not None:
            write_path.ttt_layer = getattr(engine, "ttt", None)

        vector_record, enc_vec = prepare_vector_record(
            key=key, value=value, confidence=confidence, write_path=write_path, engine=engine, session_id=session_id,
        )
        try:
            if confidence_update is not None and hasattr(write_path, "apply_confidence_update_async"):
                receipt = await write_path.apply_confidence_update_async(confidence_update)
            else:
                try:
                    cmd_status = resolve_epistemic_status(metadata.get("epistemic_status") or "")
                except ValueError:
                    cmd_status = EpistemicStatus.ACTIVE
                cmd = WriteCommand(
                    key=str(key), value=value, confidence=float(confidence),
                    source_type=str(source_type or ""), claim_source=str(metadata.get("claim_source") or source_type or ""),
                    session_id=str(session_id or ""), reason=str(reason or ""), status=cmd_status,
                    is_observation=bool(metadata.get("is_observation")), task_feedback_delta=eff_boost,
                    metadata=metadata, vector_record=vector_record,
                )
                receipt = await write_path.write_command_async(cmd, vector_record=vector_record)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("server.controllers.memory", "ERROR", "[MemoryController] Persist state variable aborted with rollback: %s", exc)
            raise

        if receipt.status == "error":
            raise RuntimeError(str(receipt.error or receipt.reason or "Write failed to persist"))

        details = dict(receipt.details or {})
        arb_obj = details.get("arbitration")
        if arb_obj is None:
            arb_action = None
        elif hasattr(arb_obj, "action"):
            arb_action = getattr(arb_obj, "action", None)
        else:
            arb_action = arb_obj.get("action")
        is_noop = receipt.action == "idempotent_noop" or arb_action == "idempotent_noop"
        is_persisted = receipt.status == "ok" and receipt.action not in ("blocked", "rejected", "error") and not is_noop
        if is_persisted and engine is not None and hasattr(engine, "record_mental_transition"):
            try:
                act_params = action_params if action_params is not None else {"key": key, "value": str(value)[:100]}
                action = ActionPlan(name=action_name, parameters=act_params)
                bus_topology: BusTopology = BUS_TOPOLOGY
                if enc_vec is not None and len(enc_vec) >= bus_topology.LATENT_DIM:
                    action.latent_projection = [
                        float(x) for x in project_vector_orthonormal(enc_vec, target_dim=bus_topology.LATENT_DIM)
                    ]
                engine.record_mental_transition(action, session_id=session_id)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event(
                    "server.controllers.memory",
                    "DEBUG",
                    "Daemon %s record_mental_transition error: %s",
                    action_name,
                    exc,
                )
        elif (
            receipt.action == "reject_conflict"
            and engine is not None
            and hasattr(engine, "compute_free_energy")
        ):
            engine.compute_free_energy()

        if is_persisted:
            sensing = getattr(engine, "active_sensing", None) or get_active_sensing_engine()
            closed_inqs = sensing.resolve_matching_inquiries(key, value, clamp_conf(confidence))
            if closed_inqs:
                details["resolved_inquiries"] = closed_inqs
                receipt = msgspec.structs.replace(receipt, resolved_inquiries=len(closed_inqs), details=details)
            daemon_ref = self._daemon
            _sleep_ctrl = getattr(getattr(daemon_ref, "container", None), "sleep_ctrl", None)
            if _sleep_ctrl is not None and hasattr(_sleep_ctrl, "record_dirty_write"):
                _sleep_ctrl.record_dirty_write(1)

        eff_eng = self.eff_engine
        ce = self.causal_engine or getattr(eff_eng, "causal_engine", None)
        ce_cnt = int(getattr(ce, "_last_cpof_count", 0) or 0)
        ce_sev = float(getattr(ce, "_last_cpof_max_severity", 0.0) or 0.0)
        details["cpof_count"] = max(int(details.get("cpof_count") or 0), ce_cnt)
        details["cpof_severity"] = max(float(details.get("cpof_severity") or 0.0), ce_sev)
        receipt = msgspec.structs.replace(receipt, details=details)

        update_hot_buffer(
            self.eff_hot_buffer,
            key,
            value,
            confidence,
            metadata,
            session_id,
            write_receipt_to_wire(receipt),
        )

        self._invalidate_prefetch_cache()
        flush_metrics_ring()
        return receipt

    def _invalidate_prefetch_cache(self) -> None:
        """Clears the 1500ms sliding dedup cache in PrefetchEngine after any state mutation."""
        for pe in (self.prefetch_engine, self._fallback_prefetch_engine):
            if pe is not None and hasattr(pe, "_dedup_cache"):
                pe._dedup_cache.clear()

    async def _handle_set(self, params: dict[str, Any]) -> dict[str, Any]:
        """Unified RPC endpoint for setting/remembering memory state or relation."""
        raw_key = first_non_none(params.get("key"), params.get("subject"))
        raw_val = first_non_none(
            params.get("value"),
            params.get("object"),
            params.get("val"),
            params.get("target"),
        )
        if raw_val is None:
            raise ValueError("Value is required and must be non-empty")
        raw_sess = first_non_none(params.get("session_id"), HERMES_DEFAULT_SESSION)

        key, val, session_id = _validate_and_sanitize_kv_params(raw_key, raw_val, raw_sess)
        confidence = clamp_conf(params.get("confidence", 1.0))
        metadata = dict(params.get("metadata") or {})
        for field in (
            "predicate", "relation", "target", "object", "subject",
            "falsifier", "reach", "claim_source", "source",
            "independent_evidence", "corroboration",
            "premises", "derived_from", "supersedes", "is_belief_revision", "action",
        ):
            if field in params and field not in metadata:
                metadata[field] = params[field]
        key = compose_entity_predicate_key(key, metadata.get("predicate"))
        source_type = params.get("source_type") or params.get("source")
        if source_type:
            metadata["source_type"] = str(source_type)
            if "claim_source" not in metadata:
                metadata["claim_source"] = str(source_type)
        metadata["confidence"], metadata["session_id"] = confidence, str(session_id)

        reason = params.get("reason", "rpc_set")
        task_success = task_success_flag(params)
        receipt = await self._persist_state_variable(
            key=key, value=val, session_id=session_id, confidence=confidence, metadata=metadata,
            source_type=source_type, reason=reason, task_success=task_success, action_name="remember",
            action_params={"key": key, "value": str(val)[:100]},
        )
        canonical_key = str(receipt.key or key)
        raw_rels = params.get("relations")
        if (
            isinstance(raw_rels, list)
            and raw_rels
            and receipt.status == "ok"
            and bool(receipt.persisted)
            and receipt.action not in ("blocked", "rejected", "error")
        ):
            wp = self.eff_write_path
            if wp is not None and hasattr(wp, "commit_relations_batch"):
                edges: list[CausalEdge] = []
                for rel in raw_rels:
                    if not rel:
                        continue
                    src_e = str(rel.get("source") or rel.get("subject") or "").strip()
                    pred_e = str(rel.get("relation") or rel.get("predicate") or "").strip()
                    dst_e = str(rel.get("target") or rel.get("object") or "").strip()
                    if src_e and pred_e and dst_e:
                        c_e = clamp_conf(rel.get("confidence", confidence))
                        edges.append(CausalEdge(source=src_e, predicate=pred_e, target=dst_e, weight=c_e))
                if edges:
                    batch_arg: list[CausalEdge] | Any = (
                        causal_edges_to_arrow(edges)
                        if all(e.polarity is not None for e in edges)
                        else edges
                    )
                    try:
                        await asyncio.to_thread(wp.commit_relations_batch, batch_arg, session_id=str(session_id))
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as rel_exc:
                        log_event(
                            "server.controllers.memory",
                            "ERROR",
                            "[MemoryController] commit_relations_batch failed for key='%s' (%s); compensating state write",
                            canonical_key,
                            rel_exc,
                        )
                        try:
                            if hasattr(wp, "delete_async"):
                                await wp.delete_async(canonical_key, reason="relation_batch_rollback", force=True)
                            elif hasattr(wp, "delete"):
                                await asyncio.to_thread(wp.delete, canonical_key, reason="relation_batch_rollback", force=True)
                        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as comp_exc:
                            log_event(
                                "server.controllers.memory",
                                "ERROR",
                                "[MemoryController] compensation delete failed for key='%s': %s",
                                canonical_key,
                                comp_exc,
                            )
                        raise
        return write_receipt_to_wire(receipt, key=canonical_key)

    _handle_remember = _handle_set
    _handle_set_state = _handle_set
    _handle_atlas_remember = _handle_set

    async def _handle_suspend(self, params: dict[str, Any]) -> dict[str, Any]:
        """Epoché suspend RPC handler — transitions key to epistemic_status='suspended' via EpistemicWritePath."""
        raw_key = params.get("key") or params.get("subject")
        if raw_key is None or (isinstance(raw_key, str) and not raw_key.strip()):
            raise ValueError("Key is required for suspend")
        key = str(KeyPath.validate(raw_key))
        reason = str(params.get("reason") or "epoche_suspend")
        engine = self.eff_engine
        kv = engine.kv if engine else None
        if kv is None or not hasattr(kv, "suspend_sync"):
            return {"status": "error", "error": "no_engine_available"}
        if hasattr(kv, "get_sync") and kv.get_sync(key) is None:
            # Canonical-key parity with get/atlas_get/delete.
            try:
                key = self._resolve_canonical_key_sync(key, kv, params.get("predicate"))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as resolve_exc:
                log_event("server.controllers.memory", "WARNING", "[IPC:SUSPEND] key resolve failed: %s", resolve_exc)
        wp = self.eff_write_path
        if wp is None:
            wp = EpistemicWritePath(
                kv_store=kv,
                graph_store=getattr(engine, "graph", None),
                hot_buffer=self.eff_hot_buffer,
                vector_store=getattr(engine, "vector_store", None),
            )
        else:
            wp.kv_store = kv
        try:
            entry_hash = await wp.suspend_async(key, reason=reason)
        except KeyError as ke:
            return {"status": "error", "key": key, "found": False, "error": str(ke)}

        for hb in self.all_hot_buffers:
            if hasattr(hb, "purge"):
                hb.purge(key)
            if hasattr(hb, "mark_superseded"):
                hb.mark_superseded(key)
        self._invalidate_prefetch_cache()

        log_event("server.controllers.memory", "INFO", "[IPC:SUSPEND] key='%s' -> suspended (hash=%s)", key, entry_hash)
        return {
            "status": "ok", "key": key,
            "found": True, "epistemic_status": "suspended",
            "entry_hash": str(entry_hash), "reason": reason,
        }

    async def _handle_unseal(self, params: dict[str, Any]) -> dict[str, Any]:
        """Epoché unseal RPC handler — transitions key back to epistemic_status='active' via EpistemicWritePath."""
        raw_key = params.get("key") or params.get("subject")
        if raw_key is None or (isinstance(raw_key, str) and not raw_key.strip()):
            raise ValueError("Key is required for unseal")
        key = str(KeyPath.validate(raw_key))
        reason = str(params.get("reason") or "unseal")
        engine = self.eff_engine
        kv = engine.kv if engine else None
        if kv is None or not hasattr(kv, "unseal_sync"):
            return {"status": "error", "error": "no_engine_available"}
        if hasattr(kv, "get_sync") and kv.get_sync(key) is None:
            # Canonical-key parity with get/atlas_get/delete.
            key = self._resolve_canonical_key_sync(key, kv, params.get("predicate"))
        wp = self.eff_write_path
        if wp is None:
            wp = EpistemicWritePath(
                kv_store=kv,
                graph_store=getattr(engine, "graph", None),
                hot_buffer=self.eff_hot_buffer,
                vector_store=getattr(engine, "vector_store", None),
            )
        else:
            wp.kv_store = kv
        try:
            entry_hash = await wp.unseal_async(key, reason=reason)
        except KeyError as ke:
            return {"status": "error", "key": key, "found": False, "error": str(ke)}

        state = await kv.get_state(key)
        if state:
            rec = MemoryRecord.from_kv_row(state)
            hb_meta = dict(rec.metadata or {})
            hb_meta["epistemic_status"] = "active"
            for hb in self.all_hot_buffers:
                if hasattr(hb, "update"):
                    hb.update(
                        key=str(rec.key or key),
                        value=rec.value,
                        confidence=float(rec.confidence),
                        metadata=hb_meta,
                        source_type=str(rec.source_type or "user_explicit"),
                    )
        self._invalidate_prefetch_cache()

        log_event("server.controllers.memory", "INFO", "[IPC:UNSEAL] key='%s' -> active (hash=%s)", key, entry_hash)
        return {
            "status": "ok", "key": key,
            "found": True, "epistemic_status": "active",
            "entry_hash": str(entry_hash), "reason": reason,
        }

    def _resolve_canonical_key_sync(self, key: str, kv: Any, predicate: Any = None) -> str:
        """Resolves the stored (canonical) key for a base key: exact match first, then the
        single deterministic default-predicate variant written by _handle_set."""
        for cand in canonical_key_read_variants(key, predicate):
            if cand == key:
                continue
            try:
                if kv.get_sync(cand) is not None:
                    return cand
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers.memory", "DEBUG", "[IPC:KEYRESOLVE] variant probe '%s' failed: %s", cand, exc)
                return key
        return key

    async def _resolve_canonical_key_async(self, key: str, kv: Any, predicate: Any = None) -> str:
        """Async twin of _resolve_canonical_key_sync for KV stores exposing get_state()."""
        lookup = kv.get_state if callable(getattr(kv, "get_state", None)) else kv.get_state_sync
        for cand in canonical_key_read_variants(key, predicate):
            if cand == key:
                continue
            try:
                if await lookup(cand) is not None:
                    return cand
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers.memory", "DEBUG", "[IPC:KEYRESOLVE] async variant probe '%s' failed: %s", cand, exc)
                return key
        return key

    async def _handle_get(self, params: dict[str, Any]) -> dict[str, Any]:
        """Get a key-value record from ATLAS Verified KV Store."""
        raw_key = params.get("key")
        if raw_key is None or (isinstance(raw_key, str) and not raw_key.strip()):
            raise ValueError("Key is required for get")
        key = str(KeyPath.validate(raw_key))
        engine = self.eff_engine
        if engine is not None and hasattr(engine, "kv") and engine.kv is not None:
            kv = engine.kv
            resolved = key
            state = await kv.get_state(key)
            if state is None:
                resolved = await self._resolve_canonical_key_async(key, kv, params.get("predicate"))
                if resolved != key:
                    state = await kv.get_state(resolved)
            log_event("server.controllers.memory", "DEBUG", "[IPC:GET] key='%s' resolved='%s' -> found=%s", key, resolved, state is not None)
            return {"status": "ok", "key": resolved, "requested_key": key, "found": state is not None, "state": state}
        return {"status": "error", "error": "no_engine_available"}

    async def _handle_atlas_get(self, params: dict[str, Any]) -> dict[str, Any]:
        """V222 (F-64): odczyt ZAPISANEGO rekordu z Verified KV (persisted), nie ze
        state-view. Zwraca {found, record, confidence} — record spłaszcza słownik
        `value` i podnosi metadane epistemiczne na wierzch."""
        raw_key = params.get("key")
        if raw_key is None or (isinstance(raw_key, str) and not raw_key.strip()):
            raise ValueError("Key is required for atlas_get")
        key = str(KeyPath.validate(raw_key))
        engine = self.eff_engine
        if engine is None or not hasattr(engine, "kv") or engine.kv is None:
            return {"status": "error", "error": "no_engine_available"}
        rec = engine.kv.get_sync(key)
        resolved = key
        if not rec:
            resolved = self._resolve_canonical_key_sync(key, engine.kv, params.get("predicate"))
            if resolved != key:
                rec = engine.kv.get_sync(resolved)
        if not rec:
            return {"status": "ok", "key": key, "requested_key": key, "found": False, "record": None}
        value = rec.get("value")
        if isinstance(value, (bytes, bytearray)):
            try:
                value = native_json.loads(bytes(value).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                value = bytes(value).decode("utf-8", errors="replace")
        if isinstance(value, str) and value[:1] in ("{", "["):
            try:
                parsed = native_json.loads(value)
            except (json.JSONDecodeError, TypeError):
                parsed = None
            if isinstance(parsed, dict):
                value = parsed
        if isinstance(value, dict):
            record = dict(value)
        else:
            record = {"key": rec.get("key", key), "value": value}
        rec_meta = rec.get("metadata") or {}
        for field in ("confidence", "timestamp", "needs_revalidation",
                      "epistemic_status", "source_type", "speech_act"):
            if field not in record:
                if field in rec:
                    record[field] = rec[field]
                elif field in rec_meta:
                    # JTMS invalidation lives in KV metadata (needs_revalidation / jtms_stale_premise)
                    record[field] = rec_meta[field]
        if "jtms_stale_premise" in rec_meta and "jtms_stale_premise" not in record:
            record["jtms_stale_premise"] = rec_meta["jtms_stale_premise"]
        log_event("server.controllers.memory", "DEBUG", "[IPC:ATLAS_GET] key='%s' resolved='%s' -> found=True", key, resolved)
        return {"status": "ok", "key": resolved, "requested_key": key, "found": True, "record": record,
                "confidence": rec.get("confidence")}

    async def _handle_delete(self, params: dict[str, Any]) -> dict[str, Any]:
        """Delete a key from ATLAS Verified KV Store with deletion guards, admin force override (F-46/F-73b), and SHA-256 audit log."""
        raw_key = params.get("key")
        if raw_key is None or (isinstance(raw_key, str) and not raw_key.strip()):
            raise ValueError("Key is required for delete")
        requested_key = str(KeyPath.validate(raw_key))
        force = bool_flag(params, "force", "admin_override")
        del_reason = str(params.get("reason") or "rpc_delete")

        engine = self.eff_engine
        wp = self.eff_write_path
        if wp is None and engine is not None and hasattr(engine, "kv") and engine.kv is not None:
            wp = EpistemicWritePath(
                kv_store=engine.kv,
                graph_store=getattr(engine, "graph", None),
                vector_store=getattr(engine, "vector_store", None),
            )
        elif wp is not None and engine is not None and hasattr(engine, "kv") and engine.kv is not None:
            wp.kv_store = engine.kv

        kv = getattr(engine, "kv", None) if engine is not None else getattr(wp, "kv_store", None)
        key = requested_key
        if kv is not None:
            try:
                if kv.get_sync(key) is None:
                    key = self._resolve_canonical_key_sync(requested_key, kv, params.get("predicate"))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("server.controllers.memory", "WARNING", "[IPC:DELETE] exact-key probe failed for '%s': %s", requested_key, exc)
        permission: Any = getattr(wp, "delete_permission", None) if wp is not None else None
        if callable(permission):
            allowed, del_reason, reject_msg = permission(key, del_reason, force)
            if not allowed:
                return {"status": "rejected", "key": key, "requested_key": requested_key,
                        "deleted": False, "found": False, "reason": "protected_key", "message": reject_msg or ""}
        else:
            is_prot, prefix = is_delete_protected(key, force=force)
            if is_prot and not force:
                return {"status": "rejected", "key": key, "requested_key": requested_key,
                        "deleted": False, "found": False, "reason": "protected_key",
                        "message": f"Key '{key}' is protected (prefix '{prefix}'). Use soft tombstone or explicit ADR override."}
            if is_prot and force:
                del_reason = "admin_force_delete"

        if wp is not None:
            res = await wp.delete_async(str(key), reason=del_reason, force=force)
            res.setdefault("requested_key", requested_key)
            for hb in self.all_hot_buffers:
                if hasattr(hb, "purge"):
                    hb.purge(str(key))
                if hasattr(hb, "mark_superseded"):
                    hb.mark_superseded(str(key))
            self._invalidate_prefetch_cache()
            res["reason"] = del_reason
            log_event(
                "server.controllers.memory", "INFO",
                "[COG:DELETE] key='%s' -> deleted=%s vector_points=%d graph_edges=%d reason='%s'",
                key, res.get("deleted"),
                res.get("vector_points_deleted", 0),
                res.get("graph_edges_deleted", 0), del_reason,
            )
            return res
        return {"status": "error", "error": "no_engine_available"}

    async def _handle_commit_observation(self, params: dict[str, Any]) -> dict[str, Any]:
        """Commit an observation / fact into the ATLAS Vault via EpistemicWritePath."""
        raw_subject = params.get("subject")
        subject = str(raw_subject or "").strip()
        if not subject:
            raise ValueError("Subject cannot be empty")
        KeyPath.validate(raw_subject)

        raw_pred = params.get("predicate")
        if raw_pred is not None and str(raw_pred).strip():
            KeyPath.validate(raw_pred)
        predicate = str(raw_pred or "observation").strip() or "observation"
        raw_obj = first_non_none(params.get("object"), params.get("value"))
        if raw_obj is None:
            raise ValueError("Value/object is required and must be non-empty")
        raw_sess = params.get("session_id", HERMES_DEFAULT_SESSION)

        var_key, obj, session_id = _validate_and_sanitize_kv_params(f"{subject}:{predicate}", raw_obj, raw_sess)
        var_key = str(var_key)
        confidence = clamp_conf(params.get("confidence", 1.0))
        source = params.get("source", "user_explicit")
        task_success = task_success_flag(params)
        metadata: dict[str, Any] = {
            "confidence": confidence, "source": source, "source_type": source,
            "session_id": session_id, "predicate": predicate, "subject": subject,
        }
        if params.get("task_success") is not None:
            metadata["task_success"] = bool_flag(params, "task_success")
        for epist_k in ("premises", "derived_from", "supersedes", "is_belief_revision", "falsifier", "reach"):
            if epist_k in params and metadata.get(epist_k) != params[epist_k]:
                metadata[epist_k] = params[epist_k]

        receipt = await self._persist_state_variable(
            key=var_key, value=obj, session_id=session_id, confidence=confidence,
            metadata=metadata, source_type=source, reason="commit_observation",
            task_success=task_success, action_name=f"observe:{predicate}", action_params={"subject": subject, "object": obj},
        )
        committed = bool(receipt.persisted) and receipt.status == "ok" and receipt.action not in ("blocked", "rejected", "error")
        outcome_status = "ok" if committed else str(receipt.action or receipt.status or "blocked")

        oed_res: OedObservationResult
        if committed:
            eng = self.eff_engine
            sensing = (getattr(eng, "active_sensing", None) if eng is not None else None) or get_active_sensing_engine()
            oed_res = _coerce_oed_result(sensing.close_oed_observation(
                subject=subject,
                value=obj,
                confidence=confidence,
                source_id=str(source),
                kv_store=getattr(eng, "kv", None) if eng is not None else None,
                graph_store=self.graph_client or (getattr(eng, "graph", None) if eng is not None else None),
                target=params.get("target"),
                observed_state=params.get("observed_state"),
            ))
        else:
            oed_res = OedObservationResult(status=outcome_status, target=str(params.get("target") or subject), probe=subject)

        _emit_metrics_record(
            event="commit_observation",
            outcome="ok" if committed else outcome_status,
            subsystem="oed.closure",
            latency_ms=0.1,
            fields={
                "source": str(source),
                "conf": float(confidence),
                "oed_entropy_reduction": float(oed_res.entropy_reduction_ratio or 0.0),
                "oed_frontier_closed": int(oed_res.closed_inquiries or 0),
            },
        )

        canonical_key = str(receipt.key or var_key)
        log_event(
            "server.controllers.memory",
            "DEBUG",
            "[IPC:COMMIT] commit_observation key='%s' -> persisted=%s committed=%s commit_status=%s",
            canonical_key,
            receipt.persisted,
            committed,
            outcome_status,
        )
        wire_res = write_receipt_to_wire(receipt)
        payload: dict[str, Any] = {
            "status": "ok" if committed else outcome_status,
            "committed": committed,
            "persisted": committed,
            "subject": str(subject),
            "key": canonical_key,
            "confidence": confidence,
            "is_belief_revision": bool(wire_res.get("is_belief_revision", False)),
            "oed_closure": _decode_wire_struct(oed_res),
        }
        if not committed:
            for extra_k in ("reason", "warning", "arbitration", "arbitration_status", "arbitration_reason", "conflict_details"):
                if extra_k in wire_res and wire_res[extra_k] is not None:
                    payload[extra_k] = wire_res[extra_k]
        return payload

